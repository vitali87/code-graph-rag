"""A bare C/C++ call never binds another translation unit's `static`.

A `static` function has internal linkage: only its own file, or one that
`#include`s it, can call it. The bare-call fallback ranked same-named
candidates by import distance and then by name, so `now()` in main.c bound
a.c's private `static now()` rather than the extern `now()` z.c defines
(redis: every cross-file `mstime()` landed on quicklist.c's static copy,
issue #3154).
"""

from __future__ import annotations

from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest

from codebase_rag import constants as cs
from codebase_rag.capture import CaptureSelection
from codebase_rag.graph_updater import GraphUpdater
from codebase_rag.parser_loader import load_parsers
from codebase_rag.tests.conftest import (
    create_and_run_updater,
    force_mtime_after_cache,
    get_relationships,
)
from evals.cgr_graph import _StatefulIngestor

_CSTATIC = {
    "a.c": (
        "/* a.c: a private helper with the same name */\n"
        "static long long now(void) { return 1; }\n\n"
        "long long a_tick(void) { return now(); }\n"
    ),
    "z.h": "#ifndef Z_H\n#define Z_H\nlong long now(void);\n#endif\n",
    "z.c": '#include "z.h"\n\nlong long now(void) { return 42; }\n',
    "main.c": '#include "z.h"\n\nint main(void) { return (int) now(); }\n',
}


_REDIS = {
    "src/sds.h": (
        "#ifndef SDS_H\n#define SDS_H\n"
        "static inline int sdslen(const char *s) { return s ? 1 : 0; }\n#endif\n"
    ),
    "src/server.h": (
        '#ifndef SERVER_H\n#define SERVER_H\n#include "sds.h"\n'
        "long long mstime(void);\n#endif\n"
    ),
    "src/server.c": '#include "server.h"\nlong long mstime(void) { return 1; }\n',
    "src/aof.c": (
        '#include "server.h"\n'
        "int aof(const char *s) { return sdslen(s) + (int) mstime(); }\n"
    ),
    "src/quicklist.c": (
        '#include "server.h"\n'
        "static long long mstime(void) { return 2; }\n"
        "int ql(void) { return (int) mstime(); }\n"
    ),
    "src/ae_epoll.c": "static int api_create(void) { return 1; }\n",
    "src/ae.c": (
        '#include "ae_epoll.c"\n\nint ae_create(void) { return api_create(); }\n'
    ),
}


_CPP = {
    "k.cpp": (
        "static int hidden() { return 1; }\n"
        "namespace ns { static int scoped() { return 2; } }\n"
        "struct S { static int sm() { return 3; } };\n"
        "int vis() { return hidden() + ns::scoped() + S::sm(); }\n"
    ),
    "l.cpp": "int hidden();\nint other() { return hidden(); }\n",
    "s.h": "#pragma once\nstruct T { static int tm(); };\n",
    "s.cpp": '#include "s.h"\nint T::tm() { return 4; }\n',
    "m.cpp": '#include "s.h"\nint user() { return T::tm(); }\n',
}


_CPP_OVERLOADS = {
    "a.cpp": (
        "static void f(int);\n"
        "void f(double) {}\n"
        "static void h(int) {}\n"
        "void h(double) {}\n"
        "static void k(int);\n"
        "namespace n { void k(int) {} }\n"
        "namespace n { static void m(int); }\n"
        "void m(int) {}\n"
        "void p(double) {}\n"
        "static void p(int) {}\n"
    ),
    "b.cpp": (
        "void f(double);\nvoid h(double);\nnamespace n { void k(int); }\n"
        "void m(int);\nvoid p(double);\n"
        "void g() { f(1.0); h(1.0); n::k(1); m(1); p(1.0); }\n"
    ),
}


_PREFIX = {
    "main.h": "static inline int helper(void) { return 1; }\n",
    "main.c": "int helper(void);\nint main(void) { return helper(); }\n",
    "other.c": "int helper(void) { return 7; }\n",
    "a.c": "int now(void);\nint caller(void) { return now(); }\n",
    "a/b.c": "static int now(void) { return 1; }\nint bb(void) { return now(); }\n",
    "z.c": "int now(void) { return 42; }\n",
}


_INCLUDER = {
    "a.h": "static inline int early(void) { return 2; }\n",
    "util.h": "static inline int wrap(void) { return helper() + early(); }\n",
    "main.c": (
        "static int helper(void) { return 1; }\n"
        '#include "a.h"\n#include "util.h"\n'
        "int main(void) { return wrap(); }\n"
    ),
    "lone.h": "static inline int solo(void) { return helper() + early(); }\n",
    "user.c": '#include "lone.h"\nint use(void) { return solo(); }\n',
}


_Calls = dict[tuple[str, str], str]


def _write(root: Path, files: dict[str, str]) -> None:
    for rel, text in files.items():
        (root / rel).parent.mkdir(parents=True, exist_ok=True)
        (root / rel).write_text(text, encoding="utf-8")


def _short(qn: object) -> str:
    return str(qn).split(".", 1)[1]


def _calls(root: Path, files: dict[str, str], grammar: str) -> _Calls:
    _write(root, files)
    mock = MagicMock()
    create_and_run_updater(root, mock, skip_if_missing=grammar)
    return {
        (_short(c.args[0][2]), _short(c.args[2][2])): str(
            (c.kwargs.get("properties") or {}).get(cs.KEY_RESOLUTION)
        )
        for c in get_relationships(mock, cs.RelationshipType.CALLS)
    }


@pytest.fixture(scope="module")
def cstatic(tmp_path_factory: pytest.TempPathFactory) -> _Calls:
    return _calls(tmp_path_factory.mktemp("c3154") / "cstatic", _CSTATIC, "c")


@pytest.fixture(scope="module")
def redis(tmp_path_factory: pytest.TempPathFactory) -> _Calls:
    return _calls(tmp_path_factory.mktemp("r3154") / "redis", _REDIS, "c")


@pytest.fixture(scope="module")
def cpp(tmp_path_factory: pytest.TempPathFactory) -> _Calls:
    return _calls(tmp_path_factory.mktemp("x3154") / "cxx", _CPP, "cpp")


def test_main_calls_the_extern_now_it_links_against(cstatic: _Calls) -> None:
    callees = {to for (src, to) in cstatic if src == "main.main"}
    assert callees == {"z.now"}, cstatic


def test_another_files_static_gets_no_cross_file_callers(
    cstatic: _Calls, redis: _Calls
) -> None:
    assert [src for (src, to) in cstatic if to == "a.now"] == ["a.a_tick"], cstatic
    assert redis.get(("src.aof.aof", "src.server.mstime")) == "heuristic", redis
    assert ("src.aof.aof", "src.quicklist.mstime") not in redis, redis


def test_the_cache_keeps_answers_with_and_without_a_language_apart(
    tmp_path: Path,
) -> None:
    # A resolve that names no language skips C's rules and guesses another
    # file's `static`; the same name resolved for a C caller afterwards must
    # not get that guess back from the cache (#3822).
    _write(
        tmp_path,
        {
            "a.c": "int run(void) { return 1; }\n",
            "b.c": "static int handler(void) { return 1; }\n",
        },
    )
    updater = create_and_run_updater(tmp_path, MagicMock(), skip_if_missing="c")
    resolver = updater.factory.call_processor._resolver
    resolver.reset_resolution_caches()
    module = f"{updater.project_name}.a"
    bare = resolver.resolve_function_call("handler", module)
    assert bare is not None
    assert bare[1] == f"{updater.project_name}.b.handler"
    assert resolver.last_resolution == cs.EdgeResolution.HEURISTIC
    named = resolver.resolve_function_call(
        "handler", module, language=cs.SupportedLanguage.C
    )
    assert named is None


def test_a_cpp_file_scope_static_stays_in_its_file(cpp: _Calls) -> None:
    assert ("l.other", "k.hidden") not in cpp, cpp


def test_a_cpp_static_overload_leaves_the_extern_one_linkable(
    tmp_path: Path,
) -> None:
    # `a.f` is the `static f(int)` prototype, `a.f@2` the extern `f(double)`;
    # `a.p` is the extern `p(double)`, `a.p@10` the `static p(int)`.
    calls = _calls(tmp_path / "overloads", _CPP_OVERLOADS, "cpp")
    callees = {to for (src, to) in calls if src == "b.g"}
    assert callees == {"a.f@2", "a.h@4", "a.n.k", "a.m", "a.p"}, calls


def test_a_static_is_matched_to_its_file_not_a_qn_prefix(tmp_path: Path) -> None:
    calls = _calls(tmp_path / "prefix", _PREFIX, "c")
    assert ("main.main", "other.helper") in calls, calls
    assert ("main.main", "main.h.helper") not in calls, calls
    assert ("a.caller", "z.now") in calls, calls
    assert ("a.caller", "a.b.now") not in calls, calls
    assert ("a.b.bb", "a.b.now") in calls, calls


def _updater(
    root: Path, store: _StatefulIngestor, capture: CaptureSelection | None = None
) -> GraphUpdater:
    parsers, queries = load_parsers()
    return GraphUpdater(
        ingestor=store,
        repo_path=root,
        parsers=parsers,
        queries=queries,
        capture=capture,
    )


def test_a_header_reaches_the_statics_of_the_file_that_includes_it(
    tmp_path: Path,
) -> None:
    calls = _calls(tmp_path / "includer", _INCLUDER, "c")
    assert ("util.wrap", "main.helper") in calls, calls
    assert ("util.wrap", "a.early") in calls, calls
    # Negative: no file compiling lone.h defines or includes either static.
    assert ("lone.solo", "main.helper") not in calls, calls
    assert ("lone.solo", "a.early") not in calls, calls


_TWO_UP = {
    "early.h": "static inline int early(void) { return 2; }\n",
    "main.c": (
        "static int helper(void) { return 1; }\n"
        '#include "early.h"\n#include "mid.h"\n'
        "int main(void) { return 0; }\n"
    ),
    "mid.h": '#include "util.h"\n',
    "util.h": "static inline int wrap(void) { return helper() + early(); }\n",
    "lone.c": '#include "lone.h"\nint lone(void) { return 0; }\n',
    "lone.h": "int lone(void);\n",
}


_ADDED = "int added(void) { return 3; }\n"


def test_default_capture_does_not_read_unrelated_c_sources_on_small_edit(
    tmp_path: Path,
) -> None:
    # With IMPORTS enabled (default), editing an ordinary .c file uses saved
    # graph IMPORTS edges instead of scanning all C sources on disk.
    if "c" not in load_parsers()[0]:
        pytest.skip("c parser not available")
    root = tmp_path / "repo"
    _write(root, _TWO_UP)
    store = _StatefulIngestor()
    _updater(root, store).run(force=True)

    _write(root, {"lone.c": _TWO_UP["lone.c"] + _ADDED})
    force_mtime_after_cache(root, root / "lone.c")
    orig_read_bytes = Path.read_bytes
    read_paths: list[Path] = []

    def tracking_read_bytes(self: Path) -> bytes:
        read_paths.append(self)
        return orig_read_bytes(self)

    synced = _updater(root, store)
    with (
        patch.object(
            GraphUpdater,
            "_c_include_candidates",
            side_effect=AssertionError("unexpected whole-repo C source scan"),
        ),
        patch.object(Path, "read_bytes", tracking_read_bytes),
    ):
        synced.reingest([root / "lone.c"])
    c_reads = {p.name for p in read_paths if p.suffix in {".c", ".h"}}
    assert "main.c" not in c_reads, c_reads
    assert "mid.h" not in c_reads, c_reads
    assert "util.h" not in c_reads, c_reads
    held = {_short(qn) for qn in synced.factory.import_processor.import_mapping}
    assert held == {"lone", "lone.h"}, held


_MODULE_DECLARATION = {
    "foo.cpp": "int helper();\nint use() { return helper(); }\n",
    "z.cpp": "int helper() { return 42; }\n",
    "a.cpp": (
        "export module foo;\n"
        "static int helper() { return 1; }\n"
        "int a() { return helper(); }\n"
    ),
}


def test_a_module_declaration_is_no_include(tmp_path: Path) -> None:
    calls = _calls(tmp_path / "moddecl", _MODULE_DECLARATION, "cpp")
    assert ("foo.use", "z.helper") in calls, calls
    assert ("foo.use", "a.helper") not in calls, calls
    assert ("a.a", "a.helper") in calls, calls
