from __future__ import annotations

from pathlib import Path
from unittest.mock import MagicMock

import pytest

from codebase_rag.graph_updater import GraphUpdater
from codebase_rag.parser_loader import load_parsers

HELPER = (
    "package com.foo.util;\n\n"
    "public class Helper {\n"
    "    public static int help() { return 1; }\n"
    "    public int inst() { return 2; }\n"
    "}\n"
)
MAIN = (
    "package com.foo.app;\n\n"
    "import com.foo.util.Helper;\n\n"
    "public class Main {\n"
    "    public int run() { return Helper.help(); }\n"
    "    public int runInst() { Helper h = new Helper(); return h.inst(); }\n"
    "}\n"
)


def _run_calls(tmp_path: Path, files: dict[str, str]) -> set[tuple[str, str]]:
    # Build the graph for `files` (repo-relative paths) and return CALLS edges.
    parsers, queries = load_parsers()
    if "java" not in parsers:
        pytest.skip("java parser not available")
    for rel, content in files.items():
        p = tmp_path / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(content, encoding="utf-8")
    mock = MagicMock()
    GraphUpdater(
        ingestor=mock,
        repo_path=tmp_path,
        parsers=parsers,
        queries=queries,
        project_name="repo",
    ).run()
    out: set[tuple[str, str]] = set()
    for c in mock.ensure_relationship_batch.call_args_list:
        if c.args[1] == "CALLS":
            out.add((c.args[0][2], c.args[2][2]))
    return out


def _has(calls: set[tuple[str, str]], caller_suffix: str, callee_suffix: str) -> bool:
    return any(
        a.endswith(caller_suffix) and b.endswith(callee_suffix) for a, b in calls
    )


ENUM_SRC = (
    "package com.foo.util;\n\n"
    "public enum Mode {\n"
    "    FAST, SLOW;\n"
    "    public static Mode parse() { return FAST; }\n"
    "}\n"
)
ENUM_MAIN = (
    "package com.foo.app;\n\n"
    "import com.foo.util.Mode;\n\n"
    "public class EnumMain {\n"
    "    public Mode pick() { return Mode.parse(); }\n"
    "}\n"
)


def test_flat_layout_calls_and_unimported_cross_package_negative(
    tmp_path: Path,
) -> None:
    calls = _run_calls(
        tmp_path,
        {
            "com/foo/util/Helper.java": HELPER,
            "com/foo/app/Main.java": MAIN,
            "com/foo/util/Mode.java": ENUM_SRC,
            "com/foo/app/EnumMain.java": ENUM_MAIN,
            "pkgb/T.java": (
                "package pkgb;\n"
                "public class T { public static int make() { return 1; } }\n"
            ),
            "pkga/Use.java": (
                "package pkga;\nclass Use { int run() { return T.make(); } }\n"
            ),
        },
    )
    assert _has(calls, "app.Main.Main.run()", "util.Helper.Helper.help()")
    assert _has(calls, "app.Main.Main.runInst()", "util.Helper.Helper.inst()")
    assert _has(calls, "app.EnumMain.EnumMain.pick()", "util.Mode.Mode.parse()")
    # Unimported bare cross-package static call must not resolve.
    assert not any(to_val.endswith("T.make()") for _, to_val in calls)


def test_maven_unmarked_nested_and_gradle_multimodule_layouts(tmp_path: Path) -> None:
    maven_calls = _run_calls(
        tmp_path / "maven",
        {
            "src/main/java/com/foo/util/Helper.java": HELPER,
            "src/main/java/com/foo/app/Main.java": MAIN,
        },
    )
    assert _has(maven_calls, "app.Main.Main.run()", "util.Helper.Helper.help()")
    assert _has(maven_calls, "app.Main.Main.runInst()", "util.Helper.Helper.inst()")

    nested_calls = _run_calls(
        tmp_path / "nested",
        {
            "lib/com/foo/util/Helper.java": HELPER,
            "lib/com/foo/app/Main.java": MAIN,
        },
    )
    assert _has(nested_calls, "app.Main.Main.run()", "util.Helper.Helper.help()")

    gradle_calls = _run_calls(
        tmp_path / "gradle",
        {
            "svc-a/src/main/java/com/foo/util/Helper.java": HELPER,
            "svc-b/src/main/java/com/foo/app/Main.java": MAIN,
        },
    )
    assert _has(gradle_calls, "app.Main.Main.run()", "util.Helper.Helper.help()")
    assert _has(gradle_calls, "app.Main.Main.runInst()", "util.Helper.Helper.inst()")
