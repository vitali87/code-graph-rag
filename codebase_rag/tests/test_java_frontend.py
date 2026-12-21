# Bundled javac fact provider, PR1 of issue #1181. Java's heuristics match by
# name and ARITY, so two same-arity overloads are indistinguishable to them;
# javac attributes each call to the declaration the language actually selects.
# This PR ships the provider only -- resolver consumption is the follow-up, so
# these tests assert the FACTS, not graph edges.
from __future__ import annotations

import subprocess
import tomllib
from fnmatch import fnmatch
from pathlib import Path

import pytest

from codebase_rag import constants as cs
from codebase_rag.parsers.java_frontend import frontend as java_frontend_module
from codebase_rag.parsers.java_frontend import (
    java_frontend_available,
    resolve_java_frontend,
    run_java_frontend,
)
from codebase_rag.parsers.java_frontend.frontend import _compile_tool, _parse_payload

_WIDGET = (
    "package com.app;\n\n"
    "public class Widget {\n"
    "    public String handle(String text) {\n        return text;\n    }\n\n"
    "    public String handle(int count) {\n"
    "        return String.valueOf(count);\n    }\n}\n"
)
_CALLER = (
    "package com.app;\n\n"
    "import java.util.ArrayList;\nimport java.util.List;\n\n"
    "public class Caller {\n"
    "    public String run() {\n"
    "        Widget widget = new Widget();\n"
    "        List<String> items = new ArrayList<>();\n"
    "        items.add(widget.handle(42));\n"
    '        return widget.handle("text");\n    }\n}\n'
)


# Byte-identical geometry in two files: the same callee name at the same line
# and column, each binding inside its own file.
_TWIN = (
    "package com.app;\n\n"
    "public class {name} {{\n"
    "    public String pick() {{\n        return make();\n    }}\n\n"
    '    public String make() {{\n        return "x";\n    }}\n}}\n'
)


def _write_repo(repo: Path) -> None:
    package = repo / "src/main/java/com/app"
    package.mkdir(parents=True)
    (package / "Widget.java").write_text(_WIDGET, encoding="utf-8")
    (package / "Caller.java").write_text(_CALLER, encoding="utf-8")


def test_parse_payload_defaults_and_wheel_packaging() -> None:
    facts = _parse_payload(
        '{"calls": [{"file": "A.java", "line": 5, "col": 8, "name": "handle",'
        ' "tfile": "B.java", "tline": 3, "tcol": 4}],'
        ' "externals": [{"file": "A.java", "line": 9, "col": 2, "name": "add"}]}'
    )
    assert facts.call_sites[("A.java", 5, 8, "handle")].target_line == 3
    assert facts.external_sites == {("A.java", 9, 2, "add")}

    for bad in (
        "",
        "not json",
        "[1, 2]",
        "{}",
        '{"calls": null}',
        '{"externals": 5}',
        '{"calls": {}}',
    ):
        empty = _parse_payload(bad)
        assert empty.call_sites == {}, bad
        assert empty.external_sites == set(), bad

    partial = _parse_payload(
        '{"calls": [{"file": "A.java", "line": "x", "col": 8, "name": "h",'
        ' "tfile": "B.java", "tline": 3, "tcol": 4},'
        ' {"file": "A.java", "line": 5, "col": 8, "name": "h",'
        ' "tfile": "B.java", "tline": 3, "tcol": 4}],'
        ' "externals": [{"file": "A.java", "name": "broken"}]}'
    )
    assert list(partial.call_sites) == [("A.java", 5, 8, "h")]
    assert partial.external_sites == set()

    assert resolve_java_frontend() == cs.JavaFrontend.HEURISTIC

    root = Path(__file__).resolve().parents[2]
    config = tomllib.loads((root / "pyproject.toml").read_text(encoding="utf-8"))
    patterns = config["tool"]["setuptools"]["package-data"]["codebase_rag"]
    source = java_frontend_module._TOOL_SRC / java_frontend_module._TOOL_SOURCE
    relative = source.relative_to(root / "codebase_rag").as_posix()
    assert any(fnmatch(relative, pattern) for pattern in patterns)


def _seeded_cache(tmp_path: Path, name: str) -> tuple[Path, Path, Path]:
    cache = tmp_path / name
    out = cache / "out"
    (out / "cgr").mkdir(parents=True)
    published = out / "cgr/Frontend.class"
    published.write_bytes(b"good")
    return cache, out, published


def _staging_writer(returncode: int):
    def fake_run(command, **kwargs):
        staging = Path(command[2])
        (staging / "cgr").mkdir(parents=True, exist_ok=True)
        (staging / "cgr/Frontend.class").write_bytes(b"partial")
        return subprocess.CompletedProcess(command, returncode, "", "boom")

    return fake_run


def test_compile_tool_staging_failure_timeout_and_success(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Failed build preserves published cache and removes staging.
    c1, o1, p1 = _seeded_cache(tmp_path, "fail")
    monkeypatch.setattr(
        java_frontend_module.subprocess, "run", _staging_writer(returncode=1)
    )
    assert _compile_tool("javac", c1, o1) is False
    assert p1.read_bytes() == b"good"
    assert not (c1 / "staging").exists()

    # Timed-out build preserves cache and cleans staging.
    c2, o2, p2 = _seeded_cache(tmp_path, "timeout")

    def timeout_run(command, **kwargs):
        staging = Path(command[2])
        (staging / "cgr").mkdir(parents=True, exist_ok=True)
        raise subprocess.TimeoutExpired(command, 1)

    monkeypatch.setattr(java_frontend_module.subprocess, "run", timeout_run)
    assert _compile_tool("javac", c2, o2) is False
    assert p2.read_bytes() == b"good"
    assert not (c2 / "staging").exists()

    # Successful build publishes new cache and removes staging.
    c3, o3, p3 = _seeded_cache(tmp_path, "ok")
    monkeypatch.setattr(
        java_frontend_module.subprocess, "run", _staging_writer(returncode=0)
    )
    assert _compile_tool("javac", c3, o3) is True
    assert p3.read_bytes() == b"partial"
    assert not (c3 / "staging").exists()


@pytest.mark.skipif(
    not java_frontend_available(), reason="javac frontend needs a working JDK"
)
def test_javac_frontend_attribution_annotations_and_utf8(tmp_path: Path) -> None:
    # Same-arity overloads bind by argument type; JDK calls become external proofs.
    r1 = tmp_path / "overloads"
    _write_repo(r1)
    f1 = run_java_frontend(r1)
    caller = "src/main/java/com/app/Caller.java"
    widget = "src/main/java/com/app/Widget.java"
    targets = {
        key[1]: (site.target_file, site.target_line)
        for key, site in f1.call_sites.items()
        if key[0] == caller and key[3] == "handle"
    }
    assert targets[10] == (widget, 8)
    assert targets[11] == (widget, 4)
    assert {"add", "valueOf"} <= {key[3] for key in f1.external_sites}
    assert not {key for key in f1.call_sites if key in f1.external_sites}

    # Identical geometry across two files keeps both sites.
    r2 = tmp_path / "twins"
    pkg2 = r2 / "src/main/java/com/app"
    pkg2.mkdir(parents=True)
    for name in ("Alpha", "Beta"):
        (pkg2 / f"{name}.java").write_text(_TWIN.format(name=name), encoding="utf-8")
    f2 = run_java_frontend(r2)
    assert {
        key[0]: site.target_file
        for key, site in f2.call_sites.items()
        if key[3] == "make"
    } == {
        "src/main/java/com/app/Alpha.java": "src/main/java/com/app/Alpha.java",
        "src/main/java/com/app/Beta.java": "src/main/java/com/app/Beta.java",
    }

    # Declaration name wins over same-named & commented annotations, and UTF-8 identifiers survive.
    r3 = tmp_path / "ann_utf8"
    pkg3 = r3 / "src/main/java/com/app"
    pkg3.mkdir(parents=True)
    (pkg3 / "make.java").write_text(
        'package com.app;\n\npublic @interface make {\n    String value() default "";\n}\n',
        encoding="utf-8",
    )
    (pkg3 / "Annotated.java").write_text(
        "package com.app;\n\npublic class Annotated {\n"
        '    @make("x")\n    public String make() {\n        return "m";\n    }\n\n'
        "    public String pick() {\n        return make();\n    }\n}\n",
        encoding="utf-8",
    )
    (pkg3 / "Commented.java").write_text(
        "package com.app;\n\npublic class Commented {\n"
        '    @/* here */make("x")\n    public String make() {\n        return "m";\n    }\n\n'
        "    public String pick() {\n        return make();\n    }\n}\n",
        encoding="utf-8",
    )
    (pkg3 / "Grusse.java").write_text(
        "package com.app;\n\npublic class Grusse {\n"
        '    public String gr\u00fc\u00dfe() {\n        return "hi";\n    }\n\n'
        "    public String call() {\n        return gr\u00fc\u00dfe();\n    }\n}\n",
        encoding="utf-8",
    )
    f3 = run_java_frontend(r3)
    ann_site = f3.call_sites[("src/main/java/com/app/Annotated.java", 10, 15, "make")]
    assert (ann_site.target_file, ann_site.target_line) == (
        "src/main/java/com/app/Annotated.java",
        5,
    )
    assert (
        f3.call_sites[
            ("src/main/java/com/app/Commented.java", 10, 15, "make")
        ].target_line
        == 5
    )
    assert "gr\u00fc\u00dfe" in {key[3] for key in f3.call_sites}
