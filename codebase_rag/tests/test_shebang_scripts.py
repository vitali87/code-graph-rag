"""Script interpreters can supply the parser when the filename cannot (#3210)."""

import os
from pathlib import Path
from unittest.mock import MagicMock

import pytest

from codebase_rag import constants as cs
from codebase_rag.graph_dialects import DIALECT_SQLITE, get_dialect
from codebase_rag.graph_updater import GraphUpdater
from codebase_rag.language_spec import parser_extension
from codebase_rag.parser_loader import load_parsers
from codebase_rag.services.graph_service import MemgraphIngestor
from codebase_rag.tests.conftest import (
    create_and_run_updater,
    get_nodes,
    get_relationships,
)
from codebase_rag.tools.ast_grep_service import AstGrepService

_SCRIPTS = {
    "scripts/report": "#!/usr/bin/env -S python3.12 -u\nfrom ops.metrics import collect\ndef render(): return collect()\n",
    "scripts/deploy": "#!/usr/bin/env bash\ndeploy_release() { echo ok; }\n",
    "scripts/load": "#!/bin/dash\nload_data() { echo ok; }\n",
    "scripts/worker": "#!/usr/bin/node\nfunction notify() { return 1; }\n",
    "scripts/foo.run": "#!/usr/bin/pypy3\ndef job(): pass\n",
    "scripts/run": "#!/usr/bin/env ruby\ndef greet\n  puts 'hi'\nend\n",
    "scripts/check": "#!/usr/bin/env luajit\nfunction verify() end\n",
    "scripts/render": "#!/usr/bin/php8.2\n<?php function show() {}\n",
    "scripts/known.py": "#!/bin/sh\ndef python_wins(): pass\n",
    "scripts/other": "#!/usr/bin/perl\nsub ignored {}\n",
    "ops/__init__.py": "",
    "ops/metrics.py": "def collect(): return 42\n",
}


def _write(root: Path) -> None:
    for name, source in _SCRIPTS.items():
        file = root / name
        file.parent.mkdir(parents=True, exist_ok=True)
        file.write_text(source, encoding="utf-8")


def test_script_definitions_and_calls(tmp_path: Path) -> None:
    pytest.importorskip("ast_grep_py")
    repo = tmp_path / "project"
    _write(repo)
    mock = MagicMock()
    create_and_run_updater(repo, mock)
    names = {
        c.args[1][cs.KEY_QUALIFIED_NAME] for c in get_nodes(mock, cs.NodeLabel.FUNCTION)
    }
    for fn in (
        "report.script.render",
        "deploy.script.deploy_release",
        "load.script.load_data",
        "worker.script.notify",
        "foo.run.job",
        "run.script.greet",
        "check.script.verify",
        "render.script.show",
        "known.python_wins",
    ):
        assert f"project.scripts.{fn}" in names
    edges = {
        (c.args[0][2], c.args[2][2])
        for c in get_relationships(mock, cs.RelationshipType.CALLS)
    }
    assert (
        "project.scripts.report.script.render",
        "project.ops.metrics.collect",
    ) in edges
    assert not any(
        c.args[1].get(cs.KEY_PATH) == "scripts/other"
        for c in get_nodes(mock, cs.NodeLabel.MODULE)
    )


def test_search_uses_the_same_script_languages(tmp_path: Path) -> None:
    pytest.importorskip("ast_grep_py")
    _write(tmp_path)
    service = AstGrepService(str(tmp_path))
    langs = {rel: lang for _, rel, lang in service._iter_source_files(None)}
    assert langs["scripts/report"] == "python"
    assert langs["scripts/deploy"] == "bash"
    assert langs["scripts/run"] == "ruby"
    assert langs["scripts/known.py"] == "python"
    assert "scripts/other" not in langs
    assert "scripts/report" in {
        m["file"] for m in service.search("collect()", language="python")
    }


def test_reingest_switches_and_removes_a_script(tmp_path: Path) -> None:
    pytest.importorskip("ast_grep_py")
    root = tmp_path / "project"
    root.mkdir()
    script = root / "tool"
    script.write_text("#!/bin/sh\nbuild() { echo hi; }\n", encoding="utf-8")
    parsers, queries = load_parsers()
    with MemgraphIngestor(
        host="unused",
        port=0,
        dialect=get_dialect(DIALECT_SQLITE),
        sqlite_path=str(tmp_path / "db.sqlite"),
    ) as graph:
        graph.ensure_constraints()

        def updater() -> GraphUpdater:
            return GraphUpdater(
                ingestor=graph, repo_path=root, parsers=parsers, queries=queries
            )

        def names() -> list[str]:
            graph.flush_all()
            return [
                str(row["qn"])
                for row in graph.fetch_all(
                    "MATCH (f:Function) RETURN f.qualified_name AS qn"
                )
            ]

        updater().run()
        assert names() == ["project.tool.script.build"]
        script.write_text("#!/usr/bin/python3\ndef run(): pass\n", encoding="utf-8")
        updater().reingest(["tool"])
        assert names() == ["project.tool.script.run"]
        script.write_text("#!/usr/bin/awk\n", encoding="utf-8")
        updater().reingest(["tool"])
        assert names() == []


@pytest.mark.parametrize(
    ("header", "suffix"),
    [
        ("#!/bin/ksh", ".sh"),
        ("#!/bin/zsh", ".sh"),
        ("#!/usr/bin/env nodejs", ".js"),
        ("#!  /usr/bin/env python3 -u", ".py"),
        ("#!/usr/bin/lua5.4", ".lua"),
        ("#!/usr/bin/env -S", ""),
        ("#!/bin/awk", ""),
        ("#!python-script", ""),
        ("#!/bin/sh\0data", ""),
        ("#!/bin/" + "x" * 256 + "python", ""),
        ("\n#!/bin/sh", ""),
    ],
)
def test_bounded_interpreter_line(tmp_path: Path, header: str, suffix: str) -> None:
    file = tmp_path / "script"
    file.write_bytes(header.encode() + b"\r\n")
    assert parser_extension(file) == suffix


@pytest.mark.skipif(not hasattr(os, "mkfifo"), reason="needs POSIX pipes")
def test_no_interpreter_read_through_a_link_or_pipe(tmp_path: Path) -> None:
    target = tmp_path / "script"
    target.write_text("#!/bin/sh\n", encoding="utf-8")
    link = tmp_path / "link"
    link.symlink_to(target)
    pipe = tmp_path / "pipe"
    os.mkfifo(pipe)
    assert parser_extension(pipe) == parser_extension(link) == ""


def test_executable_archive_is_not_source(tmp_path: Path) -> None:
    tool = tmp_path / "composer"
    tool.write_bytes(
        b"#!/usr/bin/env php\n<?php\n"
        + b" " * 3400
        + b"__HALT_COMPILER(); ?>\r\n\x01\x00\x00\x00"
    )
    assert parser_extension(tool) == ""


@pytest.mark.parametrize(
    "line",
    [
        "#!/bin/sh\nbuild() { echo hi; }\n",
        "#!/usr/bin/env python3\ndef build(): pass\n",
    ],
)
@pytest.mark.parametrize("script_first", [True, False])
def test_a_script_beside_a_module_of_its_name_keeps_its_own(
    tmp_path: Path, line: str, script_first: bool
) -> None:
    # `tool` and `tool.py` were one Module, `project.tool`, with one path.
    pytest.importorskip("ast_grep_py")
    root = tmp_path / "project"
    root.mkdir()
    files = {"tool": line, "tool.py": "def build(): pass\n"}
    order = sorted(files, reverse=not script_first)
    parsers, queries = load_parsers()
    with MemgraphIngestor(
        host="unused",
        port=0,
        dialect=get_dialect(DIALECT_SQLITE),
        sqlite_path=str(tmp_path / "db.sqlite"),
    ) as graph:
        graph.ensure_constraints()
        for name in order:
            (root / name).write_text(files[name], encoding="utf-8")
            GraphUpdater(
                ingestor=graph, repo_path=root, parsers=parsers, queries=queries
            ).run()
        graph.flush_all()

        def rows(label: str) -> dict[str, str]:
            return {
                str(row["qn"]): str(row["path"])
                for row in graph.fetch_all(
                    f"MATCH (n:{label}) RETURN n.qualified_name AS qn, n.path AS path"
                )
            }

        assert rows("Module") == {
            "project.tool": "tool.py",
            "project.tool.script": "tool",
        }
        assert rows("Function") == {
            "project.tool.build": "tool.py",
            "project.tool.script.build": "tool",
        }
        (root / "tool.py").unlink()
        GraphUpdater(
            ingestor=graph, repo_path=root, parsers=parsers, queries=queries
        ).run()
        graph.flush_all()
        assert rows("Function") == {"project.tool.script.build": "tool"}


def test_a_scripts_relative_imports_start_from_its_folder(tmp_path: Path) -> None:
    repo = tmp_path / "project"
    for name, source in {
        "tools/cli": '#!/usr/bin/env node\nconst near = require("./near");\nconst far = require("../lib/far");\nfunction go() { near.a(); far.b(); }\n',
        "tools/near.js": "exports.a = function a() {};\n",
        "lib/far.js": "exports.b = function b() {};\n",
    }.items():
        (repo / name).parent.mkdir(parents=True, exist_ok=True)
        (repo / name).write_text(source, encoding="utf-8")
    mock = MagicMock()
    create_and_run_updater(repo, mock)
    assert {
        c.args[2][2]
        for c in get_relationships(mock, cs.RelationshipType.CALLS)
        if c.args[0][2] == "project.tools.cli.script.go"
    } == {"project.tools.near.a", "project.lib.far.b"}
