"""A single JS/TS file indexed by the Rust engine (`cgr index path/to/file.ts`).

Such a run walks its target alone, while what the target imports, calls and
extends is in files the graph holds, so the engine reads those beside it
(`GraphUpdater._engine_walk`) and writes the target's rows. These tests hold
the graph it leaves to a fresh index's.
"""

from __future__ import annotations

import json
from collections.abc import Collection, Mapping, Sequence
from pathlib import Path

import pytest

from codebase_rag import constants as cs
from codebase_rag import engine_frame, js_ts_engine
from codebase_rag.graph_updater import GraphUpdater
from codebase_rag.tests.test_go_engine_incremental import _repo, _write
from codebase_rag.tests.test_go_engine_single_file import Indexed

# Each repository, with an edit of one file that a run of that file alone
# settles: no other file's own rows change with it.
_SETTLED: dict[str, tuple[dict[str, str], dict[str, str]]] = {
    "calls_across_files": (
        {
            "a/make.ts": "export function make() {}\nexport function other() {}\n",
            "a/use.ts": "import { make } from './make';\nexport const use = () => make();\n",
        },
        {
            "a/use.ts": (
                "import { make, other } from './make';\n"
                "export const use = () => { make(); other(); };\n"
            )
        },
    ),
    "callee_edited_under_its_caller": (
        {
            "a/make.ts": "export function make() {}\n",
            "a/use.ts": "import { make } from './make';\nexport const use = () => make();\n",
        },
        {
            "a/make.ts": "function log() {}\n\nexport function make() { log(); }\n",
        },
    ),
    "class_behind_a_barrel": (
        {
            "a/base.ts": "export class Base { go() {} }\n",
            "a/index.ts": "export { Base } from './base';\n",
            "a/child.ts": (
                "import { Base } from './index';\n"
                "export class Child extends Base { run() {} }\n"
            ),
        },
        {
            "a/child.ts": (
                "import { Base } from './index';\n"
                "export class Child extends Base { go() {} run() { this.go(); super.go(); } }\n"
            )
        },
    ),
    "commonjs": (
        {
            "lib.js": "exports.run = function run() {};\nexports.stop = () => {};\n",
            "main.js": "const lib = require('./lib');\nlib.run();\n",
        },
        {
            "main.js": (
                "const lib = require('./lib');\nconst { stop } = require('./lib');\n"
                "function main() { lib.run(); stop(); }\n"
            )
        },
    ),
    "tsconfig_paths": (
        {
            "tsconfig.json": '{"compilerOptions": {"paths": {"@lib/*": ["./src/lib/*"]}}}\n',
            "src/lib/text.ts": "export const trim = (s: string) => s;\nexport type Text = string;\n",
            "src/app.ts": "export {};\n",
        },
        {
            "src/app.ts": (
                "import { trim, type Text } from '@lib/text';\n"
                "export const app = (given: Text) => trim(given);\n"
            )
        },
    ),
    "workspace_package": (
        {
            "package.json": '{"name": "root", "workspaces": ["packages/*"]}\n',
            "packages/ui/package.json": '{"name": "@w/ui", "main": "index.js"}\n',
            "packages/ui/index.js": "export function button() {}\n",
            "packages/app/package.json": '{"name": "@w/app"}\n',
            "packages/app/main.js": "export {};\n",
        },
        {
            "packages/app/main.js": (
                "import { button } from '@w/ui';\nexport const show = () => button();\n"
            )
        },
    ),
    "namesake_of_another_language": (
        {
            "p/x.py": "def go():\n    pass\n",
            "p/x.ts": "export function go() {}\n",
            "p/use.ts": "import { go } from './x';\nexport const use = () => go();\n",
        },
        {
            "p/use.ts": (
                "import { go } from './x';\n\nexport const use = () => { go(); go(); };\n"
            )
        },
    ),
    "component": (
        {
            "ui/Button.tsx": "export const Button = () => <b />;\n",
            "ui/App.tsx": (
                "import { Button } from './Button';\nexport const App = () => <Button />;\n"
            ),
            "ui/Page.vue": "<script setup>\nimport { App } from './App';\nApp();\n</script>\n",
        },
        {
            "ui/Page.vue": (
                "<script setup>\nimport { App } from './App';\n"
                "function show() { App(); }\nshow();\n</script>\n"
            )
        },
    ),
}


@pytest.mark.parametrize("corner", _SETTLED)
def test_an_edited_file_run_alone_leaves_a_fresh_indexs_graph(
    corner: str, tmp_path: Path
) -> None:
    files, edit = _SETTLED[corner]
    repo = _repo(tmp_path / "repo", files)
    indexed = Indexed(repo, tmp_path / "scratch")
    indexed.run(force=True)

    _write(repo, edit)
    for key in edit:
        indexed.run(key)

    indexed.assert_fresh()


def test_files_indexed_one_after_another_find_what_the_graph_holds(
    tmp_path: Path,
) -> None:
    # Each file resolves into those indexed before it, and a file on disk the
    # graph holds nothing of adds nothing.
    repo = _repo(
        tmp_path / "repo",
        {
            "p/a.ts": "export class T { m() {} }\n",
            "p/b.ts": "import { T } from './a';\nexport const made = () => new T();\n",
            "p/c.ts": (
                "import { T } from './a';\nimport { made } from './b';\n"
                "import { unseen } from './d';\n"
                "export function use(t: T) { made(); t.m(); unseen(); }\n"
            ),
            "p/d.ts": "export function unseen() {}\n",
        },
    )
    indexed = Indexed(repo, tmp_path / "scratch")

    for key in ("p/a.ts", "p/b.ts", "p/c.ts"):
        indexed.run(key)

    assert indexed.calls("demo.p.c.use", '"demo.p.b.made"')
    assert indexed.calls("demo.p.c.use", '"demo.p.a.T.m"')
    named = {
        json.loads(line.split("\t")[2]) for line in indexed.graph if line[0] == "N"
    }
    assert "demo.p.c.use" in named
    assert not any(name.startswith("demo.p.d") for name in named)
    # What the next sync, which reads p/d.ts, reads this file again by.
    assert any(
        '"demo.p.c"' in line and '"unresolved_references":["demo.p.d"' in line
        for line in indexed.graph
    )
    indexed.run()
    indexed.assert_fresh()


def test_a_file_changed_since_the_graph_took_it_is_settled_by_the_next_sync(
    tmp_path: Path,
) -> None:
    # The run resolves `added` in what the disk holds of q, which the graph
    # does not: the next sync reads q, and the caller again with it.
    repo = _repo(
        tmp_path / "repo",
        {
            "q.ts": "export function old() {}\n",
            "p.ts": "import { old } from './q';\nexport function f() { old(); }\n",
        },
    )
    indexed = Indexed(repo, tmp_path / "scratch")
    indexed.run(force=True)
    _write(
        repo,
        {
            "q.ts": "export function old() {}\n\nexport function added() {}\n",
            "p.ts": (
                "import { added, old } from './q';\n"
                "export function f() { old(); added(); }\n"
            ),
        },
    )

    indexed.run("p.ts")

    assert indexed.calls("demo.p.f", '"demo.q.old"')
    assert not indexed.calls("demo.p.f", '"demo.q.added"')

    indexed.run()

    assert indexed.calls("demo.p.f", '"demo.q.added"')
    indexed.assert_fresh()


def test_a_graph_that_cannot_say_which_files_it_holds_is_left_as_it_was(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Read alone, use.ts would lose its call and the next sync would skip the
    # file: the run stops before it writes.
    files, edit = _SETTLED["calls_across_files"]
    repo = _repo(tmp_path / "repo", files)
    indexed = Indexed(repo, tmp_path / "scratch")
    indexed.run(force=True)
    before = indexed.graph
    _write(repo, edit)

    with monkeypatch.context() as patch:
        patch.setattr(GraphUpdater, "_existing_module_paths", lambda _self: None)
        with pytest.raises(RuntimeError, match="module paths"):
            indexed.run("a/use.ts")

    assert indexed.stored() == before
    indexed.run()
    indexed.assert_fresh()


def test_a_file_of_another_language_reads_no_js_or_ts(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    files, _edit = _SETTLED["calls_across_files"]
    repo = _repo(tmp_path / "repo", {**files, "app.py": "def f():\n    pass\n"})
    indexed = Indexed(repo, tmp_path / "scratch")
    indexed.run(force=True)
    asked: list[Sequence[engine_frame.ModuleClaim]] = []
    real = js_ts_engine.js_ts_read_ahead

    def counted(
        repo_path: Path,
        project_name: str,
        claims: Sequence[engine_frame.ModuleClaim],
        exclude_paths: Collection[str] | None,
        unignore_paths: Collection[str] | None,
        sources: Mapping[str, bytes],
        groups: js_ts_engine.JsTsMemberGroups,
    ) -> object:
        asked.append(claims)
        return real(
            repo_path,
            project_name,
            claims,
            exclude_paths,
            unignore_paths,
            sources,
            groups,
        )

    monkeypatch.setattr(js_ts_engine, "js_ts_read_ahead", counted)
    _write(repo, {"app.py": "def f():\n    pass\n\n\ndef g():\n    f()\n"})

    indexed.run("app.py")

    assert asked == []
    monkeypatch.undo()
    assert not [
        line
        for line in indexed.graph
        if line.startswith("E\tCALLS\t")
        and json.loads(line.split("\t")[3]) == "demo.app.g"
        and cs.EXT_TS in line
    ]
    indexed.assert_fresh()
