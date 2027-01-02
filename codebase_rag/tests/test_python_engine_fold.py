"""The names a run's Python files take in one registry, on the Rust engine
against Python's.

docs/reports/PHASE4_PYTHON.md, step 4a: pass 2 registers every file's
definitions in one registry, in walk order, so a file's names depend on the
files before it: a module two files would claim goes to the first, a second
definition of a name takes `@line`, and another language's definition holds
its name as a Python one does. These tests index repositories
with Python under the preview and hold the engine's fold
(`GraphUpdater.python_engine_index`) to the run's own registry: each
definition, its label, the names it is found by and its namesakes, and the
name of each file's module.
"""

from __future__ import annotations

import random
import shutil
from collections import defaultdict
from collections.abc import Mapping, Sequence
from pathlib import Path
from textwrap import indent
from typing import NamedTuple

import pytest

from codebase_rag import constants as cs
from codebase_rag import engine_frame, index_engine, python_engine
from codebase_rag import exceptions as ex
from codebase_rag.graph_updater import GraphUpdater
from codebase_rag.parser_loader import load_parsers
from codebase_rag.tests.python_engine_beside import fold_beside_pass_2
from codebase_rag.tests.python_engine_corpus import (
    generated_definition_sources,
    notebook,
    python_project,
)
from codebase_rag.types_defs import NodeType, PythonIndexParts
from codebase_rag.utils.path_utils import cached_relative_path
from evals.cgr_graph import _StatefulIngestor

PYTHON = cs.SupportedLanguage.PYTHON
_PROJECT = "proj"
_SEED = 4201
_GENERATED = 60


CORNERS: dict[str, dict[str, str | bytes]] = {
    "a stub beside its module": {
        "a.py": "def f(): pass\nclass C:\n    def m(self): pass\n",
        "a.pyi": "def f(): ...\nclass C:\n    def m(self): ...\n",
    },
    "a package beside a module of its name": {
        "a.py": "def b(): pass\nclass c: pass\n",
        "a/__init__.py": "def f(): pass\n",
        "a/b.py": "def f(): pass\n",
        "a/c/__init__.py": "def m(self): pass\n",
        "a/c/m.py": "class D: pass\n",
    },
    "a class whose methods share a module's names": {
        "a/__init__.py": "class b:\n    def f(self): pass\n    def f(self): pass\n",
        "a/b.py": "def f(): pass\nclass g:\n    def f(self): pass\n",
        "a/b/g.py": "def f(): pass\n",
    },
    "a class that is owed its name": {
        "a/__init__.py": "class b:\n    def f(self): pass\ndef b(): pass\n",
        "a/b.py": "class f: pass\ndef f(): pass\nclass f: pass\n",
        "a/b/f.py": "def g(): pass\n",
    },
    "one name asked for three times at one line and column": {
        "a/__init__.py": "def b():\n    def c():\n        def f(): pass\n",
        "a/b.py": "def c():\n\n        def f(): pass\n",
        "a/b/c.py": "if x:\n    if y:\n        def f(): pass\n",
    },
    "another language's names": {
        "Core.cs": "namespace Util { class Helper { void f() {} } class g {} }\n",
        "Core/Util.py": "def Helper(): pass\nclass g:\n    def f(self): pass\n",
        "b.js": "export function f() {}\nexport class C { m() {} }\n",
        "b.py": "def f(): pass\nclass C:\n    def m(self): pass\n",
        "lib.go": "package lib\n\nfunc F() {}\n",
        "lib.py": "def F(): pass\n",
    },
    "another language's names under a script": {
        "Core.cs": "namespace Util.script { class Helper { void f() {} } class g {} }\n",
        "Core/Util": "#!/usr/bin/env python3\ndef Helper(): pass\ndef g(): pass\n",
    },
    "another language's file after Python's": {
        "Core/Util.py": "def Helper(): pass\nclass g:\n    def f(self): pass\n",
        "Core/Util/x.py": "def f(): pass\n",
        "Late.cs": "namespace Util { class Helper { void f() {} } class g {} }\n",
        "Late/Util.py": "def Helper(): pass\n",
        "Dyn.cs": "namespace A { class B {} }\n",
        "Dyn.py": "class A:\n    class B: pass\n    def B(self): pass\n",
    },
    "a notebook's names": {
        "a.ipynb": notebook("def f(): pass\n", "class C:\n    def m(self): pass\n"),
        "a/ipynb.py": "def f(): pass\nclass C:\n    def m(self): pass\n",
        "a.py": "def ipynb(): pass\n",
        "b.ipynb": notebook("%%time\ndef f(): pass\n", "!ls\ndef f(): pass\n"),
        "r.ipynb": '{"metadata": {"kernelspec": {"language": "R"}}, "nbformat": 4}',
        "r/ipynb.py": "def f(): pass\n",
        "torn.ipynb": '{"cells": [',
        "torn/ipynb.py": "def f(): pass\n",
    },
    "a script": {
        "tool": "#!/usr/bin/env python3\ndef f(): pass\n",
        "tool.py": "def script(): pass\ndef f(): pass\n",
        "sub/tool": "#!/usr/bin/env python3\nclass script: pass\n",
    },
    "a file that cannot be read": {
        "a.py": b"# coding: no-such-codec\ndef f(): pass\n",
        "a.pyi": "def f(): ...\n",
        "a/__init__.py": "def f(): pass\n",
    },
    "no definition at all": {"a.py": "", "b.py": "x = 1\n"},
}


class _Run(NamedTuple):
    """A repository indexed with Python under the preview, and its graph."""

    updater: GraphUpdater
    store: _StatefulIngestor


def _run(repo: Path, state: Path, files: Mapping[str, str | bytes]) -> _Run:
    for rel, data in files.items():
        path = repo / rel
        path.parent.mkdir(parents=True, exist_ok=True)
        text = data if isinstance(data, bytes) else data.encode(cs.ENCODING_UTF8)
        path.write_bytes(text)
    return _indexed(repo, state, _StatefulIngestor(), force=True)


def _indexed(repo: Path, state: Path, store: _StatefulIngestor, *, force: bool) -> _Run:
    parsers, queries = load_parsers()
    updater = GraphUpdater(
        ingestor=store,
        repo_path=repo,
        parsers=parsers,
        queries=queries,
        project_name=_PROJECT,
        skip_embeddings=True,
        state_dir=state,
        index_engine=index_engine.parse_index_engine(f"{PYTHON}=rust"),
    )
    updater.run(force=force)
    return _Run(updater, store)


def _files_apart(updater: GraphUpdater, index: PythonIndexParts) -> list[str]:
    """The modules the run named otherwise than the fold."""
    modules = {
        cached_relative_path(path, updater.repo_path).as_posix(): module_qn
        for module_qn, path in updater.factory.definition_processor.module_qn_to_file_path.items()
    }
    named = {path: qn for qn, path in index.modules.items()}
    apart = [
        f"{path}: python {modules.get(path)} engine {named.get(path)}"
        for path in sorted(modules.keys() | named.keys())
        if modules.get(path) != named.get(path)
    ]
    for file in index.files:
        if file.module_qn != modules.get(file.path):
            apart.append(f"{file.path} was read as {file.module_qn}")
        if file.rows[0].qualified_name != file.module_qn:
            apart.append(f"{file.path} has the Module {file.rows[0].qualified_name}")
    return apart


def _python_names(run: _Run) -> dict[str, NodeType]:
    """What the run's registry holds of the Python files."""
    registry = run.updater.function_registry
    return {
        qn: label
        for qn, label in registry.items()
        if registry.language_of(qn) == PYTHON
    }


def _names_apart(run: _Run, index: PythonIndexParts) -> list[str]:
    """Where the run's registry and the fold's differ."""
    registry = run.updater.function_registry
    python = _python_names(run)
    engine = {held.qualified_name: held.label for held in index.definitions}
    apart = [
        f"{qn}: python {python.get(qn)} engine {engine.get(qn)}"
        for qn in sorted(python.keys() | engine.keys())
        if python.get(qn) != engine.get(qn)
    ]
    found: defaultdict[str, set[str]] = defaultdict(set)
    for held in index.definitions:
        last = held.qualified_name.rpartition(cs.SEPARATOR_DOT)[2]
        found[last].add(held.qualified_name)
        found[held.name].add(held.qualified_name)
        if held.qualified_name not in registry.variants(held.natural):
            apart.append(f"{held.qualified_name} is no namesake of {held.natural}")
    for name, names in run.updater.simple_name_lookup.items():
        if (own := {qn for qn in names if qn in python}) != found.get(name, set()):
            apart.append(f"{name}: python {own} engine {found.get(name)}")
    rows = [row.qualified_name for file in index.files for row in file.rows[1:]]
    if rows != [held.qualified_name for held in index.definitions]:
        apart.append("the files' rows are not the definitions")
    return apart


def _assert_same(run: _Run) -> PythonIndexParts:
    index = run.updater.python_engine_index
    assert index is not None
    apart = _files_apart(run.updater, index) + _names_apart(run, index)
    assert not apart, f"{len(apart)} differ\n" + "\n".join(apart[:20])
    return index


@pytest.fixture(autouse=True)
def _previewed(monkeypatch: pytest.MonkeyPatch) -> None:
    fold_beside_pass_2(monkeypatch)


# The names a crowded repository's files, packages, classes and functions all
# draw from, so that one's qualified name is often another's.
_CROWDED = ("run", "Box", "make", "script", "ipynb", "py")
_FOLDERS = ("", "run/", "Box/", "Box/make/", "run/script/", "script/")


def _crowded_python(rng: random.Random, depth: int = 0) -> str:
    """Definitions of a few names, often twice in one scope."""
    text = ""
    for _ in range(rng.randrange(1, 4)):
        name, drawn = rng.choice(_CROWDED), rng.random()
        if depth < 3 and drawn < 0.5:
            head = f"class {name}:\n"
        elif depth < 3 and drawn < 0.6:
            head = f"def {name}():\n"
        else:
            text += f"def {name}(): pass\n"
            continue
        text += head + indent(_crowded_python(rng, depth + 1), "    ")
    return text


def _crowded_csharp(rng: random.Random) -> str:
    """Classes in a namespace, whose names stand under the folder's modules."""
    space = ".".join(rng.choices(_CROWDED, k=rng.randrange(1, 3)))
    classes = " ".join(
        f"class {name} {{ void {rng.choice(_CROWDED)}() {{}} }}"
        for name in rng.sample(_CROWDED, 2)
    )
    return f"namespace {space} {{ {classes} }}\n"


def _crowded_repository(rng: random.Random) -> dict[str, str | bytes]:
    files: dict[str, str | bytes] = {}
    for folder in rng.sample(_FOLDERS, rng.randrange(2, len(_FOLDERS))):
        for name in (*rng.sample(_CROWDED, 2), "__init__"):
            drawn = rng.random()
            if drawn < 0.6 or name == "__init__":
                files[f"{folder}{name}.py"] = _crowded_python(rng)
            elif drawn < 0.75:
                cells = _crowded_python(rng), _crowded_python(rng)
                files[f"{folder}{name}.ipynb"] = notebook(*cells)
            elif drawn < 0.85:
                files[f"{folder}{name}.cs"] = _crowded_csharp(rng)
            elif drawn < 0.95:
                script = f"#!/usr/bin/env python3\n{_crowded_python(rng)}"
                files[f"{folder}{name}_tool"] = script
            else:
                files[f"{folder}{name}.js"] = f"export function {name}() {{}}\n"
    return files


@pytest.fixture(scope="module")
def crowded(tmp_path_factory: pytest.TempPathFactory) -> _Run:
    """Generated repositories, each a folder of one, indexed in one run: two
    runs of files of their own names would cost a run each."""
    rng = random.Random(_SEED)
    files = {
        f"r{number}/{path}": text
        for number in range(_GENERATED)
        for path, text in _crowded_repository(rng).items()
    }
    sources = generated_definition_sources(rng, _GENERATED)
    files.update((f"s{n}/run/Box.py", text) for n, text in enumerate(sources))
    files.update((f"s{n}/run.py", text) for n, text in enumerate(reversed(sources)))
    root = tmp_path_factory.mktemp("python_fold")
    with pytest.MonkeyPatch.context() as patch:
        fold_beside_pass_2(patch)
        return _run(root / "repo", root / "state", files)


def _claims(*paths: str) -> list[engine_frame.ModuleClaim]:
    return [
        engine_frame.ModuleClaim(place, path, PYTHON)
        for place, path in enumerate(paths)
    ]


def _folded(
    repo: Path,
    claims: list[engine_frame.ModuleClaim],
    held: Sequence[engine_frame.RawPythonHeldName] = (),
) -> PythonIndexParts:
    project = python_project(repo, _PROJECT)
    return python_engine.python_index(repo, project, claims, None, None, held)


@pytest.mark.parametrize("corner", CORNERS)
def test_every_name_is_the_one_pass_2_gives(corner: str, tmp_path: Path) -> None:
    _assert_same(_run(tmp_path / "repo", tmp_path / "state", CORNERS[corner]))


class TestOnGeneratedRepositories:
    def test_every_name_is_the_one_pass_2_gives(self, crowded: _Run) -> None:
        index = _assert_same(crowded)

        taken = [
            held for held in index.definitions if held.qualified_name != held.natural
        ]
        assert len(taken) > 200
        assert not index.unreadable

    def test_on_one_thread_two_and_every_core(
        self, crowded: _Run, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        repo = crowded.updater.repo_path
        paths = sorted(path.relative_to(repo).as_posix() for path in repo.rglob("*.py"))

        def on(threads: int) -> PythonIndexParts:
            made = engine_frame.new_engine(threads)
            assert made is not None, "the extension lacks the engine; rebuild the crate"
            monkeypatch.setattr(engine_frame, "engine", lambda: made)
            return _folded(repo, _claims(*paths))

        one = on(1)
        names = [row.qualified_name for file in one.files for row in file.rows]
        leads = one.linked.follow(names, True)

        assert len(one.files) == len(paths)
        for more in (on(2), on(0)):
            # A handle equals itself alone: what it answers is compared.
            assert more._replace(linked=one.linked) == one
            assert more.linked.follow(names, True) == leads


class TestAFileThatCannotBeRead:
    def test_claims_no_module_and_leaves_its_name_to_the_next(
        self, tmp_path: Path
    ) -> None:
        (tmp_path / "a").mkdir()
        (tmp_path / "a" / "__init__.py").write_text("def f(): pass\n")

        index = _folded(tmp_path, _claims("a.py", "a/__init__.py", "gone.py"))

        assert index.unreadable == ("a.py", "gone.py")
        assert index.modules == {f"{_PROJECT}.a": "a/__init__.py"}
        assert [file.module_qn for file in index.files] == [f"{_PROJECT}.a"]
        assert [held.qualified_name for held in index.definitions] == [
            f"{_PROJECT}.a.f"
        ]


class TestHeldNames:
    def test_a_definition_takes_its_line_beside_a_held_name(
        self, tmp_path: Path
    ) -> None:
        (tmp_path / "a.py").write_text("class C:\n    def m(self): pass\n")
        taken = (f"{_PROJECT}.a.C", f"{_PROJECT}.a.C", 0, 0, None, "Class", True)

        index = _folded(tmp_path, _claims("a.py"), [taken])

        names = [(held.qualified_name, held.natural) for held in index.definitions]
        assert names == [
            (f"{_PROJECT}.a.C@1", f"{_PROJECT}.a.C"),
            (f"{_PROJECT}.a.C@1.m", f"{_PROJECT}.a.C@1.m"),
        ]


class TestTheRunsThatFold:
    def test_a_second_run_of_the_updater_folds_again(self, tmp_path: Path) -> None:
        run = _run(tmp_path / "repo", tmp_path / "state", {"a.py": "def f(): pass\n"})
        (tmp_path / "repo" / "a.py").write_text("def g(): pass\n")

        run.updater.run(force=True)

        index = _assert_same(run)
        assert [held.name for held in index.definitions] == ["g"]

    def test_a_sync_folds_the_files_it_leaves_alone_too(
        self, crowded: _Run, tmp_path: Path
    ) -> None:
        """The run's registry holds what the store kept of them by then."""
        repo = tmp_path / "repo"
        shutil.copytree(crowded.updater.repo_path, repo)
        run = _run(repo, tmp_path / "state", {})
        rng = random.Random(_SEED + 1)
        for path in rng.sample(sorted(repo.rglob("*.py")), 25):
            if rng.random() < 0.3:
                path.unlink()
            else:
                path.write_text(_crowded_python(rng))
        (repo / "added.py").write_text(_crowded_python(rng))

        synced = _indexed(repo, tmp_path / "state", run.store, force=False)

        index = _assert_same(synced)
        assert len(index.files) > 2 * len(synced.updater._reparsed_file_keys)

    def test_a_re_ingest_folds_the_tree_as_it_is_then(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.undo()
        monkeypatch.setattr(index_engine, "PREVIEW", frozenset({PYTHON}))
        files = {"a.py": "def f(): pass\n", "b.py": "def h(): pass\n"}
        run = _run(tmp_path / "repo", tmp_path / "state", files)
        (tmp_path / "repo" / "a.py").write_bytes(b"def g(): pass\n")

        run.updater.reingest([tmp_path / "repo" / "a.py"])

        index = _assert_same(run)
        names = [held.qualified_name for held in index.definitions]
        assert names == [f"{_PROJECT}.a.g", f"{_PROJECT}.b.h"]

    def test_an_extension_without_it_is_refused(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setattr(engine_frame, "engine", lambda: None)

        with pytest.raises(RuntimeError) as raised:
            _folded(tmp_path, [])

        assert str(raised.value) == ex.PYTHON_ENGINE_MISSING
