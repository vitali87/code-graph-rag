"""Where a name imported from a Python module leads, on the Rust engine
against Python's walk.

docs/reports/PHASE4_PYTHON.md, step 4a: once every file of a run is named,
stage 6 points each import at a module Python can load
(`ImportProcessor.point_imports_at_own_language_siblings`), and the passes
after it follow a name through the modules that re-export it
(`follow_reexports`), by what each module's imports bind
(`python_star_rules`) or by what its names hold once it has run
(`python_runtime_star_rules`). These tests index repositories with Python
under the preview and hold the engine's answer
(`PythonIndexParts.linked`) to Python's, for every name the modules import,
bind or define.
"""

from __future__ import annotations

import random
from collections.abc import Iterator
from pathlib import Path
from textwrap import indent

import pytest

from codebase_rag import constants as cs
from codebase_rag import index_engine
from codebase_rag.graph_updater import GraphUpdater
from codebase_rag.parser_loader import load_parsers
from codebase_rag.parsers.utils import PythonStarRules, follow_reexports
from codebase_rag.tests.python_engine_corpus import notebook
from codebase_rag.types_defs import PythonIndexParts
from evals.cgr_graph import _StatefulIngestor

PYTHON = cs.SupportedLanguage.PYTHON
_PROJECT = "proj"
_SEED = 5301
_GENERATED = 120

type Files = dict[str, str]

# What the generated modules bind, and what they are called: few, so that one
# star import often takes what another bound.
_NAMES = ("run", "Box", "make", "_own")
_MODULES = ("a", "b", "c", "d")


# Stands for a generated package's own name in its modules.
_PACKAGE = "PACKAGE"


def _source(rng: random.Random) -> str:
    """A module of the package, however a statement names it."""
    name = rng.choice(_MODULES)
    return rng.choice(
        (f".{name}", f".{name}", ".", ".sub.a", "..", f"{_PACKAGE}.{name}", "other.lib")
    )


def _expression(rng: random.Random) -> str:
    name = rng.choice(_NAMES)
    return rng.choice((name, name, f"{rng.choice(_MODULES)}.{name}", "1", f"{name}()"))


def _plain(rng: random.Random) -> str:
    name, other, module = rng.choice(_NAMES), rng.choice(_NAMES), rng.choice(_MODULES)
    drawn = rng.randrange(14)
    if drawn < 5:
        return f"from {_source(rng)} import *\n"
    if drawn < 7:
        return f"from {_source(rng)} import {name}\n"
    if drawn == 7:
        return f"from {_source(rng)} import {name} as {other}\n"
    if drawn == 8:
        return f"from . import {module}\n"
    if drawn == 9:
        return f"import {_PACKAGE}.{module} as {rng.choice((module, name))}\n"
    if drawn == 10:
        return rng.choice((f"def {name}(): pass\n", f"class {name}: pass\n"))
    if drawn == 11:
        return f"del {name}\n"
    return f"{name} = {_expression(rng)}\n"


def _statement(rng: random.Random, depth: int) -> str:
    if depth == 2 or rng.random() < 0.7:
        return _plain(rng)
    body = indent(_block(rng, depth + 1), "    ")
    other = indent(_block(rng, depth + 1), "    ")
    return rng.choice(
        (
            f"if flag:\n{body}",
            f"if flag:\n{body}else:\n{other}",
            f"try:\n{body}except ImportError:\n{other}",
            f"if TYPE_CHECKING:\n{body}",
            f"for item in items:\n{body}",
            f"with suppress(ImportError):\n{body}",
        )
    )


def _block(rng: random.Random, depth: int) -> str:
    return "".join(_statement(rng, depth) for _ in range(rng.randrange(1, 4)))


def _module(rng: random.Random, package: str) -> str:
    text = "from contextlib import suppress\nfrom typing import TYPE_CHECKING\n"
    if rng.random() < 0.3:
        listed = rng.sample(_NAMES, rng.randrange(1, len(_NAMES)))
        text += f"__all__ = {listed}\n"
    return (text + _block(rng, 0) + _block(rng, 0)).replace(_PACKAGE, package)


def generated_package(rng: random.Random, folder: str) -> Files:
    """A package of modules that import from one another, another language's
    files and notebooks beside some."""
    files: Files = {}
    for name in ("__init__", *_MODULES, *(f"sub/{name}" for name in ("__init__", "a"))):
        drawn = rng.random()
        if drawn < 0.9 or name.endswith("__init__"):
            files[f"{folder}/{name}.py"] = _module(rng, folder)
        if drawn > 0.8:
            files[f"{folder}/{name}.js"] = "export function run() {}\n"
        if drawn < 0.15:
            cells = _module(rng, folder), _module(rng, folder)
            files[f"{folder}/{name}.ipynb"] = notebook(*cells)
    if rng.random() < 0.2:
        files[f"{folder}/b/__init__.py"] = _module(rng, folder)
    return files


CORNERS: dict[str, Files] = {
    "a name re-exported twice": {
        "pkg/__init__.py": "from .api import run\n",
        "pkg/api.py": "from .deep.core import run\n",
        "pkg/deep/core.py": "def run(): pass\n",
        "app.py": "from pkg import run\n",
    },
    "a star import of a module that lists its names": {
        "pkg/__init__.py": "from .a import *\nfrom .b import *\n",
        "pkg/a.py": "def run(): pass\ndef _own(): pass\nclass Box: pass\n",
        "pkg/b.py": '__all__ = ["run", "gone"]\nfrom .c import run\ndef Box(): pass\n',
        "pkg/c.py": "def run(): pass\n",
    },
    "star imports in a circle": {
        "a.py": "from b import *\nfrom c import *\n",
        "b.py": "from a import *\nfrom c import *\n",
        "c.py": "from a import *\nfrom b import *\nfrom d import *\n",
        "d.py": "def run(): pass\nfrom a import *\n",
    },
    "a definition a later import takes the name from": {
        "a.py": "def run(): pass\nfrom b import *\n",
        "b.py": "def run(): pass\n",
        "c.py": "def run(): pass\nfrom b import Box as run\n",
        "d.py": "from b import *\ndef run(): pass\n",
        "e.py": "from a import run\nfrom c import run as Box\nfrom d import *\n",
    },
    "a name one way leaves unbound": {
        "a.py": "if flag:\n    from b import run\n",
        "b.py": "def run(): pass\ndef Box(): pass\n",
        "c.py": "try:\n    from b import run\nexcept ImportError:\n    from a import run\n",
        "d.py": "if flag:\n    from b import run\nelse:\n    from b import Box as run\n",
        "e.py": "from a import *\nfrom c import *\nfrom d import *\n",
    },
    "star imports on some of the ways only": {
        "a.py": "if flag:\n    from b import *\nelse:\n    from c import *\n",
        "b.py": "def run(): pass\ndef Box(): pass\n_own = 1\n",
        "c.py": "from b import run\ndef Box(): pass\ndef make(): pass\n",
        "d.py": "if flag:\n    from b import *\n",
        "e.py": "run = 1\nif flag:\n    from b import *\nelse:\n    del run\n",
        "f.py": "from a import *\nfrom d import *\nfrom e import *\n",
        "g.py": "if flag:\n    from d import *\nelse:\n    from gone import *\n",
        "h.py": "from g import *\nfrom a import Box, make, run\n",
        "i.py": "if flag:\n    from b import *\nelse:\n"
        "    from gone import *\n    from c import run\n",
        "j.py": "from i import run\nfrom i import Box as make\n",
    },
    "more ways than are told apart": {
        "a.py": "def run(): pass\n"
        + "".join(
            f"if flag{n}:\n    from m{n} import *\nelse:\n    from n{n} import *\n"
            for n in range(5)
        )
        + "def Box(): pass\n",
        "m1.py": "def run(): pass\ndef make(): pass\n",
        "b.py": "from a import *\nfrom a import make\n",
    },
    "an alias read past a star import": {
        "a.py": "from b import *\nmake = run\nBox = b.run\nrun = 1\n",
        "b.py": "def run(): pass\nb = 1\n",
        "c.py": "from a import *\nmade = make\nfrom b import *\nlast = made\n",
        "d.py": "import b\nfrom a import *\nmake = b.run\ndeep = b.run.attr\n",
        "e.py": "import b as lib\nfrom b import *\nmake = lib.run\nBox = lib.gone.run\n",
        "f.py": "from e import *\nfrom a import last as lib\nlast = lib.run\n",
    },
    "a name outside the project": {
        "a.py": "from os import *\nfrom os.path import join\nimport sys\n",
        "b.py": "from a import *\nfrom a import join as run, sys, getcwd\n",
    },
    "another language's files": {
        "util.py": "def run(): pass\n",
        "util.js": "export function run() {}\n",
        "only.js": "export function run() {}\n",
        "pkg/__init__.py": "from .only import run\nfrom . import util\n",
        "pkg/util.js": "export function run() {}\n",
        "pkg/only.go": "package pkg\n\nfunc run() {}\n",
        "app.py": "from util import *\nfrom only import *\nimport only\nimport pkg.util\n",
        "late.py": "from util import *\nmake = run\nfrom only import run\n",
        "Card.vue": "<script>export default {}</script>\n",
        "card.py": "import Card.vue\n",
        "tool": "#!/usr/bin/env python3\nfrom util import *\nfrom util import run\n",
    },
    "a package within the folder another language holds": {
        "pkg.js": "export function run() {}\n",
        "pkg/__init__/__init__.py": "def run(): pass\n",
        "pkg/__init__/a.py": "def run(): pass\n",
        "app.py": "import pkg\nfrom pkg import run\nfrom pkg.a import run as make\n",
    },
    "two star imports pointed at one module": {
        "util/__init__.py": "def run(): pass\n",
        "util.js": "export function run() {}\n",
        "util/__init__.js": "export function run() {}\n",
        "app.py": "from util import *\nrun = 1\nfrom util.__init__ import *\n",
    },
    "statements nested too deep": {
        "a.py": "from b import *\n"
        + "".join(f"{' ' * n}if x:\n" for n in range(99))
        + f"{' ' * 99}from c import run\n",
        "b.py": "def run(): pass\ndef Box(): pass\n",
        "c.py": "from a import run\n",
    },
    "a notebook among the modules": {
        "pkg/__init__.py": "from .plot import *\nfrom .core import run\n",
        "pkg/plot.ipynb": notebook(
            "%matplotlib inline\nfrom .core import *\nfrom pkg import core as c\n",
            "!pip install pkg\ndef Box(): pass\n",
        ),
        "pkg/core.py": "def run(): pass\ndef make(): pass\n",
        "pkg/core.js": "export function run() {}\n",
        "pkg/plot.py": "from .core import make\n",
        "only.ipynb": notebook("from pkg import run\ndef make(): pass\n"),
        "app.py": "from only import run, make\nfrom pkg.plot import Box, run\n",
    },
    "no import at all": {"a.py": "def run(): pass\n", "b.py": ""},
}


def indexed(repo: Path, state: Path, files: Files) -> GraphUpdater:
    for rel, text in files.items():
        path = repo / rel
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text)
    parsers, queries = load_parsers()
    updater = GraphUpdater(
        ingestor=_StatefulIngestor(),
        repo_path=repo,
        parsers=parsers,
        queries=queries,
        project_name=_PROJECT,
        skip_embeddings=True,
        state_dir=state,
        index_engine=index_engine.parse_index_engine(f"{PYTHON}=rust"),
    )
    updater.run(force=True)
    return updater


def _index(updater: GraphUpdater) -> PythonIndexParts:
    index = updater.python_engine_index
    assert index is not None
    return index


def imports_apart(updater: GraphUpdater) -> list[str]:
    """The modules whose imports the engine points elsewhere than stage 6, in
    their import map or in what their names hold."""
    imports = updater.factory.import_processor
    apart = []
    for file in _index(updater).files:
        module_qn = file.module_qn
        python = list(imports.import_mapping.get(module_qn, {}).items())
        if python != (engine := list(file.bindings.mapping.items())):
            apart.append(f"{module_qn}: python {python} engine {engine}")
        ran = imports.python_runtime_export_states.get(module_qn)
        if ran != file.runtime:
            apart.append(f"{module_qn}: python {ran} engine {file.runtime}")
    return apart


def names_asked(index: PythonIndexParts) -> list[str]:
    """Every name a module of the project imports, binds or defines, the
    generator's own in each, and what each import names."""
    asked: dict[str, None] = {}
    for file in index.files:
        bound = set(_NAMES) | {row.qualified_name for row in file.rows[1:]}
        for path in () if file.runtime is None else file.runtime.paths:
            bound |= path.keys()
            asked.update(
                (held, None) for held in path.values() if isinstance(held, str)
            )
        for key, target in file.bindings.mapping.items():
            bound.add(key)
            asked.update(((target, None), (f"{target}.run", None)))
        under = (
            f"{file.module_qn}.{name.lstrip(cs.GLOB_ALL)}" for name in sorted(bound)
        )
        asked.update((name, None) for name in under)
        asked.update((row.qualified_name, None) for row in file.rows)
    return [name for name in asked if name]


def leads_apart(updater: GraphUpdater, runtime: bool) -> tuple[list[str], int]:
    """Where the engine and Python follow a name to different ends, and how
    many names lead elsewhere than to themselves."""
    imports = updater.factory.import_processor
    rules: PythonStarRules = (
        imports.python_runtime_star_rules if runtime else imports.python_star_rules
    )
    index = _index(updater)
    names = names_asked(index)
    leads = index.linked.follow(names, runtime)
    python = [
        follow_reexports(name, imports.import_mapping, updater.function_registry, rules)
        for name in names
    ]
    apart = [
        f"{name}: python {python_lead} engine {lead}"
        for name, lead, python_lead in zip(names, leads, python, strict=True)
        if lead != python_lead
    ]
    return apart, sum(name != lead for name, lead in zip(names, leads, strict=True))


@pytest.fixture(autouse=True)
def _previewed(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(index_engine, "PREVIEW", frozenset({PYTHON}))


@pytest.fixture(scope="module")
def generated(tmp_path_factory: pytest.TempPathFactory) -> Iterator[GraphUpdater]:
    """Generated packages, each a folder of one repository: a run each would
    cost a run each."""
    rng = random.Random(_SEED)
    files: Files = {}
    for number in range(_GENERATED):
        files.update(generated_package(rng, f"p{number}"))
    root = tmp_path_factory.mktemp("python_reexports")
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(index_engine, "PREVIEW", frozenset({PYTHON}))
        yield indexed(root / "repo", root / "state", files)


@pytest.mark.parametrize("corner", CORNERS)
class TestOnCorners:
    def test_each_import_is_pointed_where_stage_6_points_it(
        self, corner: str, tmp_path: Path
    ) -> None:
        updater = indexed(tmp_path / "repo", tmp_path / "state", CORNERS[corner])

        assert not imports_apart(updater)

    @pytest.mark.parametrize("runtime", (False, True))
    def test_each_name_leads_where_python_follows_it(
        self, corner: str, runtime: bool, tmp_path: Path
    ) -> None:
        updater = indexed(tmp_path / "repo", tmp_path / "state", CORNERS[corner])

        assert not leads_apart(updater, runtime)[0]


class TestOnGeneratedPackages:
    def test_each_import_is_pointed_where_stage_6_points_it(
        self, generated: GraphUpdater
    ) -> None:
        assert not imports_apart(generated)

    @pytest.mark.parametrize("runtime", (False, True))
    def test_each_name_leads_where_python_follows_it(
        self, runtime: bool, generated: GraphUpdater
    ) -> None:
        apart, moved = leads_apart(generated, runtime)

        assert not apart, f"{len(apart)} differ\n" + "\n".join(apart[:20])
        assert moved > 1000
