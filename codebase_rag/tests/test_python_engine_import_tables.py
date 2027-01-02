"""What a Python module's imports bind on the Rust engine against Python's.

docs/reports/PHASE4_PYTHON.md, step 4a: from each import as it is written and
from where the project keeps its packages, the engine works out the module or
name it means, and keeps what the import processor keeps of the file: the
import map in its order, the names two imports bind apart, those bound under
an `if` or a `try`, the order the names were bound last, why an import does not
run with its module, and the IMPORTS edges with their sites
(`python_engine.python_read`). These tests run the import processor over the
same files and hold the two equal: on the corners of each rule, on generated
projects, and on every source the tests write that imports something.
"""

from __future__ import annotations

import random
from collections.abc import Mapping
from pathlib import Path
from unittest.mock import MagicMock

import pytest

from codebase_rag import constants as cs
from codebase_rag import python_engine
from codebase_rag.parser_loader import load_parsers
from codebase_rag.parsers.import_processor import ImportProcessor
from codebase_rag.tests.python_engine_corpus import (
    generated_import_sources,
    generated_project,
    python_project,
    written_import_snippets,
)
from codebase_rag.types_defs import PythonClaim, PythonImportEdge, PythonImportTables
from codebase_rag.utils.source_encoding import grammar_bytes

PYTHON = cs.SupportedLanguage.PYTHON
_PROJECT = "demo"
_SEED = 3629
_PROJECTS = 400
_GENERATED = 1_500
_SHOWN = 5


def _repo(root: Path, files: Mapping[str, str]) -> Path:
    for path, text in files.items():
        target = root / path
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(text, encoding="utf-8")
    return root


def _module_qn(path: str) -> str:
    stem = path.rpartition(".")[0]
    parts = stem.split("/")
    if parts[-1] == cs.PY_PACKAGE_INIT:
        parts.pop()
    return ".".join([_PROJECT, *parts])


def _claims(repo: Path) -> list[PythonClaim]:
    found = sorted(
        path for path in repo.rglob("*.py*") if path.suffix in cs.PY_EXTENSIONS
    )
    paths = (path.relative_to(repo).as_posix() for path in found)
    return [PythonClaim(path, _module_qn(path)) for path in paths]


def _pythons(repo: Path, claims: list[PythonClaim]) -> list[PythonImportTables]:
    """What the import processor keeps of each file, read after its parse: a
    later file may have the same module name. Its tables replace the earlier
    file's but for the conditional names, which the two share."""
    parsers, queries = load_parsers()
    processor = ImportProcessor(
        repo_path=repo, project_name=_PROJECT, ingestor=MagicMock()
    )
    found: list[PythonImportTables] = []
    for path, module_qn in claims:
        file = repo / path
        source = grammar_bytes(file.read_bytes(), PYTHON, file)
        root = parsers[PYTHON].parse(source).root_node
        queued = len(processor.deferred_import_edges)
        processor.conditional_imports.pop(module_qn, None)
        processor.parse_imports(root, module_qn, PYTHON, queries)
        tables = processor.python_module_tables(module_qn, frozenset())
        found.append(
            PythonImportTables(
                mapping=dict(processor.import_mapping[module_qn]),
                binding_order=processor.python_binding_order.get(module_qn),
                sites={
                    name: dict(site)
                    for name, site in processor._import_sites.get(module_qn, {}).items()
                },
                rebinds={name: set(to) for name, to in tables.rebinds.items()},
                conditional=set(tables.conditional),
                edges=[
                    PythonImportEdge(edge.full_name, dict(edge.site or {}))
                    for edge in processor.deferred_import_edges[queued:]
                ],
            )
        )
    return found


def _engines(repo: Path, claims: list[PythonClaim]) -> list[PythonImportTables | None]:
    project = python_project(repo, _PROJECT)
    read = python_engine.python_read(repo, claims, project)
    return [None if file is None else file.bindings for file in read]


def _in_order(tables: PythonImportTables | None) -> list[str]:
    return [] if tables is None else [*tables.mapping]


def _differences(repo: Path) -> list[str]:
    claims = _claims(repo)
    apart: list[str] = []
    for claim, engine, python in zip(
        claims, _engines(repo, claims), _pythons(repo, claims), strict=True
    ):
        # Two dicts are equal in whatever order, which decides here which of
        # two star imports a name comes from.
        if engine != python or _in_order(engine) != _in_order(python):
            source = (repo / claim.path).read_text(encoding="utf-8")
            apart.append(f"{claim.path}\n{source}\nengine {engine}\npython {python}")
    return apart


def _assert_same(repo: Path) -> None:
    apart = _differences(repo)
    assert not apart, f"{len(apart)} differ\n" + "\n\n".join(apart[:_SHOWN])


def _targets(repo: Path, path: str) -> dict[str, str]:
    (found,) = _engines(repo, [PythonClaim(path, _module_qn(path))])
    assert found is not None
    return found.mapping


# What a file of a project writes, and what the names it binds mean.
RESOLVED: dict[str, tuple[dict[str, str], str, dict[str, str]]] = {
    "a folder or a file of the root is the project's": (
        {"acme/work.py": "", "top.py": "", "stub.pyi": ""},
        "import acme.work, top, stub, os.path\n",
        {"acme": "demo.acme", "top": "demo.top", "stub": "demo.stub", "os": "os"},
    ),
    "an alias binds the module itself": (
        {"acme/work.py": ""},
        "import acme.work as w\nfrom acme.work import run as r\n",
        {"w": "demo.acme.work", "r": "demo.acme.work.run"},
    ),
    "a source root answers for its packages": (
        {"libs/a/src/acme/__init__.py": "", "src/lone.py": "", "src/ns/inner.py": ""},
        "import acme.gone\nfrom lone import x\nimport ns.inner as i\n",
        {
            "acme": "demo.libs.a.src.acme",
            "x": "demo.src.lone.x",
            "i": "demo.src.ns.inner",
        },
    ),
    "of two source roots the one that holds the module answers": (
        {
            "libs/a/src/acme/__init__.py": "",
            "libs/b/src/acme/__init__.py": "",
            "libs/b/src/acme/work.py": "",
        },
        "import acme.work as w\nimport acme.none as n\n",
        {"w": "demo.libs.b.src.acme.work", "n": "acme.none"},
    ),
    "a manifest moves a package": (
        {
            "pyproject.toml": '[tool.setuptools.package-dir]\n"acme.w" = "lib/w"\n',
            "lib/w/__init__.py": "",
            "lib/w/button.py": "",
        },
        "import acme.w.button as b\nimport acme.other as o\n",
        {"b": "demo.lib.w.button", "o": "acme.other"},
    ),
    "the project's name is the package of that name": (
        {"demo/__init__.py": "", "demo/core.py": ""},
        "import demo.core as c\nfrom demo import core\n",
        {"c": "demo.demo.core", "core": "demo.demo.core"},
    ),
    "a source root may hold the project's own package": (
        {"python/demo/__init__.py": "", "python/demo/core.py": "", "tools.py": ""},
        "import demo.core as c\nimport demo.tools as t\n",
        {"c": "demo.python.demo.core", "t": "demo.tools"},
    ),
    "a repository that is a package imports under its name alone": (
        {"__init__.py": "", "core.py": ""},
        "import demo.core as c\nimport core\n",
        {"c": "demo.core", "core": "core"},
    ),
}


@pytest.mark.parametrize("rule", RESOLVED)
def test_an_import_means_what_python_takes_it_for(rule: str, tmp_path: Path) -> None:
    files, source, expected = RESOLVED[rule]
    repo = _repo(tmp_path / "repo", {**files, "main.py": source})

    _assert_same(repo)
    assert _targets(repo, "main.py") == expected


@pytest.mark.parametrize(
    ("path", "source", "expected"),
    [
        ("pkg/sub/mod.py", "from . import x", "demo.pkg.sub.x"),
        ("pkg/sub/mod.py", "from ..a.b import x", "demo.pkg.a.b.x"),
        ("pkg/sub/mod.py", "from .... import x", "demo.x"),
        ("pkg/sub/mod.py", "from ...... import x", "demo.x"),
        ("pkg/sub/__init__.py", "from . import x", "demo.pkg.sub.x"),
        ("pkg/sub/__init__.py", "from .. import x", "demo.pkg.x"),
        ("pkg/sub/__init__.pyi", "from .a import x", "demo.pkg.sub.a.x"),
        ("mod.py", "from . import x", "demo.x"),
    ],
)
def test_dots_climb_from_the_folder_of_the_file(
    path: str, source: str, expected: str, tmp_path: Path
) -> None:
    repo = _repo(tmp_path / "repo", {path: f"{source}\n"})

    _assert_same(repo)
    assert _targets(repo, path) == {"x": expected}


_FLAG = "from typing import TYPE_CHECKING\n"
# What the processor keeps besides the map itself, one source for each rule.
KEPT = (
    "try:\n    import tomllib\nexcept ImportError:\n    import tomli as tomllib\n",
    "if x:\n    from a import f\nelse:\n    from b import f\nfrom c import f\n",
    "from a import *\nfrom b import *\nfrom a import *\n",
    "from a import x\nfrom b import *\nfrom c import x\n",
    "import a.b, a.c\nimport a.d as a\n",
    "from a import x as y, z as y\n",
    # An import that does not run with the module takes a name of one that
    # does: the same target, another name of the same module, another module.
    "from a import x\ndef f():\n    from a import x\n",
    "from a import x\ndef f():\n    from a import y as x\n",
    "from a import x\ndef f():\n    from b import x\n",
    "import a.b\ndef f():\n    import a.c\n",
    "import a.b\ndef f():\n    import a\n",
    "import a\ndef f():\n    from a import b as a\n",
    f"{_FLAG}import a.b\nif TYPE_CHECKING:\n    import a.b\n",
    f"{_FLAG}if TYPE_CHECKING:\n    from a import x\nfrom a import x\n",
    "def f():\n    import a.b, a.c\n    from d import *\n",
)


@pytest.mark.parametrize("source", KEPT)
def test_what_a_file_rebinds_is_kept_as_python_keeps_it(
    source: str, tmp_path: Path
) -> None:
    _assert_same(_repo(tmp_path / "repo", {"main.py": source, "a/b.py": ""}))


def test_an_import_time_import_keeps_an_edge_of_its_own(tmp_path: Path) -> None:
    source = "from a import x\ndef f():\n    from a import x\n"
    repo = _repo(tmp_path / "repo", {"main.py": source})

    (found,) = _engines(repo, _claims(repo))

    assert found is not None
    assert found.import_scopes == {"x": cs.ImportScope.FUNCTION}
    scopes = [(name, site.get(cs.KEY_IMPORT_SCOPE)) for name, site in found.edges]
    assert scopes == [("a.x", cs.ImportScope.FUNCTION), ("a.x", None)]


def test_generated_projects_resolve_as_python_resolves_them(tmp_path: Path) -> None:
    rng = random.Random(_SEED)
    apart: list[str] = []
    for number in range(_PROJECTS):
        repo = _repo(tmp_path / f"r{number}", generated_project(rng))
        apart.extend(_differences(repo))

    assert not apart, f"{len(apart)} differ\n" + "\n\n".join(apart[:_SHOWN])


def test_every_written_and_generated_source_binds_as_python_binds_it(
    tmp_path: Path,
) -> None:
    rng = random.Random(_SEED)
    sources = [*written_import_snippets(), *generated_import_sources(rng, _GENERATED)]
    encodable = (text for text in sources if text.isascii() or "\ud800" > max(text))
    files = {f"p{n % 7}/m{n}.py": text for n, text in enumerate(encodable)}

    _assert_same(_repo(tmp_path / "repo", files))
