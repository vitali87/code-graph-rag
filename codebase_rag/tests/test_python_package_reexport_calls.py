from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import pytest

from codebase_rag import constants as cs
from codebase_rag.graph_updater import GraphUpdater
from codebase_rag.parser_loader import load_parsers
from codebase_rag.types_defs import PropertyDict, PropertyValue, ResultRow

PROJECT = "proj"

FILES = {
    "net/__init__.py": (
        "from ._click.utils import Style, style\n"
        "from ._click.utils import style as format_text\n"
        "from ._util import echo\n"
        "from .tools import paint\n"
    ),
    "net/_util.py": "def echo(message):\n    return message\n",
    "net/_click/__init__.py": "",
    "net/_click/utils.py": (
        "def style(text):\n"
        "    return text\n\n\n"
        "def _hidden(text):\n"
        "    return text\n\n\n"
        "class Style:\n"
        "    pass\n"
    ),
    "net/tools/__init__.py": "from .colors import paint\n",
    "net/tools/colors.py": "def paint(text):\n    return text\n",
    "use.py": (
        "import net\n\n\n"
        "def one_module_down():\n"
        "    net.echo('x')\n\n\n"
        "def two_modules_down():\n"
        "    net.style('x')\n\n\n"
        "def aliased_two_modules_down():\n"
        "    net.format_text('x')\n\n\n"
        "def class_two_modules_down():\n"
        "    net.Style()\n\n\n"
        "def through_a_subpackage():\n"
        "    net.paint('x')\n\n\n"
        "def unexported_nested():\n"
        "    net._hidden('x')\n"
    ),
}


class _Capture:
    def __init__(self) -> None:
        self.rels: list[tuple[PropertyValue, str, PropertyValue, PropertyDict]] = []

    def ensure_node_batch(self, label: str, properties: PropertyDict) -> None:
        return None

    def ensure_relationship_batch(
        self,
        from_spec: tuple[str, str, PropertyValue],
        rel_type: str,
        to_spec: tuple[str, str, PropertyValue],
        properties: PropertyDict | None = None,
    ) -> None:
        self.rels.append(
            (from_spec[2], str(rel_type), to_spec[2], dict(properties or {}))
        )

    def flush_all(self) -> None:
        return None

    def fetch_all(
        self, query: str, params: PropertyDict | None = None
    ) -> list[ResultRow]:
        return []

    def execute_write(self, query: str, params: PropertyDict | None = None) -> None:
        return None


def _index_edges(
    tmp_path: Path, files: dict[str, str] = FILES
) -> list[tuple[str, str, str, object]]:
    for rel, content in files.items():
        path = tmp_path / rel
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(content, encoding="utf-8")
    parsers, queries = load_parsers()
    cap = _Capture()
    GraphUpdater(
        ingestor=cap,
        repo_path=tmp_path,
        parsers=parsers,
        queries=queries,
        project_name=PROJECT,
    ).run(force=True)
    return sorted(
        (str(frm), rel, str(to), props.get("resolution"))
        for (frm, rel, to, props) in cap.rels
        if str(frm).startswith(f"{PROJECT}.use.")
        and rel in (cs.RelationshipType.CALLS, cs.RelationshipType.INSTANTIATES)
    )


class TestPythonPackageReexportCalls:
    def test_nested_and_chained_package_reexports_resolve_exact(
        self, tmp_path: Path
    ) -> None:
        edges = _index_edges(tmp_path)
        by_caller = {caller: (rel, target, res) for caller, rel, target, res in edges}

        assert by_caller["proj.use.one_module_down"] == (
            cs.RelationshipType.CALLS,
            "proj.net._util.echo",
            cs.EdgeResolution.EXACT,
        )
        assert by_caller["proj.use.two_modules_down"] == (
            cs.RelationshipType.CALLS,
            "proj.net._click.utils.style",
            cs.EdgeResolution.EXACT,
        )
        assert by_caller["proj.use.aliased_two_modules_down"] == (
            cs.RelationshipType.CALLS,
            "proj.net._click.utils.style",
            cs.EdgeResolution.EXACT,
        )
        assert by_caller["proj.use.class_two_modules_down"] == (
            cs.RelationshipType.INSTANTIATES,
            "proj.net._click.utils.Style",
            cs.EdgeResolution.EXACT,
        )
        assert by_caller["proj.use.through_a_subpackage"] == (
            cs.RelationshipType.CALLS,
            "proj.net.tools.colors.paint",
            cs.EdgeResolution.EXACT,
        )

    def test_unexported_nested_member_does_not_resolve_exact(
        self, tmp_path: Path
    ) -> None:
        edges = _index_edges(tmp_path)
        unexported = [
            (rel, target, res)
            for caller, rel, target, res in edges
            if caller == "proj.use.unexported_nested"
        ]
        assert all(res != cs.EdgeResolution.EXACT for _, _, res in unexported)

    def test_later_star_reexport_replaces_only_names_it_exports(
        self, tmp_path: Path
    ) -> None:
        edges = _index_edges(
            tmp_path,
            {
                "net/__init__.py": (
                    "from .deep.a import f as run\n"
                    "from .deep.a import f as retained\n"
                    "from .deep.b import *\n"
                ),
                "net/deep/__init__.py": "",
                "net/deep/a.py": "def f():\n    return 'a'\n",
                "net/deep/b.py": (
                    "__all__ = ['run']\n\n"
                    "def run():\n    return 'b'\n\n"
                    "def retained():\n    return 'b'\n"
                ),
                "use.py": (
                    "import net\n\n"
                    "def use_retained():\n    net.retained()\n\n"
                    "def use_run():\n    net.run()\n"
                ),
            },
        )

        assert edges == [
            (
                "proj.use.use_retained",
                cs.RelationshipType.CALLS,
                "proj.net.deep.a.f",
                cs.EdgeResolution.EXACT,
            ),
            (
                "proj.use.use_run",
                cs.RelationshipType.CALLS,
                "proj.net.deep.b.run",
                cs.EdgeResolution.EXACT,
            ),
        ]


@pytest.mark.parametrize("frontend", tuple(cs.PythonFrontend))
@pytest.mark.parametrize("import_last", (True, False))
@pytest.mark.parametrize("via_package", (True, False))
def test_package_member_obeys_python_definition_and_import_order(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    frontend: cs.PythonFrontend,
    import_last: bool,
    via_package: bool,
) -> None:
    from codebase_rag import graph_updater

    monkeypatch.setattr(graph_updater.settings, "PYTHON_FRONTEND", frontend)
    definition = "def helper(value):\n    return value\n"
    rebound = "from .elsewhere import helper\n"
    files = {
        "net/__init__.py": "from .inner import helper\n",
        "net/inner.py": (definition + rebound if import_last else rebound + definition),
        "net/elsewhere.py": definition,
        "use.py": (
            (
                "import net as subject\n"
                if via_package
                else "import net.inner as subject\n"
            )
            + "\ndef run():\n    return subject.helper(2)\n"
        ),
    }
    edges = _index_edges(tmp_path, files)
    runtime_module = subprocess.check_output(
        [
            sys.executable,
            "-B",
            "-c",
            "from use import subject; print(subject.helper.__module__)",
        ],
        cwd=tmp_path,
        text=True,
    ).strip()
    assert runtime_module == ("net.elsewhere" if import_last else "net.inner")
    assert edges == [
        (
            "proj.use.run",
            cs.RelationshipType.CALLS,
            f"proj.{runtime_module}.helper",
            cs.EdgeResolution.EXACT,
        )
    ]
