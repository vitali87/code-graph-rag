from __future__ import annotations

from pathlib import Path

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


def _index_edges(tmp_path: Path) -> list[tuple[str, str, str, object]]:
    for rel, content in FILES.items():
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
