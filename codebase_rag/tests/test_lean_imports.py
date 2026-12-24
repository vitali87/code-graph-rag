"""Lean 4 imports, inheritance and instances in the graph (issue #3838).

`import A.B.C` names the file `A/B/C.lean` under a source root: the
repository, a directory with a lakefile, or wherever the importing file's own
path starts the same way. `extends` is inheritance, and an `instance` of a
project class for a project type is that type implementing the class. A base
or a class is found by Lean's rule: the namespaces open where it is written,
innermost first, then what `open` brought in.
"""

from __future__ import annotations

from pathlib import Path
from unittest.mock import MagicMock

import pytest

from codebase_rag import constants as cs
from codebase_rag.tests.conftest import (
    get_node_names,
    get_nodes,
    get_relationships,
    run_updater,
)
from codebase_rag.types_defs import NodeType

SKIP = "lean"
PROJECT = "lean_imports"


@pytest.fixture
def project(temp_repo: Path) -> Path:
    root = temp_repo / PROJECT
    root.mkdir()
    return root


def _write(root: Path, files: dict[str, str]) -> None:
    for relative, source in files.items():
        path = root / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(source, encoding="utf-8")


def _index(root: Path, mock_ingestor: MagicMock, files: dict[str, str]) -> None:
    _write(root, files)
    run_updater(root, mock_ingestor, skip_if_missing=SKIP)


def _edges(mock_ingestor: MagicMock, rel_type: str) -> list[tuple[str, str, str]]:
    return [
        (call.args[0][2], str(call.args[2][0]), call.args[2][2])
        for call in get_relationships(mock_ingestor, rel_type)
    ]


def _imports(mock_ingestor: MagicMock) -> set[tuple[str, str, str]]:
    return set(_edges(mock_ingestor, cs.RelationshipType.IMPORTS))


def _qn(*parts: str) -> str:
    return ".".join((PROJECT, *parts))


class TestImports:
    def test_internal_external_and_module_import_forms(
        self, project: Path, mock_ingestor: MagicMock
    ) -> None:
        _index(
            project,
            mock_ingestor,
            {
                "Main.lean": (
                    "module\n\n"
                    "public import Lib.A\n"
                    "meta import Lib.B\n"
                    "import Mathlib.Data.Nat.Basic\n"
                    "open Lib\n\n"
                    "def a := 1\n"
                ),
                "Lib/A.lean": "def a := 1\n",
                "Lib/B.lean": "def b := 1\n",
            },
        )
        assert _imports(mock_ingestor) == {
            (_qn("Main"), "Module", _qn("Lib", "A")),
            (_qn("Main"), "Module", _qn("Lib", "B")),
            (_qn("Main"), "ExternalModule", "Mathlib.Data.Nat.Basic"),
        }
        assert get_node_names(mock_ingestor, cs.NodeLabel.EXTERNAL_MODULE) == {
            "Mathlib.Data.Nat.Basic"
        }

    def test_lakefile_package_and_src_dir_resolution(
        self, project: Path, mock_ingestor: MagicMock
    ) -> None:
        _index(
            project,
            mock_ingestor,
            {
                "core/lakefile.toml": 'name = "core"\nsrcDir = "src"\n',
                "core/src/Core/Types.lean": "def t := 1\n",
                "app/lakefile.toml": 'name = "app"\n',
                "app/App/Main.lean": "import Core.Types\n\ndef main := t\n",
            },
        )
        assert _imports(mock_ingestor) == {
            (_qn("app", "App", "Main"), "Module", _qn("core", "src", "Core", "Types"))
        }


class TestInheritance:
    def _inherits(self, mock_ingestor: MagicMock) -> list[tuple[str, str, str]]:
        return _edges(mock_ingestor, cs.RelationshipType.INHERITS)

    def test_extends_is_inheritance_with_base_order(
        self, project: Path, mock_ingestor: MagicMock
    ) -> None:
        _index(
            project,
            mock_ingestor,
            {
                "Alg.lean": (
                    "class Mul' (α : Type) where\n  mul : α → α → α\n"
                    "class One' (α : Type) where\n  one : α\n"
                    "class Monoid' (α : Type) extends Mul' α, One' α where\n"
                    "  assoc : True\n"
                    "class Group' (α : Type) extends ExternalMonoid α where\n"
                    "  inv : α → α\n"
                )
            },
        )
        edges = get_relationships(mock_ingestor, cs.RelationshipType.INHERITS)
        monoid_bases = sorted(
            (
                (call.args[3] if len(call.args) > 3 else call.kwargs["properties"])[
                    "base_index"
                ],
                call.args[2][2],
            )
            for call in edges
            if call.args[0][2] == _qn("Alg", "Monoid'")
        )
        assert monoid_bases == [(0, _qn("Alg", "Mul'")), (1, _qn("Alg", "One'"))]
        assert (_qn("Alg", "Group'"), "ExternalModule", "ExternalMonoid") in (
            self._inherits(mock_ingestor)
        )

    def test_cross_file_and_open_base_resolution(
        self, project: Path, mock_ingestor: MagicMock
    ) -> None:
        _index(
            project,
            mock_ingestor,
            {
                "Geo/Point.lean": (
                    "namespace Geo\nstructure Point where\n  x : Nat\nend Geo\n"
                ),
                "Solid.lean": (
                    "import Geo.Point\nopen Geo\n\n"
                    "structure Point3 extends Point where\n  z : Nat\n"
                ),
            },
        )
        assert self._inherits(mock_ingestor) == [
            (_qn("Solid", "Point3"), "Class", _qn("Geo", "Point", "Geo", "Point"))
        ]

    def test_a_visible_base_wins_over_an_unimported_one_nearer_in_scope(
        self, project: Path, mock_ingestor: MagicMock
    ) -> None:
        _index(
            project,
            mock_ingestor,
            {
                "Parent.lean": "structure Parent where\n  x : Nat\n",
                "Unused.lean": "namespace N\nstructure Parent where\n  y : Nat\nend N\n",
                "Child.lean": (
                    "import Parent\n\nnamespace N\n"
                    "structure Child extends Parent where\n  z : Nat\nend N\n"
                ),
            },
        )
        inherits = self._inherits(mock_ingestor)
        assert (
            _qn("Child", "N", "Child"),
            "Class",
            _qn("Parent", "Parent"),
        ) in inherits
        assert not [
            edge for edge in inherits if edge[2] == _qn("Unused", "N", "Parent")
        ]


class TestInstances:
    def _implements(self, mock_ingestor: MagicMock) -> set[tuple[str, str, str]]:
        return set(_edges(mock_ingestor, cs.RelationshipType.IMPLEMENTS))

    def test_an_instance_is_its_type_implementing_the_class(
        self, project: Path, mock_ingestor: MagicMock
    ) -> None:
        _index(
            project,
            mock_ingestor,
            {
                "Geo.lean": (
                    "namespace Geo\n"
                    "class Area (α : Type) where\n  area : α → Nat\n"
                    "structure Square where\n  side : Nat\n"
                    "inductive Shape where\n  | dot\n"
                    "structure Box (α : Type) where\n  inner : α\n"
                    "instance : Area Square where\n  area s := s.side * s.side\n"
                    "instance shapeArea : Area Shape := ⟨fun _ => 0⟩\n"
                    "instance [Area α] : Area (Box α) where\n  area b := 0\n"
                    "end Geo\n"
                )
            },
        )
        assert self._implements(mock_ingestor) == {
            (_qn("Geo", "Geo", "Square"), "Interface", _qn("Geo", "Geo", "Area")),
            (_qn("Geo", "Geo", "Shape"), "Interface", _qn("Geo", "Geo", "Area")),
            (_qn("Geo", "Geo", "Box"), "Interface", _qn("Geo", "Geo", "Area")),
        }
        for label in (NodeType.CLASS, NodeType.INTERFACE, NodeType.FUNCTION):
            names = [
                call[0][1]["qualified_name"] for call in get_nodes(mock_ingestor, label)
            ]
            assert len(names) == len(set(names)), names

    def test_cross_file_and_orphan_instances(
        self, project: Path, mock_ingestor: MagicMock
    ) -> None:
        _index(
            project,
            mock_ingestor,
            {
                "Geo/Types.lean": "structure Square where\n  side : Nat\n",
                "Geo/Area.lean": (
                    "import Geo.Types\n\n"
                    "class Area (α : Type) where\n  area : α → Nat\n"
                    "instance : Area Square where\n  area s := s.side\n"
                    "instance : Area Nat where\n  area n := n\n"
                ),
            },
        )
        assert self._implements(mock_ingestor) == {
            (_qn("Geo", "Types", "Square"), "Interface", _qn("Geo", "Area", "Area"))
        }
