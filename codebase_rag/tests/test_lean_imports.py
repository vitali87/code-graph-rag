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
    def test_an_import_names_the_file_under_the_repository(
        self, project: Path, mock_ingestor: MagicMock
    ) -> None:
        _index(
            project,
            mock_ingestor,
            {
                "Geometry/Basic.lean": "import Geometry.Util\n\ndef a := 1\n",
                "Geometry/Util.lean": "def b := 2\n",
            },
        )
        assert _imports(mock_ingestor) == {
            (_qn("Geometry", "Basic"), "Module", _qn("Geometry", "Util"))
        }

    def test_an_import_of_a_file_the_project_lacks_is_external(
        self, project: Path, mock_ingestor: MagicMock
    ) -> None:
        _index(
            project,
            mock_ingestor,
            {"Main.lean": "import Mathlib.Data.Nat.Basic\nimport Std\n\ndef a := 1\n"},
        )
        assert _imports(mock_ingestor) == {
            (_qn("Main"), "ExternalModule", "Mathlib.Data.Nat.Basic"),
            (_qn("Main"), "ExternalModule", "Std"),
        }
        assert get_node_names(mock_ingestor, cs.NodeLabel.EXTERNAL_MODULE) == {
            "Mathlib.Data.Nat.Basic",
            "Std",
        }

    def test_every_import_form_names_its_module(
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
                    "public meta import Lib.C\n"
                    "import all Lib.D\n\n"
                    "def a := 1\n"
                ),
                "Lib/A.lean": "def a := 1\n",
                "Lib/B.lean": "def b := 1\n",
                "Lib/C.lean": "def c := 1\n",
                "Lib/D.lean": "def d := 1\n",
            },
        )
        assert _imports(mock_ingestor) == {
            (_qn("Main"), "Module", _qn("Lib", name)) for name in "ABCD"
        }

    def test_an_import_edge_says_where_it_was_written(
        self, project: Path, mock_ingestor: MagicMock
    ) -> None:
        _index(
            project,
            mock_ingestor,
            {
                "Main.lean": "/- header -/\nimport Lib.A\n\ndef a := 1\n",
                "Lib/A.lean": "def a := 1\n",
            },
        )
        (edge,) = get_relationships(mock_ingestor, cs.RelationshipType.IMPORTS)
        properties = edge.args[3] if len(edge.args) > 3 else edge.kwargs["properties"]
        assert properties["line"] == 2

    def test_an_import_resolves_under_a_package_in_a_subdirectory(
        self, project: Path, mock_ingestor: MagicMock
    ) -> None:
        _index(
            project,
            mock_ingestor,
            {
                "sub/lakefile.toml": 'name = "sub"\n',
                "sub/Foo/Bar.lean": "def bar := 1\n",
                "sub/Foo/Baz.lean": "import Foo.Bar\n\ndef baz := bar\n",
            },
        )
        assert _imports(mock_ingestor) == {
            (_qn("sub", "Foo", "Baz"), "Module", _qn("sub", "Foo", "Bar"))
        }

    def test_an_import_finds_another_package_by_its_lakefile(
        self, project: Path, mock_ingestor: MagicMock
    ) -> None:
        _index(
            project,
            mock_ingestor,
            {
                "core/lakefile.lean": "",
                "core/Core/Types.lean": "def t := 1\n",
                "app/lakefile.toml": 'name = "app"\n',
                "app/App/Main.lean": "import Core.Types\n\ndef main := t\n",
            },
        )
        assert _imports(mock_ingestor) == {
            (_qn("app", "App", "Main"), "Module", _qn("core", "Core", "Types"))
        }

    def test_the_importers_own_package_wins_over_another_with_the_same_path(
        self, project: Path, mock_ingestor: MagicMock
    ) -> None:
        _index(
            project,
            mock_ingestor,
            {
                "one/lakefile.toml": 'name = "one"\n',
                "one/Foo/Bar.lean": "def bar := 1\n",
                "one/Foo/Use.lean": "import Foo.Bar\n",
                "two/lakefile.toml": 'name = "two"\n',
                "two/Foo/Bar.lean": "def bar := 2\n",
                "two/Foo/Use.lean": "import Foo.Bar\n",
            },
        )
        assert _imports(mock_ingestor) == {
            (_qn("one", "Foo", "Use"), "Module", _qn("one", "Foo", "Bar")),
            (_qn("two", "Foo", "Use"), "Module", _qn("two", "Foo", "Bar")),
        }

    def test_a_directory_that_is_no_source_root_does_not_win_over_one(
        self, project: Path, mock_ingestor: MagicMock
    ) -> None:
        # `Lib/` has no lakefile: `import Util` from `Lib/User.lean` is the
        # repository's `Util.lean`; `Lib/Util.lean` is `import Lib.Util`.
        _index(
            project,
            mock_ingestor,
            {
                "Util.lean": "def util := 1\n",
                "Lib/Util.lean": "def libUtil := 1\n",
                "Lib/User.lean": "import Util\n",
            },
        )
        assert (_qn("Lib", "User"), "Module", _qn("Util")) in _imports(mock_ingestor)

    def test_a_directory_beside_the_lakefile_is_no_source_root(
        self, project: Path, mock_ingestor: MagicMock
    ) -> None:
        # Lake's default source directory is the package's own: with no
        # `srcDir`, `Lib/` beside the lakefile is not a root of its own.
        _index(
            project,
            mock_ingestor,
            {
                "lakefile.toml": 'name = "proj"\n',
                "Util.lean": "def util := 1\n",
                "Lib/Util.lean": "def libUtil := 1\n",
                "Lib/User.lean": "import Util\n",
            },
        )
        assert (_qn("Lib", "User"), "Module", _qn("Util")) in _imports(mock_ingestor)

    @pytest.mark.parametrize(
        ("lakefile", "text"),
        [
            ("lakefile.toml", 'name = "proj"\nsrcDir = "src"\n'),
            ("lakefile.toml", '[[lean_lib]]\nname = "Foo"\nsrcDir = "./src"\n'),
            ("lakefile.lean", 'package proj where\n  srcDir := "src"\n'),
        ],
    )
    def test_the_lakefiles_src_dir_is_a_source_root(
        self, project: Path, mock_ingestor: MagicMock, lakefile: str, text: str
    ) -> None:
        _index(
            project,
            mock_ingestor,
            {
                lakefile: text,
                "src/Foo/Bar.lean": "def bar := 1\n",
                "src/Foo/Bar/Bar.lean": "def inner := 1\n",
                "Main.lean": "import Foo.Bar\n",
            },
        )
        assert (_qn("Main"), "Module", _qn("src", "Foo", "Bar")) in _imports(
            mock_ingestor
        )

    @pytest.mark.parametrize(
        ("lakefile", "text"),
        [
            ("lakefile.toml", 'name = "proj"\n# srcDir = "archive/old"\n'),
            (
                "lakefile.toml",
                'name = "proj"\ndescription = "srcDir = \\"archive/old\\""\n',
            ),
            ("lakefile.lean", 'package proj where\n  -- srcDir := "archive/old"\n'),
            ("lakefile.lean", 'package proj where\n  /- srcDir := "archive/old" -/\n'),
        ],
    )
    def test_a_src_dir_in_a_comment_or_a_string_is_no_source_root(
        self, project: Path, mock_ingestor: MagicMock, lakefile: str, text: str
    ) -> None:
        # Negative.
        _index(
            project,
            mock_ingestor,
            {
                lakefile: text,
                "Util.lean": "def util := 1\n",
                "archive/old/Util.lean": "def oldUtil := 1\n",
                "archive/old/User.lean": "import Util\n",
            },
        )
        assert (_qn("archive", "old", "User"), "Module", _qn("Util")) in _imports(
            mock_ingestor
        )

    def test_a_tree_without_a_lakefile_still_imports_from_its_own_directory(
        self, project: Path, mock_ingestor: MagicMock
    ) -> None:
        # Negative: with no source root holding the file, the nearest
        # directory the importer is under is the best there is.
        _index(
            project,
            mock_ingestor,
            {
                "src/Foo/Bar.lean": "def bar := 1\n",
                "src/Foo/Use.lean": "import Foo.Bar\n",
            },
        )
        assert (_qn("src", "Foo", "Use"), "Module", _qn("src", "Foo", "Bar")) in (
            _imports(mock_ingestor)
        )

    def test_a_file_that_only_ends_like_the_import_is_not_its_target(
        self, project: Path, mock_ingestor: MagicMock
    ) -> None:
        # `notes/drafts` is no source root: nothing marks it as a package and
        # the importer is not under it, so `import Init` is Lean's own Init.
        _index(
            project,
            mock_ingestor,
            {
                "notes/drafts/Init.lean": "def scratch := 1\n",
                "Main.lean": "import Init\n\ndef a := 1\n",
            },
        )
        assert _imports(mock_ingestor) == {(_qn("Main"), "ExternalModule", "Init")}

    def test_two_unrelated_packages_holding_the_path_give_no_edge(
        self, project: Path, mock_ingestor: MagicMock
    ) -> None:
        # Which of the two Lake would pick is not in the source; neither is
        # guessed.
        _index(
            project,
            mock_ingestor,
            {
                "one/lakefile.toml": 'name = "one"\n',
                "one/Foo/Bar.lean": "def bar := 1\n",
                "two/lakefile.toml": 'name = "two"\n',
                "two/Foo/Bar.lean": "def bar := 2\n",
                "three/lakefile.toml": 'name = "three"\n',
                "three/Use.lean": "import Foo.Bar\n",
            },
        )
        assert _imports(mock_ingestor) == set()

    def test_a_directory_is_not_a_module(
        self, project: Path, mock_ingestor: MagicMock
    ) -> None:
        _index(
            project,
            mock_ingestor,
            {
                "Lib/A.lean": "def a := 1\n",
                "Main.lean": "import Lib\n\ndef m := 1\n",
            },
        )
        assert _imports(mock_ingestor) == {(_qn("Main"), "ExternalModule", "Lib")}

    def test_a_module_does_not_import_itself(
        self, project: Path, mock_ingestor: MagicMock
    ) -> None:
        _index(project, mock_ingestor, {"Lib/A.lean": "import Lib.A\n\ndef a := 1\n"})
        assert _imports(mock_ingestor) == set()

    def test_an_import_in_a_comment_or_after_a_command_is_no_import(
        self, project: Path, mock_ingestor: MagicMock
    ) -> None:
        _index(
            project,
            mock_ingestor,
            {
                "Lib/A.lean": "def a := 1\n",
                "Main.lean": (
                    '/- import Lib.A -/\n-- import Lib.A\ndef s := "import Lib.A"\n'
                ),
            },
        )
        assert _imports(mock_ingestor) == set()

    def test_open_is_not_an_import(
        self, project: Path, mock_ingestor: MagicMock
    ) -> None:
        _index(
            project,
            mock_ingestor,
            {
                "Lib/A.lean": "namespace Lib.A\ndef a := 1\nend Lib.A\n",
                "Main.lean": "open Lib.A\nopen Lib.A in\ndef m := 1\n",
            },
        )
        assert _imports(mock_ingestor) == set()


class TestInheritance:
    def _inherits(self, mock_ingestor: MagicMock) -> list[tuple[str, str, str]]:
        return _edges(mock_ingestor, cs.RelationshipType.INHERITS)

    def test_extends_is_inheritance(
        self, project: Path, mock_ingestor: MagicMock
    ) -> None:
        _index(
            project,
            mock_ingestor,
            {
                "Geo.lean": (
                    "namespace Geo\n"
                    "structure Point where\n  x : Nat\n"
                    "structure Point3 extends Point where\n  z : Nat\n"
                    "end Geo\n"
                )
            },
        )
        assert self._inherits(mock_ingestor) == [
            (_qn("Geo", "Geo", "Point3"), "Class", _qn("Geo", "Geo", "Point"))
        ]

    def test_several_bases_keep_their_order(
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
                )
            },
        )
        edges = get_relationships(mock_ingestor, cs.RelationshipType.INHERITS)
        ordered = sorted(
            (
                (call.args[3] if len(call.args) > 3 else call.kwargs["properties"])[
                    "base_index"
                ],
                call.args[0][0],
                call.args[2][0],
                call.args[2][2],
            )
            for call in edges
        )
        assert ordered == [
            (0, "Interface", "Interface", _qn("Alg", "Mul'")),
            (1, "Interface", "Interface", _qn("Alg", "One'")),
        ]

    def test_a_base_in_another_file_is_found_by_its_namespace(
        self, project: Path, mock_ingestor: MagicMock
    ) -> None:
        _index(
            project,
            mock_ingestor,
            {
                "Geo/Point.lean": (
                    "namespace Geo\nstructure Point where\n  x : Nat\nend Geo\n"
                ),
                "Geo/Solid.lean": (
                    "import Geo.Point\n\nnamespace Geo.Solid\n"
                    "structure Point3 extends Point where\n  z : Nat\n"
                    "end Geo.Solid\n"
                ),
            },
        )
        assert self._inherits(mock_ingestor) == [
            (
                _qn("Geo", "Solid", "Geo", "Solid", "Point3"),
                "Class",
                _qn("Geo", "Point", "Geo", "Point"),
            )
        ]

    def test_a_base_is_found_through_open(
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

    def test_a_qualified_base_is_found_by_its_full_name(
        self, project: Path, mock_ingestor: MagicMock
    ) -> None:
        _index(
            project,
            mock_ingestor,
            {
                "Geo.lean": (
                    "namespace Geo\nstructure Point where\n  x : Nat\nend Geo\n\n"
                    "structure Point3 extends Geo.Point where\n  z : Nat\n"
                )
            },
        )
        assert self._inherits(mock_ingestor) == [
            (_qn("Geo", "Point3"), "Class", _qn("Geo", "Geo", "Point"))
        ]

    def test_the_innermost_namespace_wins(
        self, project: Path, mock_ingestor: MagicMock
    ) -> None:
        _index(
            project,
            mock_ingestor,
            {
                "Geo.lean": (
                    "structure Point where\n  x : Nat\n\n"
                    "namespace Geo\n"
                    "structure Point where\n  y : Nat\n"
                    "structure Point3 extends Point where\n  z : Nat\n"
                    "end Geo\n"
                )
            },
        )
        assert self._inherits(mock_ingestor) == [
            (_qn("Geo", "Geo", "Point3"), "Class", _qn("Geo", "Geo", "Point"))
        ]

    def test_a_base_the_project_does_not_declare_is_external(
        self, project: Path, mock_ingestor: MagicMock
    ) -> None:
        _index(
            project,
            mock_ingestor,
            {
                "Alg.lean": "class Group' (α : Type) extends Monoid α where\n  inv : α → α\n"
            },
        )
        assert self._inherits(mock_ingestor) == [
            (_qn("Alg", "Group'"), "ExternalModule", "Monoid")
        ]

    def test_a_function_named_like_the_base_is_not_the_base(
        self, project: Path, mock_ingestor: MagicMock
    ) -> None:
        _index(
            project,
            mock_ingestor,
            {
                "Geo.lean": (
                    "def Point := Nat\n\n"
                    "structure Point3 extends Point where\n  z : Nat\n"
                )
            },
        )
        assert self._inherits(mock_ingestor) == [
            (_qn("Geo", "Point3"), "ExternalModule", "Point")
        ]

    def test_a_structure_does_not_inherit_from_itself(
        self, project: Path, mock_ingestor: MagicMock
    ) -> None:
        _index(
            project,
            mock_ingestor,
            {"Geo.lean": "structure Loop extends Loop where\n  x : Nat\n"},
        )
        assert [
            edge
            for edge in self._inherits(mock_ingestor)
            if edge[2] == _qn("Geo", "Loop")
        ] == []

    def test_a_structure_without_extends_inherits_nothing(
        self, project: Path, mock_ingestor: MagicMock
    ) -> None:
        _index(
            project,
            mock_ingestor,
            {
                "Geo.lean": (
                    "-- structure Fake extends Point\n"
                    "structure Point where\n  x : Nat\n"
                    "inductive Shape where\n  | dot (p : Point)\n"
                )
            },
        )
        assert self._inherits(mock_ingestor) == []


class TestWhatIsVisibleComesFirst:
    """A name is first what the file can see; the only declaration of it in
    a file nothing imports is a guess, kept for when there is nothing else."""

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
        inherits = _edges(mock_ingestor, cs.RelationshipType.INHERITS)
        assert (
            _qn("Child", "N", "Child"),
            "Class",
            _qn("Parent", "Parent"),
        ) in inherits
        assert not [
            edge for edge in inherits if edge[2] == _qn("Unused", "N", "Parent")
        ]

    def test_an_unimported_base_is_still_the_only_one_there_is(
        self, project: Path, mock_ingestor: MagicMock
    ) -> None:
        # Negative: with nothing visible, the guess stands.
        _index(
            project,
            mock_ingestor,
            {
                "Unused.lean": "namespace N\nstructure Parent where\n  y : Nat\nend N\n",
                "Child.lean": "namespace N\nstructure Child extends Parent where\n  z : Nat\nend N\n",
            },
        )
        inherits = _edges(mock_ingestor, cs.RelationshipType.INHERITS)
        assert (
            _qn("Child", "N", "Child"),
            "Class",
            _qn("Unused", "N", "Parent"),
        ) in inherits

    def test_an_instance_names_the_visible_class(
        self, project: Path, mock_ingestor: MagicMock
    ) -> None:
        _index(
            project,
            mock_ingestor,
            {
                "Unused.lean": "namespace N\nclass C (α : Type) where\n  c : α\nend N\n",
                "Main.lean": (
                    "class C (α : Type) where\n  c : α\n"
                    "structure T where\n  t : Nat\n\n"
                    "namespace N\ninstance inst : C T := ⟨⟨0⟩⟩\nend N\n"
                ),
            },
        )
        implements = _edges(mock_ingestor, cs.RelationshipType.IMPLEMENTS)
        assert (_qn("Main", "T"), "Interface", _qn("Main", "C")) in implements
        assert not [edge for edge in implements if edge[2] == _qn("Unused", "N", "C")]

    def test_a_namespace_opened_inside_the_current_one_is_looked_in_first(
        self, project: Path, mock_ingestor: MagicMock
    ) -> None:
        # Inside `namespace A`, `open B` opens `A.B` before a root `B`.
        _index(
            project,
            mock_ingestor,
            {
                "Main.lean": (
                    "namespace B\nstructure Point where\n  x : Nat\nend B\n"
                    "namespace A\nnamespace B\nstructure Point where\n  y : Nat\nend B\n"
                    "open B\nstructure P3 extends Point where\n  z : Nat\nend A\n"
                ),
            },
        )
        inherits = _edges(mock_ingestor, cs.RelationshipType.INHERITS)
        assert (
            _qn("Main", "A", "P3"),
            "Class",
            _qn("Main", "A", "B", "Point"),
        ) in inherits

    def test_a_restricted_open_is_found_through_a_namespace_already_open(
        self, project: Path, mock_ingestor: MagicMock
    ) -> None:
        # `open A` then `open B (Point)`: `B` is `A.B`.
        source = (
            "namespace A\nnamespace B\nstructure Point where\n  x : Nat\nend B\nend A\n"
            "open A\nopen B (Point)\n"
            "structure Child extends Point where\n  y : Nat\n"
        )
        _index(project, mock_ingestor, {"Main.lean": source})
        inherits = _edges(mock_ingestor, cs.RelationshipType.INHERITS)
        assert (
            _qn("Main", "Child"),
            "Class",
            _qn("Main", "A", "B", "Point"),
        ) in inherits

    def test_successive_opens_reach_through_each_other(
        self, project: Path, mock_ingestor: MagicMock
    ) -> None:
        # `open A B C` opens `A`, then `A.B`, then `A.B.C`.
        source = (
            "namespace A\nnamespace B\nnamespace C\n"
            "structure Point where\n  x : Nat\nend C\nend B\nend A\n"
            "open A B C\n"
            "structure Child extends Point where\n  y : Nat\n"
        )
        _index(project, mock_ingestor, {"Main.lean": source})
        inherits = _edges(mock_ingestor, cs.RelationshipType.INHERITS)
        assert (
            _qn("Main", "Child"),
            "Class",
            _qn("Main", "A", "B", "C", "Point"),
        ) in inherits

    def test_a_restricted_open_of_a_root_namespace_still_names_it(
        self, project: Path, mock_ingestor: MagicMock
    ) -> None:
        # Negative.
        source = (
            "namespace B\nstructure Point where\n  x : Nat\nend B\n"
            "open B (Point)\n"
            "structure Child extends Point where\n  y : Nat\n"
        )
        _index(project, mock_ingestor, {"Main.lean": source})
        inherits = _edges(mock_ingestor, cs.RelationshipType.INHERITS)
        assert (_qn("Main", "Child"), "Class", _qn("Main", "B", "Point")) in inherits

    def test_a_declaration_is_owned_by_the_file_that_declares_it(
        self, project: Path, mock_ingestor: MagicMock
    ) -> None:
        # `Geo.lean` declares `Geo.Point`: `lean_defs.Geo.Geo.Point`, which
        # also starts with the module of `Geo/Geo.lean`.
        _index(
            project,
            mock_ingestor,
            {
                "Geo.lean": "namespace Geo\nstructure Point where\n  x : Nat\nend Geo\n",
                "Geo/Geo.lean": "def other := 1\n",
                "Main.lean": "import Geo\n\nstructure P3 extends Geo.Point where\n  z : Nat\n",
            },
        )
        inherits = _edges(mock_ingestor, cs.RelationshipType.INHERITS)
        assert (_qn("Main", "P3"), "Class", _qn("Geo", "Geo", "Point")) in inherits


class TestInstances:
    SHAPES = (
        "namespace Geo\n"
        "class Area (α : Type) where\n  area : α → Nat\n"
        "structure Square where\n  side : Nat\n"
        "inductive Shape where\n  | dot\n"
        "end Geo\n"
    )

    def _implements(self, mock_ingestor: MagicMock) -> set[tuple[str, str, str]]:
        return set(_edges(mock_ingestor, cs.RelationshipType.IMPLEMENTS))

    def test_an_instance_is_its_type_implementing_the_class(
        self, project: Path, mock_ingestor: MagicMock
    ) -> None:
        _index(
            project,
            mock_ingestor,
            {
                "Geo.lean": self.SHAPES
                + (
                    "namespace Geo\n"
                    "instance : Area Square where\n  area s := s.side * s.side\n"
                    "instance shapeArea : Area Shape := ⟨fun _ => 0⟩\n"
                    "end Geo\n"
                )
            },
        )
        assert self._implements(mock_ingestor) == {
            (_qn("Geo", "Geo", "Square"), "Interface", _qn("Geo", "Geo", "Area")),
            (_qn("Geo", "Geo", "Shape"), "Interface", _qn("Geo", "Geo", "Area")),
        }
        sources = {
            str(call.args[0][0])
            for call in get_relationships(mock_ingestor, cs.RelationshipType.IMPLEMENTS)
        }
        assert sources == {"Class", "Enum"}

    def test_an_instance_for_a_parameterised_type_names_its_head(
        self, project: Path, mock_ingestor: MagicMock
    ) -> None:
        _index(
            project,
            mock_ingestor,
            {
                "Geo.lean": (
                    "class Area (α : Type) where\n  area : α → Nat\n"
                    "structure Box (α : Type) where\n  inner : α\n"
                    "instance [Area α] : Area (Box α) where\n  area b := 0\n"
                )
            },
        )
        assert self._implements(mock_ingestor) == {
            (_qn("Geo", "Box"), "Interface", _qn("Geo", "Area"))
        }

    def test_an_instance_in_the_classes_file_reaches_a_type_in_another(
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
                ),
            },
        )
        assert self._implements(mock_ingestor) == {
            (_qn("Geo", "Types", "Square"), "Interface", _qn("Geo", "Area", "Area"))
        }

    @pytest.mark.parametrize(
        "instance",
        [
            # Lean's own class: nothing in the project to implement.
            "instance : Add Square where\n  add a b := a\n",
            # Lean's own type.
            "instance : Area Nat where\n  area n := n\n",
            # A class of two types is a relation between them, not one type's.
            "instance : Convert Square Shape where\n  convert s := .dot\n",
            # A function is not a class, and a class is not a type's instance.
            "def NotAClass (α : Type) := α\ninstance : NotAClass Square := ⟨1⟩\n",
            "instance : Area Area where\n  area a := 0\n",
        ],
    )
    def test_what_is_not_a_project_type_for_a_project_class_is_no_edge(
        self, project: Path, mock_ingestor: MagicMock, instance: str
    ) -> None:
        source = (
            self.SHAPES
            + "namespace Geo\n"
            + "class Convert (α β : Type) where\n  convert : α → β\n"
            + instance
            + "end Geo\n"
        )
        _index(project, mock_ingestor, {"Geo.lean": source})
        assert self._implements(mock_ingestor) == set()

    def test_a_definition_is_not_an_instance(
        self, project: Path, mock_ingestor: MagicMock
    ) -> None:
        source = (
            self.SHAPES
            + "namespace Geo\ndef areaOfSquare : Area Square := ⟨fun s => 0⟩\nend Geo\n"
        )
        _index(project, mock_ingestor, {"Geo.lean": source})
        assert self._implements(mock_ingestor) == set()

    def test_an_instance_in_a_third_file_adds_no_edge(
        self, project: Path, mock_ingestor: MagicMock
    ) -> None:
        # The edge joins the type and the class, so it is recorded only by a
        # file that declares one of them: a file declaring neither could not
        # take the edge back when it changes.
        _index(
            project,
            mock_ingestor,
            {
                "Geo/Types.lean": "structure Square where\n  side : Nat\n",
                "Geo/Area.lean": "class Area (α : Type) where\n  area : α → Nat\n",
                "Geo/Orphan.lean": (
                    "import Geo.Types\nimport Geo.Area\n\n"
                    "instance : Area Square where\n  area s := s.side\n"
                ),
            },
        )
        assert self._implements(mock_ingestor) == set()
        assert _qn("Geo", "Orphan", "instAreaSquare") in get_node_names(
            mock_ingestor, NodeType.FUNCTION
        )


def test_no_node_is_recorded_twice(project: Path, mock_ingestor: MagicMock) -> None:
    _index(
        project,
        mock_ingestor,
        {
            "Geo.lean": (
                "structure Point where\n  x : Nat\n"
                "structure Point3 extends Point where\n  z : Nat\n"
                "class Area (α : Type) where\n  area : α → Nat\n"
                "instance : Area Point where\n  area p := p.x\n"
            )
        },
    )
    for label in (NodeType.CLASS, NodeType.INTERFACE, NodeType.FUNCTION):
        names = [
            call[0][1]["qualified_name"] for call in get_nodes(mock_ingestor, label)
        ]
        assert len(names) == len(set(names)), names
