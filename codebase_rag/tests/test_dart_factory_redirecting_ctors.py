# Dart constructor forms that emitted no outgoing edges, and a chained call
# on a method's return value that lost its second hop (issue #2482):
#   - a `factory` constructor's arrow or block body was never scanned, since
#     factory_constructor_signature has no `name` field and the class walk
#     skipped every member it could not name;
#   - a redirecting `: this(...)` / `: this.named(...)` and a `: super(...)` /
#     `: super.named(...)` initializer call another constructor without any
#     call-expression node, and calls in their arguments fell outside the
#     body-less constructor's slice;
#   - `p.move(1).sum()` typed the receiver as `Point` but never looked at the
#     extensions declared `on Point`, where `sum` lives.


from __future__ import annotations

from pathlib import Path
from unittest.mock import MagicMock

import pytest

from codebase_rag import constants as cs
from codebase_rag.tests.conftest import run_updater

SKIP = "dart"


FACTORIES_DART = """\
int audit() => 1;
int helper() => 2;
int compute() => 3;

class Conn {
  final int port;
  Conn() : port = compute();
  Conn._(this.port);
  factory Conn.arrow() => Conn();
  factory Conn.block() {
    audit();
    return Conn();
  }
  factory Conn.fromPort(int p) {
    return Conn._(p);
  }
  Conn.named() : this();
  Conn.other(int x) : this.named();
  Conn.priv() : this._(helper());
  factory Conn.idle() {
    return Conn.named();
  }
}

class Base {
  Base(int x);
  Base.named(int y);
  Base._();
}

class Derived extends Base {
  Derived() : super(1);
  Derived.n() : super.named(helper());
  const Derived.c() : super._();
  Derived.withBody() : super(2) {
    audit();
  }
}

class Plain {}

class Child extends Plain {
  Child() : super();
}

class Svc {
  Svc() {
    audit();
  }
}
"""


SHAPES_DART = """\
class Point {
  int x = 0;
  int y = 0;
  Point move(int dx) {
    return Point();
  }
  int norm() => x;
  make() => Point();
}

class Origin extends Point {}

class Other {
  int sum() => 3;
  int spin() => 4;
}

extension PointOps on Point {
  int sum() => x + y;
  int norm() => 0;
  Point twin() => this;
}

extension OtherOps on Other {
  int only() => 5;
}

int useAll() {
  Point p = Point();
  Point q = Point();
  return p.move(1).sum() + q.sum();
}

int useInstanceFirst() {
  Point p = Point();
  return p.move(1).norm();
}

int useInherited() {
  Origin o = Origin();
  return o.move(2).sum() + o.sum();
}

int useExtensionHop() {
  Point p = Point();
  return p.twin().move(3).norm();
}

int useForeign() {
  Point p = Point();
  return p.move(1).only() + p.move(1).spin();
}

int useUntyped() {
  Point p = Point();
  return p.make().sum();
}
"""


AREA_A_DART = """\
import 'shapes.dart';

extension AreaA on Point {
  int area() => 1;
}
"""


AREA_B_DART = """\
import 'shapes.dart';

extension AreaB on Point {
  int area() => 2;
}
"""


USE_ONE_DART = """\
import 'shapes.dart';
import 'area_a.dart';

int useOneArea() {
  Point p = Point();
  return p.move(1).area() + p.area();
}
"""


USE_BOTH_DART = """\
import 'shapes.dart';
import 'area_a.dart';
import 'area_b.dart';

int useBothAreas() {
  Point p = Point();
  return p.move(1).area() + p.area();
}
"""


@pytest.fixture
def dart_ctor_project(temp_repo: Path) -> Path:
    root = temp_repo / "dctors"
    lib = root / "lib"
    lib.mkdir(parents=True)
    (lib / "factories.dart").write_text(FACTORIES_DART, encoding="utf-8")
    (lib / "shapes.dart").write_text(SHAPES_DART, encoding="utf-8")
    (lib / "area_a.dart").write_text(AREA_A_DART, encoding="utf-8")
    (lib / "area_b.dart").write_text(AREA_B_DART, encoding="utf-8")
    (lib / "use_one.dart").write_text(USE_ONE_DART, encoding="utf-8")
    (lib / "use_both.dart").write_text(USE_BOTH_DART, encoding="utf-8")
    return root


Edge = tuple[str, str, int | None, int | None]


def _edges(mock_ingestor: MagicMock, rel: str) -> list[Edge]:
    out: list[Edge] = []
    for c in mock_ingestor.ensure_relationship_batch.call_args_list:
        if str(c.args[1]) != rel:
            continue
        props = c.kwargs.get("properties") or {}
        out.append(
            (
                str(c.args[0][2]),
                str(c.args[2][2]),
                props.get(cs.KEY_LINE),
                props.get(cs.KEY_COL),
            )
        )
    return out


def _pairs(edges: list[Edge]) -> set[tuple[str, str]]:
    return {(src, dst) for src, dst, _line, _col in edges}


def _has(edges: list[Edge], src_suffix: str, dst_suffix: str) -> bool:
    return any(
        src.endswith(src_suffix) and dst.endswith(dst_suffix)
        for src, dst in _pairs(edges)
    )


def _targets(edges: list[Edge], src_suffix: str) -> set[str]:
    return {dst for src, dst in _pairs(edges) if src.endswith(src_suffix)}


def _sites(edges: list[Edge], src_suffix: str, dst_suffix: str) -> set[int | None]:
    return {
        line
        for src, dst, line, _col in edges
        if src.endswith(src_suffix) and dst.endswith(dst_suffix)
    }


@pytest.fixture
def graph(dart_ctor_project: Path, mock_ingestor: MagicMock) -> MagicMock:
    run_updater(dart_ctor_project, mock_ingestor, skip_if_missing=SKIP)
    return mock_ingestor


class TestFactoryConstructorBodies:
    def test_arrow_factory_instantiates_and_calls_the_constructor(
        self, graph: MagicMock
    ) -> None:
        calls = _edges(graph, cs.RelationshipType.CALLS.value)
        inst = _edges(graph, cs.RelationshipType.INSTANTIATES.value)
        assert _has(inst, ".factories.Conn.arrow", ".factories.Conn"), sorted(
            _pairs(inst)
        )
        assert _has(calls, ".factories.Conn.arrow", ".factories.Conn.Conn"), sorted(
            _pairs(calls)
        )

    def test_factory_reaches_a_private_named_constructor(
        self, graph: MagicMock
    ) -> None:
        # dart-lang/http: `return CupertinoClient._(session);` inside a
        # factory left the private constructor reported dead.
        calls = _edges(graph, cs.RelationshipType.CALLS.value)
        assert _has(calls, ".factories.Conn.fromPort", ".factories.Conn._"), sorted(
            _pairs(calls)
        )


class TestRedirectingConstructors:
    def test_this_redirect_calls_the_default_constructor(
        self, graph: MagicMock
    ) -> None:
        calls = _edges(graph, cs.RelationshipType.CALLS.value)
        assert _has(calls, ".factories.Conn.named", ".factories.Conn.Conn"), sorted(
            _pairs(calls)
        )
        # The edge sits on the `this(...)` redirect's own line.
        assert _sites(calls, ".factories.Conn.named", ".factories.Conn.Conn") == {17}

    def test_super_initializer_calls_the_superclass_constructor(
        self, graph: MagicMock
    ) -> None:
        calls = _edges(graph, cs.RelationshipType.CALLS.value)
        assert _has(calls, ".factories.Derived.Derived", ".factories.Base.Base"), (
            sorted(_pairs(calls))
        )

    def test_field_initializer_call_belongs_to_the_constructor(
        self, graph: MagicMock
    ) -> None:
        calls = _edges(graph, cs.RelationshipType.CALLS.value)
        assert _has(calls, ".factories.Conn.Conn", ".factories.compute"), sorted(
            _pairs(calls)
        )


class TestChainedExtensionMembers:
    def test_chained_call_reaches_the_extension_member(self, graph: MagicMock) -> None:
        calls = _edges(graph, cs.RelationshipType.CALLS.value)
        # Both `p.move(1).sum()` and `q.sum()` on line 31, one edge each.
        cols = {
            col
            for src, dst, line, col in calls
            if src.endswith(".shapes.useAll")
            and dst.endswith(".shapes.PointOps.sum")
            and line == 31
        }
        assert len(cols) == 2, sorted(calls)

    def test_extension_on_a_base_class_serves_the_subclass(
        self, graph: MagicMock
    ) -> None:
        calls = _edges(graph, cs.RelationshipType.CALLS.value)
        assert _has(calls, ".shapes.useInherited", ".shapes.PointOps.sum"), sorted(
            _pairs(calls)
        )


class TestConstructorNegatives:
    def test_a_redirect_instantiates_nothing(self, graph: MagicMock) -> None:
        # A redirecting or super-delegating constructor runs another
        # constructor on the SAME object; it constructs no new instance.
        inst = _edges(graph, cs.RelationshipType.INSTANTIATES.value)
        for caller in (
            ".factories.Conn.named",
            ".factories.Conn.other",
            ".factories.Conn.priv",
            ".factories.Derived.Derived",
            ".factories.Derived.n",
            ".factories.Derived.c",
        ):
            assert not _targets(inst, caller), (caller, sorted(_pairs(inst)))


class TestExtensionNegatives:
    def test_instance_member_wins_over_an_extension_member(
        self, graph: MagicMock
    ) -> None:
        calls = _edges(graph, cs.RelationshipType.CALLS.value)
        assert _has(calls, ".shapes.useInstanceFirst", ".shapes.Point.norm"), sorted(
            _pairs(calls)
        )
        assert not _has(calls, ".shapes.useInstanceFirst", ".shapes.PointOps.norm"), (
            sorted(_pairs(calls))
        )


def _project(temp_repo: Path, name: str, files: dict[str, str]) -> Path:
    root = temp_repo / name
    lib = root / "lib"
    lib.mkdir(parents=True)
    for rel, text in files.items():
        (lib / rel).write_text(text, encoding="utf-8")
    return root


def _index(root: Path, mock_ingestor: MagicMock) -> list[Edge]:
    run_updater(root, mock_ingestor, skip_if_missing=SKIP)
    return _edges(mock_ingestor, cs.RelationshipType.CALLS.value)


VISIBILITY_FILES = {
    "kinds.dart": "class Base {}\nclass Derived extends Base {}\n",
    "base_ops.dart": (
        "import 'kinds.dart';\n\nextension BaseOps on Base {\n  int ping() => 1;\n}\n"
    ),
    "derived_ops.dart": (
        "import 'kinds.dart';\n\n"
        "extension DerivedOps on Derived {\n  int ping() => 2;\n}\n"
    ),
    "barrel.dart": "export 'derived_ops.dart';\n",
    "uses_only.dart": "import 'derived_ops.dart';\n",
    "use_base.dart": (
        "import 'kinds.dart';\nimport 'base_ops.dart';\n\n"
        "int useBase() {\n  Derived d = Derived();\n  return d.ping();\n}\n"
    ),
    "use_both.dart": (
        "import 'kinds.dart';\nimport 'base_ops.dart';\nimport 'derived_ops.dart';\n\n"
        "int useBoth() {\n  Derived d = Derived();\n  return d.ping();\n}\n"
    ),
    "use_barrel.dart": (
        "import 'kinds.dart';\nimport 'base_ops.dart';\nimport 'barrel.dart';\n\n"
        "int useBarrel() {\n  Derived d = Derived();\n  return d.ping();\n}\n"
    ),
    "use_transitive.dart": (
        "import 'kinds.dart';\nimport 'base_ops.dart';\nimport 'uses_only.dart';\n\n"
        "int useTransitive() {\n  Derived d = Derived();\n  return d.ping();\n}\n"
    ),
    "use_package.dart": (
        "import 'kinds.dart';\nimport 'package:dvis/derived_ops.dart';\n\n"
        "int usePackage() {\n  Derived d = Derived();\n  return d.ping();\n}\n"
    ),
}


class TestExtensionVisibilityAcrossLevels:
    """An extension the caller's library cannot see never applies, at any
    inheritance level: an unimported one `on Derived` must not beat an
    imported one `on Base` (Greptile, PR #2804)."""

    @pytest.fixture
    def calls(self, temp_repo: Path, mock_ingestor: MagicMock) -> list[Edge]:
        return _index(_project(temp_repo, "dvis", VISIBILITY_FILES), mock_ingestor)

    def test_an_exported_extension_is_visible_through_the_barrel(
        self, calls: list[Edge]
    ) -> None:
        assert _targets(calls, ".use_barrel.useBarrel") == {
            "dvis.lib.derived_ops.DerivedOps.ping"
        }, sorted(_pairs(calls))


PREFIXED_ON_FILES = {
    "geo.dart": "class Point {\n  Point move(int dx) => Point();\n}\n",
    "other_geo.dart": "class Point {\n  int z = 0;\n}\n",
    "ops.dart": (
        "import 'geo.dart' as p;\n\nextension Ops on p.Point {\n  int sum() => 1;\n}\n"
    ),
    "other_ops.dart": (
        "import 'other_geo.dart' as p;\n\n"
        "extension OtherOps on p.Point {\n  int total() => 1;\n}\n"
    ),
    "use.dart": (
        "import 'geo.dart';\nimport 'ops.dart';\nimport 'other_ops.dart';\n\n"
        "int usePrefixed() {\n  Point q = Point();\n"
        "  return q.move(1).sum() + q.sum();\n}\n\n"
        "int useOtherPoint() {\n  Point q = Point();\n"
        "  return q.move(1).total() + q.total();\n}\n"
    ),
}


class TestPrefixedExtensionOnType:
    """`extension Ops on p.Point` names Point through the extension's own
    import prefix (Greptile, PR #2804)."""

    @pytest.fixture
    def calls(self, temp_repo: Path, mock_ingestor: MagicMock) -> list[Edge]:
        return _index(_project(temp_repo, "dpre", PREFIXED_ON_FILES), mock_ingestor)

    def test_prefixed_on_type_serves_chained_and_direct_calls(
        self, calls: list[Edge]
    ) -> None:
        cols = {
            col
            for src, dst, _line, col in calls
            if src.endswith(".use.usePrefixed") and dst == "dpre.lib.ops.Ops.sum"
        }
        assert len(cols) == 2, sorted(calls)


SUPER_TARGET_FILES = {
    "local.dart": "class Local {\n  Local.named();\n  void other() {}\n}\n",
    "mix.dart": (
        "import 'package:ext/ext.dart';\nimport 'local.dart';\n"
        "import 'local.dart' as lp;\n\n"
        "mixin M {\n  void named() {}\n}\n\n"
        "class Iface {\n  Iface.named();\n}\n\n"
        "class ViaMixin extends External with M {\n  ViaMixin() : super.named();\n}\n\n"
        "class ViaIface extends External implements Iface {\n"
        "  ViaIface() : super.named();\n}\n\n"
        "class OnlyMixin with M {\n  OnlyMixin() : super.named();\n}\n\n"
        "class LocalBase extends Local with M {\n  LocalBase() : super.named();\n}\n\n"
        "class PrefixedBase extends lp.Local {\n  PrefixedBase() : super.named();\n}\n"
    ),
}


class TestSuperDelegationTarget:
    """`: super.named()` runs a constructor of the `extends` class only: never
    a mixin's method, an interface's constructor, or anything when there is
    no `extends` (Greptile, PR #2804)."""

    @pytest.fixture
    def calls(self, temp_repo: Path, mock_ingestor: MagicMock) -> list[Edge]:
        return _index(_project(temp_repo, "dmix", SUPER_TARGET_FILES), mock_ingestor)

    def test_super_reaches_the_extends_base_past_a_mixin(
        self, calls: list[Edge]
    ) -> None:
        assert _targets(calls, ".mix.LocalBase.LocalBase") == {
            "dmix.lib.local.Local.named"
        }, sorted(_pairs(calls))
