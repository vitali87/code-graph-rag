"""A method's call to a method its class inherits binds the base's method (issue #3169)."""

from __future__ import annotations

from pathlib import Path
from unittest.mock import MagicMock

from codebase_rag import constants as cs
from codebase_rag.tests.conftest import create_and_run_updater, get_relationships

_Calls = dict[tuple[str, str], str]


def _calls(root: Path, files: dict[str, str], grammar: str) -> _Calls:
    for rel, text in files.items():
        (root / rel).parent.mkdir(parents=True, exist_ok=True)
        (root / rel).write_text(text, encoding="utf-8")
    mock = MagicMock()
    create_and_run_updater(root, mock, skip_if_missing=grammar)
    return {
        (str(c.args[0][2]).split(".", 1)[1], str(c.args[2][2]).split(".", 1)[1]): str(
            (c.kwargs.get("properties") or {}).get(cs.KEY_RESOLUTION)
        )
        for c in get_relationships(mock, cs.RelationshipType.CALLS)
    }


def _callees(calls: _Calls, caller: str) -> dict[str, str]:
    return {to: res for (src, to), res in calls.items() if src == caller}


def test_inherited_calls_and_non_inherited_controls(tmp_path: Path) -> None:
    cpp = _calls(
        tmp_path / "cpp",
        {
            "shapes.cpp": """\
int free_fn() { return 7; }
class Archive { public: int label() { return 0; } int own() { return 0; } };
class Base { public: int label() { return 1; } int own() { return 2; } };
class Circle : public Base {
 public:
  int own() { return 3; }
  int implicitCall() { return label(); }
  int thisCall() { return this->label(); }
  int ownCall() { return own(); }
  int freeCall() { return free_fn(); }
};
"""
        },
        "cpp",
    )
    dart = _calls(
        tmp_path / "dart",
        {
            "pubspec.yaml": 'name: shapes\nenvironment:\n  sdk: ">=3.0.0 <4.0.0"\n',
            "lib/shapes.dart": """\
mixin Describes { String describe() => "mixin"; }
class Archive { String label() => "archive"; String describe() => "archive"; String shout() => "a"; }
class Base { String label() => "base"; String shout() => "b"; }
String shout() => "top";
class Circle extends Base with Describes {
  String implicitCall() => label();
  String thisCall() => this.label();
  String mixinCall() => describe();
  String topLevelCall() => shout();
}
""",
        },
        "dart",
    )
    php = _calls(
        tmp_path / "php",
        {
            "shapes.php": """\
<?php
function helper(): string { return "fn"; }
trait Describes { public function describe(): string { return "trait"; } }
class Archive { public function label(): string { return "a"; } public function describe(): string { return "a"; } public function helper(): string { return "a"; } }
class Base { public function label(): string { return "b"; } public function helper(): string { return "b"; } }
class Circle extends Base {
    use Describes;
    public function thisCall(): string { return $this->label(); }
    public function traitCall(): string { return $this->describe(); }
    public function functionCall(): string { return helper(); }
}
"""
        },
        "php",
    )
    for edges, caller, callee in (
        (cpp, "shapes.Circle.implicitCall", "shapes.Base.label"),
        (cpp, "shapes.Circle.thisCall", "shapes.Base.label"),
        (dart, "lib.shapes.Circle.implicitCall", "lib.shapes.Base.label"),
        (dart, "lib.shapes.Circle.thisCall", "lib.shapes.Base.label"),
        (dart, "lib.shapes.Circle.mixinCall", "lib.shapes.Describes.describe"),
        (php, "shapes.Circle.thisCall", "shapes.Base.label"),
        (php, "shapes.Circle.traitCall", "shapes.Describes.describe"),
    ):
        assert _callees(edges, caller) == {callee: "exact"}, (caller, edges)
    for edges, caller, callee in (
        (cpp, "shapes.Circle.ownCall", "shapes.Circle.own"),
        (cpp, "shapes.Circle.freeCall", "shapes.free_fn"),
        (dart, "lib.shapes.Circle.topLevelCall", "lib.shapes.shout"),
        (php, "shapes.Circle.functionCall", "shapes.helper"),
    ):
        assert callee in _callees(edges, caller), (caller, edges)


def test_trait_and_mixin_overrides_and_php_bare_functions(tmp_path: Path) -> None:
    dart = _calls(
        tmp_path / "dart",
        {
            "pubspec.yaml": 'name: shapes\nenvironment:\n  sdk: ">=3.0.0 <4.0.0"\n',
            "lib/signs.dart": """\
mixin Quiet { String label() => "quiet"; }
mixin Loud { String label() => "loud"; }
class Base { String label() => "base"; }
class Sign extends Base with Loud { String implicitCall() => label(); }
class Banner extends Base with Loud, Quiet { String implicitCall() => label(); }
""",
        },
        "dart",
    )
    php = _calls(
        tmp_path / "php",
        {
            "lib/helper.php": '<?php\nnamespace Lib;\nfunction helper(): string { return "lib"; }\n',
            "helpers.php": '<?php\nfunction shout(): string { return "fn"; }\n',
            "signs.php": """\
<?php
use function Lib\\helper;
trait Loud { public function label(): string { return "loud"; } }
class Base { public function label(): string { return "base"; } public function shout(): string { return "base"; } public function HELPER(): string { return "base"; } }
class Sign extends Base {
    use Loud;
    public function thisCall(): string { return $this->label(); }
    public function globalCall(): string { return shout(); }
    public function foldedCall(): string { return HELPER(); }
}
""",
            "picks.php": """\
<?php
trait First { public function label(): string { return "first"; } }
trait Second { public function label(): string { return "second"; } }
class Picked { use First, Second { First::label insteadof Second; } public function thisCall(): string { return $this->label(); } }
class PickedLater { use Second, First { Second::LABEL insteadof First; } public function thisCall(): string { return $this->label(); } }
""",
        },
        "php",
    )
    assert _callees(dart, "lib.signs.Sign.implicitCall") == {
        "lib.signs.Loud.label": "exact"
    }
    assert _callees(dart, "lib.signs.Banner.implicitCall") == {
        "lib.signs.Quiet.label": "exact"
    }
    assert _callees(php, "signs.Sign.thisCall") == {"signs.Loud.label": "exact"}
    assert _callees(php, "picks.Picked.thisCall") == {"picks.First.label": "exact"}
    assert _callees(php, "picks.PickedLater.thisCall") == {
        "picks.Second.label": "exact"
    }
    assert "signs.Base.shout" not in _callees(php, "signs.Sign.globalCall")
    assert "signs.Base.HELPER" not in _callees(php, "signs.Sign.foldedCall")


def test_dart_imports_exports_parts_and_package_uris(tmp_path: Path) -> None:
    imp = _calls(
        tmp_path / "imp",
        {
            "pubspec.yaml": 'name: shapes\nenvironment:\n  sdk: ">=3.0.0 <4.0.0"\n',
            "lib/helpers.dart": "part 'pieces.dart';\nString shout() => \"top\";\n",
            "lib/pieces.dart": "part of 'helpers.dart';\nString hum() => \"part\";\n",
            "lib/more.dart": 'String whisper() => "more";\n',
            "lib/barrel.dart": "export 'more.dart';\n",
            "lib/other.dart": 'String yell() => "other";\n',
            "lib/signs.dart": """\
import 'helpers.dart';
import 'barrel.dart';
import 'other.dart' as p;
class Base { String shout() => "b"; String whisper() => "b"; String hum() => "b"; String yell() => "b"; }
class Sign extends Base {
  String importedCall() => shout();
  String exportedCall() => whisper();
  String partCall() => hum();
  String prefixedCall() => yell();
}
""",
        },
        "dart",
    )
    for caller, callee in (
        ("lib.signs.Sign.importedCall", "lib.helpers.shout"),
        ("lib.signs.Sign.exportedCall", "lib.more.whisper"),
        ("lib.signs.Sign.partCall", "lib.pieces.hum"),
    ):
        c = _callees(imp, caller)
        assert callee in c, caller
        assert not any(".Base." in to for to in c), caller
    assert _callees(imp, "lib.signs.Sign.prefixedCall") == {
        "lib.signs.Base.yell": "exact"
    }

    pkg = _calls(
        tmp_path / "pkg",
        {
            "pubspec.yaml": 'name: shapes\nenvironment:\n  sdk: ">=3.0.0 <4.0.0"\n',
            "lib/helpers.dart": 'String shout() => "top";\n',
            "lib/base.dart": 'class Base { String shout() => "b"; String emit() => "b"; }\n',
            "lib/signs.dart": """\
import 'package:shapes/helpers.dart';
import 'package:bloc/bloc.dart';
import 'base.dart';
class Sign extends Base { String packageCall() => shout(); String unreadCall() => emit(); }
""",
            "lib/plain.dart": "import 'base.dart';\nclass Plain extends Base { String resolvedCall() => shout(); }\n",
        },
        "dart",
    )
    pc = _callees(pkg, "lib.signs.Sign.packageCall")
    assert "lib.helpers.shout" in pc
    assert not any(".Base." in to for to in pc)
    assert _callees(pkg, "lib.signs.Sign.unreadCall") == {"lib.base.Base.emit": "exact"}
    assert _callees(pkg, "lib.plain.Plain.resolvedCall") == {
        "lib.base.Base.shout": "exact"
    }


def test_other_receivers_own_object_and_inherited_factory_chains(
    tmp_path: Path,
) -> None:
    php = _calls(
        tmp_path / "php",
        {
            "receivers.php": """\
<?php
class Archive { public function label(): string { return "archive"; } }
class Base { public function label(): string { return "base"; } }
class Circle extends Base {
    private $repo;
    public function otherCall($other): string { return $other->label(); }
    public function chainCall(): string { return $this->repo->label(); }
    public function scopedCall(): string { return Archive::label(); }
    public function nullsafeCall(): string { return $this?->label(); }
}
"""
        },
        "php",
    )
    cpp = _calls(
        tmp_path / "cpp",
        {
            "receivers.cpp": """\
class Archive { public: int label() { return 0; } };
class Base { public: int label() { return 1; } Archive* getA() { return nullptr; } };
struct Holder { Archive b; };
class Circle : public Base {
 public:
  Archive items[2];
  int factoryCall() { return getA()->label(); }
  int chainCall(Holder a) { return a.b.label(); }
  int indexCall() { return items[0].label(); }
  int derefCall(Archive* p) { return (*p).label(); }
  int derefThisCall() { return (*this).label(); }
};
"""
        },
        "cpp",
    )
    scala = _calls(
        tmp_path / "scala",
        {
            "Receivers.scala": """\
package s
class Archive { def label(y: Int): String = "archive" }
class Base { def label(y: Int): String = "base" }
class Circle extends Base {
  def infixCall(xs: Archive, y: Int): String = xs label y
  def dotCall(xs: Archive): String = xs.label(1)
}
"""
        },
        "scala",
    )
    for edges, caller in (
        (php, "receivers.Circle.otherCall"),
        (php, "receivers.Circle.chainCall"),
        (php, "receivers.Circle.scopedCall"),
        (cpp, "receivers.Circle.chainCall"),
        (cpp, "receivers.Circle.indexCall"),
        (cpp, "receivers.Circle.derefCall"),
        (scala, "Receivers.Circle.infixCall"),
        (scala, "Receivers.Circle.dotCall"),
    ):
        c = _callees(edges, caller)
        assert not any(to.endswith(".Base.label") for to in c)
        assert any(to.endswith(".Archive.label") for to in c)
    assert _callees(php, "receivers.Circle.nullsafeCall") == {
        "receivers.Base.label": "exact"
    }
    assert _callees(cpp, "receivers.Circle.derefThisCall") == {
        "receivers.Base.label": "exact"
    }
    assert _callees(cpp, "receivers.Circle.factoryCall") == {
        "receivers.Base.getA": "exact",
        "receivers.Archive.label": "exact",
    }


def test_parameter_local_hiding_php_composition_and_scala_control(
    tmp_path: Path,
) -> None:
    cpp = _calls(
        tmp_path / "cpp",
        {
            "hide.cpp": """\
class Other { public: int label() { return 0; } };
class Base { public: int label() { return 1; } };
class Kid : public Base {
 public:
  int run(int (*label)()) { return label(); }
  int local() { auto label = [] { return 2; }; return label(); }
  int plain() { return label(); }
};
"""
        },
        "cpp",
    )
    dart = _calls(
        tmp_path / "dart",
        {
            "pubspec.yaml": 'name: shapes\nenvironment:\n  sdk: ">=3.0.0 <4.0.0"\n',
            "lib/hide.dart": """\
class Other { String label() => "o"; }
class Base { String label() => "b"; }
class Kid extends Base {
  String run(String Function() label) => label();
  String explicit(String Function() label) => this.label();
  String plain() => label();
}
""",
        },
        "dart",
    )
    php = _calls(
        tmp_path / "php",
        {
            "compose.php": """\
<?php
trait T { public function label(): string { return "t"; } }
class P { use T; public function label(): string { return "p"; } }
class C extends P { use T; public function call(): string { return $this->label(); } }
class B2 { public function label(): string { return "b2"; } }
class C2 extends B2 { public function LABEL(): string { return "c2"; } public function call(): string { return $this->label(); } }
trait First2 { public function label(): string { return "1"; } }
trait Second2 { public function label(): string { return "2"; } }
class PP { use First2, Second2 { First2::label insteadof Second2; } }
class CC extends PP { use Second2; public function call(): string { return $this->label(); } }
function make() { return new class extends P { use T; public function call(): string { return $this->label(); } }; }
"""
        },
        "php",
    )
    scala = _calls(
        tmp_path / "scala",
        {
            "Hide.scala": """\
package s
class A { def label(): String = "a" }
class Z { def label(): String = "z" }
class Base { def make(): A = new A() }
class Kid extends Base { def run(make: () => Z): String = make().label() }
"""
        },
        "scala",
    )
    assert _callees(cpp, "hide.Kid.run").get("hide.Base.label") != "exact"
    assert _callees(cpp, "hide.Kid.local").get("hide.Base.label") != "exact"
    assert _callees(dart, "lib.hide.Kid.run").get("lib.hide.Base.label") != "exact"
    assert _callees(scala, "Hide.Kid.run").get("Hide.Base.make") != "exact"
    assert _callees(cpp, "hide.Kid.plain").get("hide.Base.label") == "exact"
    assert _callees(dart, "lib.hide.Kid.plain").get("lib.hide.Base.label") == "exact"
    assert _callees(dart, "lib.hide.Kid.explicit").get("lib.hide.Base.label") == "exact"
    assert _callees(php, "compose.C.call").get("compose.T.label") == "exact"
    assert _callees(php, "compose.C2.call").get("compose.C2.LABEL") == "exact"
    assert _callees(php, "compose.CC.call").get("compose.Second2.label") == "exact"
    anon = {
        to: res
        for (src, to), res in php.items()
        if src.startswith("compose.make.") and src.endswith(".call")
    }
    assert anon == {"compose.T.label": "exact"}


def test_php_trait_aliases_and_inherited_chain_roots(tmp_path: Path) -> None:
    php = _calls(
        tmp_path / "php",
        {
            "alias.php": """\
<?php
trait T { public function original(): string { return "t"; } }
trait First { public function label(): string { return "1"; } }
trait Second { public function label(): string { return "2"; } }
class Base { public function label(): string { return "b"; } public function quiet(): string { return "b"; } public function picked(): string { return "b"; } }
class Named extends Base { use T { T::original as label; } public function call(): string { return $this->label(); } }
class Bare extends Base { use T { original as protected quiet; } public function call(): string { return $this->quiet(); } }
class Excluded extends Base { use First, Second { First::label insteadof Second; Second::label as picked; } public function call(): string { return $this->picked(); } }
class Inherits extends Named { public function call(): string { return $this->label(); } }
class Visibility extends Base { use T { original as protected; } public function call(): string { return $this->label(); } }
"""
        },
        "php",
    )
    cpp = _calls(
        tmp_path / "cpp",
        {
            "template.cpp": """\
class A { public: int label() { return 1; } };
class B { public: int label() { return 2; } };
template <typename T> B* make() { return nullptr; }
class Base { public: template <typename T> A* make() { return nullptr; } };
class Kid : public Base { public: int chain() { return make<int>()->label(); } };
""",
            "chain.cpp": """\
class A { public: int label() { return 1; } };
class Z { public: int label() { return 2; } };
class Base { public: A* make() { return nullptr; } };
class Kid : public Base {
 public:
  int run(Z* (*make)()) { return make()->label(); }
  int local() { auto make = []() -> Z* { return nullptr; }; return make()->label(); }
  int plain() { return make()->label(); }
};
""",
        },
        "cpp",
    )
    dart = _calls(
        tmp_path / "dart",
        {
            "pubspec.yaml": 'name: shapes\nenvironment:\n  sdk: ">=3.0.0 <4.0.0"\n',
            "lib/chain.dart": """\
class A { String label() => "a"; }
class Z { String label() => "z"; }
class Base { A make() => A(); }
class Kid extends Base {
  String run(Z Function() make) => make().label();
  String explicit(Z Function() make) => this.make().label();
  String plain() => make().label();
}
""",
        },
        "dart",
    )
    for caller, callee in (
        ("alias.Named.call", "alias.T.original"),
        ("alias.Bare.call", "alias.T.original"),
        ("alias.Excluded.call", "alias.Second.label"),
        ("alias.Inherits.call", "alias.T.original"),
        ("alias.Visibility.call", "alias.Base.label"),
    ):
        assert _callees(php, caller) == {callee: "exact"}, caller
    assert _callees(cpp, "chain.Kid.run").get("chain.A.label") != "exact"
    assert _callees(cpp, "chain.Kid.local").get("chain.A.label") != "exact"
    assert _callees(dart, "lib.chain.Kid.run").get("lib.chain.A.label") != "exact"
    assert _callees(cpp, "chain.Kid.plain").get("chain.A.label") == "exact"
    assert _callees(cpp, "template.Kid.chain").get("template.A.label") == "exact"
    assert _callees(dart, "lib.chain.Kid.plain").get("lib.chain.A.label") == "exact"
    assert _callees(dart, "lib.chain.Kid.explicit").get("lib.chain.A.label") == "exact"


def test_cpp_fields_multi_bases_php_namespaces_abstract_traits_and_dart_mixins(
    tmp_path: Path,
) -> None:
    cpp = _calls(
        tmp_path / "cpp",
        {
            "fields.cpp": """\
class Other { public: int label() { return 0; } };
class Base { public: int label() { return 1; } };
class Kid : public Base {
 public:
  int (*label)();
  int run();
  int runThis();
  int inThis() { return this->label(); }
};
int Kid::run() { return label(); }
int Kid::runThis() { return this->label(); }
class Mid : public Base { public: int (*label)(); };
class Leaf : public Mid { public: int run() { return label(); } };
""",
            "two.cpp": """\
struct A { int label() { return 1; } };
struct B { int label() { return 2; } };
struct Side { int other() { return 3; } };
struct C : A, B { using B::label; int run() { return label(); } int runThis() { return this->label(); } };
struct E : B, A { using A::label; int run() { return label(); } };
struct G : A, Side { int run() { return label(); } };
struct L : virtual A {};
struct R : virtual A {};
struct V : L, R { int run() { return label(); } };
""",
        },
        "cpp",
    )
    for caller in (
        "fields.Kid.run",
        "fields.Kid.runThis",
        "fields.Kid.inThis",
        "fields.Leaf.run",
    ):
        assert _callees(cpp, caller).get("fields.Base.label") != "exact", caller
    # A class-body using-declaration selects one of two base methods
    # for both implicit and explicit calls through this (#3684).
    for caller in ("two.C.run", "two.C.runThis"):
        assert _callees(cpp, caller) == {"two.B.label": "exact"}, caller
    for caller in ("two.E.run", "two.G.run", "two.V.run"):
        assert _callees(cpp, caller) == {"two.A.label": "exact"}, caller

    php = _calls(
        tmp_path / "php",
        {
            "spaces.php": """\
<?php
namespace {
    trait First { public function label(): string { return "1"; } }
    trait Second { public function label(): string { return "2"; } }
    class P { public function label(): string { return "p"; } }
}
namespace A { class C extends \\P { use \\First, \\Second { \\First::label insteadof \\Second; } public function call(): string { return $this->label(); } } }
namespace B { class C extends \\P { use \\First, \\Second { \\Second::label insteadof \\First; } public function call(): string { return $this->label(); } } }
""",
            "needs.php": """\
<?php
trait Needs { abstract public function label(): string; }
trait Gives { public function label(): string { return "g"; } }
class Other { public function label(): string { return "o"; } }
class P { public function label(): string { return "p"; } }
class C extends P { use Needs; public function call(): string { return $this->label(); } }
class D extends P { use Needs, Gives; public function call(): string { return $this->label(); } }
""",
        },
        "php",
    )
    assert _callees(php, "spaces.A.C.call") == {"spaces.First.label": "exact"}
    assert _callees(php, "spaces.B.C.call") == {"spaces.Second.label": "exact"}
    assert _callees(php, "needs.C.call") == {"needs.P.label": "exact"}
    assert _callees(php, "needs.D.call") == {"needs.Gives.label": "exact"}

    dart = _calls(
        tmp_path / "dart",
        {
            "pubspec.yaml": 'name: shapes\nenvironment:\n  sdk: ">=3.0.0 <4.0.0"\n',
            "lib/on.dart": """\
class A { String label() => "a"; }
class B implements A { String label() => "b"; }
mixin M on A { String inMixin() => label(); }
class C extends B with M { String call() => label(); }
""",
            "lib/again.dart": """\
mixin M { String label() => "m"; }
class P extends Object with M { String label() => "p"; }
class C extends P with M { String run() => label(); }
class D extends P { String run() => label(); }
""",
        },
        "dart",
    )
    assert _callees(dart, "lib.on.C.call") == {"lib.on.B.label": "exact"}
    assert _callees(dart, "lib.on.M.inMixin").get("lib.on.A.label") == "exact"
    for caller, callee in (
        ("lib.again.C.run", "lib.again.M.label"),
        ("lib.again.D.run", "lib.again.P.label"),
    ):
        c = _callees(dart, caller)
        assert c.get(callee) == "exact"
        assert all(r != "exact" for to, r in c.items() if to != callee)


def test_cpp_using_selections_follow_inheritance_and_preproc_blocks(
    tmp_path: Path,
) -> None:
    # Greptile P1, PR #4038: `using Mid::ping` where `Mid` inherits `A::ping`,
    # subclass inheritance of that selection, and `#ifdef`-guarded selections.
    cpp = _calls(
        tmp_path / "cpp",
        {
            "using_sel.cpp": """\
struct A { int ping() { return 1; } };
struct Mid : A {};
struct B { int ping() { return 2; } };
struct Extra { int ping() { return 3; } };
struct C : Mid, B {
  using Mid::ping;
  int run() { return ping(); }
};
struct Sub : C {
  int run() { return ping(); }
};
struct AmbigSub : C, Extra {
  int run() { return ping(); }
};
struct Cond : A, B {
#ifdef USE_B
  using B::ping;
#endif
  int run() { return ping(); }
};
"""
        },
        "cpp",
    )
    assert _callees(cpp, "using_sel.C.run") == {"using_sel.A.ping": "exact"}
    assert _callees(cpp, "using_sel.Sub.run") == {"using_sel.A.ping": "exact"}
    assert not _callees(cpp, "using_sel.AmbigSub.run")
    assert _callees(cpp, "using_sel.Cond.run") == {"using_sel.B.ping": "exact"}


def test_cpp_using_selection_preserves_competing_sibling_branch(
    tmp_path: Path,
) -> None:
    # Codex P2, PR #4038: `C : A, B { using A::ping; }`, `E : B`, `D : C, E`:
    # `C`'s using-declaration hides `B` only along `C`'s branch, leaving `D`'s
    # bare `ping()` ambiguous with `E`'s path to `B` (both instance and static).
    cpp = _calls(
        tmp_path / "cpp",
        {
            "branches.cpp": """\
struct A { int ping() { return 1; } static int sping() { return 1; } };
struct B { int ping() { return 2; } static int sping() { return 2; } };
struct C : A, B {
  using A::ping;
  using A::sping;
};
struct E : B {};
struct D : C, E {
  int run() { return ping(); }
  int srun() { return sping(); }
};
struct DResolved : C, E {
  using C::ping;
  using E::sping;
  int run() { return ping(); }
  int srun() { return sping(); }
};
"""
        },
        "cpp",
    )
    assert not _callees(cpp, "branches.D.run")
    assert not _callees(cpp, "branches.D.srun")
    assert _callees(cpp, "branches.DResolved.run") == {"branches.A.ping": "exact"}
    assert _callees(cpp, "branches.DResolved.srun") == {"branches.B.sping": "exact"}
