# Dart receiver typing (follow-up to PR #804): a member call on a typed
# receiver (`g.greet()` where g is a declared local, a construction-bound
# local, a parameter, or a class field) resolves through the generic
# local-type machinery once Dart supplies a variable-type map, exactly
# like Java/C#/C++/Go. Construction typing keys off the UpperCamelCase
# base identifier of `Base(...)` / `Base.named(...)` initializers.


from __future__ import annotations

from pathlib import Path
from unittest.mock import MagicMock

import pytest

from codebase_rag import constants as cs
from codebase_rag.tests.conftest import run_updater

SKIP = "dart"


APP_DART = """
class Greeter {
  String name;
  Greeter(this.name);
  Greeter.named(String n) : name = n;

  String greet() {
    return name;
  }

  String hail() {
    return name;
  }

  static Greeter create() {
    return Greeter('s');
  }
}

class Shouter {
  Shouter();

  String greet() {
    return 'LOUD';
  }

  String hail() {
    return 'LOUD';
  }
}

class Animal {
  String speak() {
    return 'a';
  }
}

class Dog extends Animal {
  Dog();

  String bark() {
    return 'b';
  }
}

class OtherSpeaker {
  String speak() {
    return 'o';
  }
}

class Registry {
  Registry();

  static String describe() {
    return 'r';
  }

  String evict() {
    return 'e';
  }
}

class Widgetry {
  Widgetry();

  static void configure() {
    return;
  }

  String render() {
    return 'w';
  }
}

class OtherRenderer {
  String render() {
    return 'o';
  }

  String evict() {
    return 'o';
  }
}

class Holder {
  Greeter buddy;
  Holder(this.buddy);

  String viaField() {
    return buddy.greet();
  }

  String viaThisField() {
    return this.buddy.hail();
  }
}

Greeter makeIt() {
  return Greeter('m');
}

String useParam(Greeter g) {
  return g.greet();
}

String useDeclared() {
  Greeter t = makeIt();
  return t.greet();
}

String useConstructed() {
  var b = Greeter('x');
  return b.greet();
}

String useNamedCtor() {
  final n = Greeter.named('y');
  return n.hail();
}

String useUntypedHelper() {
  var h = lowercaseFactory();
  return h.greet();
}

String useStaticFactory() {
  var s = Greeter.create();
  return s.greet();
}

String useInherited(Dog d) {
  return d.speak();
}

String misuseFactory() {
  var r = Registry.describe();
  return r.evict();
}

String useDeclaredWins() {
  Widgetry w = Widgetry.configure();
  return w.render();
}

String outerEnrich() {
  var r = Registry();
  void innerBind() {
    var r = Registry.describe();
    r.evict();
  }
  innerBind();
  return r.evict();
}

String outerScoped() {
  var s = Greeter('o');
  void inner() {
    var s = Shouter();
    return s.greet();
  }
  inner();
  return s.greet();
}

String useMultiDeclaration() {
  var first = Greeter('a'), second = Shouter();
  Greeter third = makeIt(), fourth = makeIt();
  return second.greet() + fourth.hail();
}

Greeter lowercaseFactory() {
  return Greeter('z');
}

String useConstructionChain() {
  return Greeter('x').greet();
}

String useFactoryChain() {
  return lowercaseFactory().hail();
}

String useInheritedConstructionChain() {
  return Dog().speak();
}
"""


@pytest.fixture
def dart_typed_project(temp_repo: Path) -> Path:
    root = temp_repo / "dtyped"
    root.mkdir()
    (root / "app.dart").write_text(APP_DART, encoding="utf-8")
    return root


def _calls(mock_ingestor: MagicMock) -> set[tuple[str, str]]:
    return {
        (str(c.args[0][2]), str(c.args[2][2]))
        for c in mock_ingestor.ensure_relationship_batch.call_args_list
        if str(c.args[1]) == cs.RelationshipType.CALLS.value
    }


def _has(edges: set[tuple[str, str]], src: str, dst: str) -> bool:
    return any(s.endswith(src) and d.endswith(dst) for s, d in edges)


def test_param_typed_receiver(dart_typed_project: Path, mock_ingestor: MagicMock):
    # Shouter.greet is a same-named decoy in every test here: bare
    # suffix-trie binding cannot disambiguate, only receiver typing can.
    run_updater(dart_typed_project, mock_ingestor, skip_if_missing=SKIP)
    calls = _calls(mock_ingestor)
    assert _has(calls, ".app.useParam", ".Greeter.greet"), sorted(calls)
    assert not _has(calls, ".app.useParam", ".Shouter.greet"), sorted(calls)


def test_declared_local_receiver(dart_typed_project: Path, mock_ingestor: MagicMock):
    run_updater(dart_typed_project, mock_ingestor, skip_if_missing=SKIP)
    calls = _calls(mock_ingestor)
    assert _has(calls, ".app.useDeclared", ".Greeter.greet"), sorted(calls)
    assert not _has(calls, ".app.useDeclared", ".Shouter.greet"), sorted(calls)


def test_construction_bound_receiver(
    dart_typed_project: Path, mock_ingestor: MagicMock
):
    run_updater(dart_typed_project, mock_ingestor, skip_if_missing=SKIP)
    calls = _calls(mock_ingestor)
    assert _has(calls, ".app.useConstructed", ".Greeter.greet"), sorted(calls)
    assert not _has(calls, ".app.useConstructed", ".Shouter.greet"), sorted(calls)
    assert _has(calls, ".app.useNamedCtor", ".Greeter.hail"), sorted(calls)
    assert not _has(calls, ".app.useNamedCtor", ".Shouter.hail"), sorted(calls)


def test_field_typed_receiver(dart_typed_project: Path, mock_ingestor: MagicMock):
    run_updater(dart_typed_project, mock_ingestor, skip_if_missing=SKIP)
    calls = _calls(mock_ingestor)
    # bare field receiver and explicit this.field receiver both hop
    # through the field's declared type
    assert _has(calls, ".Holder.viaField", ".Greeter.greet"), sorted(calls)
    assert not _has(calls, ".Holder.viaField", ".Shouter.greet"), sorted(calls)
    assert _has(calls, ".Holder.viaThisField", ".Greeter.hail"), sorted(calls)


def test_static_factory_return_types_the_local(
    dart_typed_project: Path, mock_ingestor: MagicMock
):
    run_updater(dart_typed_project, mock_ingestor, skip_if_missing=SKIP)
    calls = _calls(mock_ingestor)
    # `var s = Greeter.create()` types s from create's recorded return
    # type; the Shouter.greet decoy defeats both the suffix trie and the
    # unique-member gate, so only return typing can bind this
    assert _has(calls, ".app.useStaticFactory", ".Greeter.greet"), sorted(calls)
    assert not _has(calls, ".app.useStaticFactory", ".Shouter.greet"), sorted(calls)


def test_inherited_method_on_typed_receiver(
    dart_typed_project: Path, mock_ingestor: MagicMock
):
    run_updater(dart_typed_project, mock_ingestor, skip_if_missing=SKIP)
    calls = _calls(mock_ingestor)
    # speak() is defined on Animal, the receiver is typed Dog: lookup must
    # walk the inheritance chain; OtherSpeaker.speak is the decoy
    assert _has(calls, ".app.useInherited", ".Animal.speak"), sorted(calls)
    assert not _has(calls, ".app.useInherited", ".OtherSpeaker.speak"), sorted(calls)


def test_factory_return_chain_resolves(
    dart_typed_project: Path, mock_ingestor: MagicMock
):
    run_updater(dart_typed_project, mock_ingestor, skip_if_missing=SKIP)
    calls = _calls(mock_ingestor)
    # `lowercaseFactory().hail()` types the receiver from the factory's
    # recorded return type (Greeter), then binds hail on it
    assert _has(calls, ".app.useFactoryChain", ".Greeter.hail"), sorted(calls)
    assert not _has(calls, ".app.useFactoryChain", ".Shouter.hail"), sorted(calls)
