"""Do not discard the receiver of a PHP member or scoped call (#3011)."""

from pathlib import Path
from unittest.mock import MagicMock

import pytest

from codebase_rag import constants as cs
from codebase_rag.tests.test_incremental_deleted_dependents import (
    _index as _index_store,
)
from codebase_rag.tests.test_incremental_deleted_dependents import (
    _materialise,
    _snapshot,
)
from codebase_rag.tests.test_rename_op import _index, _write
from evals.cgr_graph import _StatefulIngestor


def _calls(tmp_path: Path, files: dict[str, str]) -> set[tuple[str, str, str]]:
    root = tmp_path / "project"
    for name, text in files.items():
        _write(root, name, text)
    return {
        (src.removeprefix("project."), dst.removeprefix("project."), p["resolution"])
        for src, rel, dst, p in _index(root, MagicMock()).edges
        if rel == "CALLS"
    }


def test_php_receiver_retains_declared_owner(tmp_path: Path) -> None:
    calls = _calls(
        tmp_path,
        {
            "app.php": """<?php
class Dispatcher { public function add() {} }
class Cache { public function find() {} }
class Repo { public function find() {} }
class Base { public function __construct() {} }
class App extends Base {
    private Dispatcher $dispatcher;
    private ?Repo $a, $repo;
    public function __construct() { parent::__construct(); }
    public function add() { $this->dispatcher->add(); }
    public function show() { $this->repo?->find(); }
    public function param(?Repo $r) { $r?->find(); }
}
"""
        },
    )
    assert calls == {
        ("app.App.__construct", "app.Base.__construct", "exact"),
        ("app.App.add", "app.Dispatcher.add", "exact"),
        ("app.App.show", "app.Repo.find", "exact"),
        ("app.App.param", "app.Repo.find", "exact"),
    }


def test_a_closure_leaves_its_calls_to_what_it_is_written_in(tmp_path: Path) -> None:
    """It has no caller pass of its own, and in a class or at the top of a
    file its calls were nobody's."""
    calls = _calls(
        tmp_path,
        {
            "app.php": """<?php
class Dispatcher { public function add($x) {} }
function rank($x) { return $x; }
class App {
    private Dispatcher $dispatcher;
    public function save($x) { return $x; }
    public function named(array $xs) {
        $each = function ($x) { $this->dispatcher->add($this->save($x)); };
    }
    public function arrow(array $xs) { return array_map(fn ($x) => rank($x), $xs); }
    public function nested(array $xs) {
        return array_map(fn ($x) => array_map(fn ($y) => $this->save($y), $x), $xs);
    }
}
function plain(array $xs) { return array_map(fn ($x) => rank($x), $xs); }
usort($xs, function ($a, $b) { return rank($a); });
"""
        },
    )
    assert calls == {
        ("app.App.named", "app.Dispatcher.add", "exact"),
        ("app.App.named", "app.App.save", "exact"),
        ("app.App.arrow", "app.rank", "exact"),
        ("app.App.nested", "app.App.save", "exact"),
        ("app.plain", "app.rank", "exact"),
        ("app", "app.rank", "exact"),
    }


def test_namespaced_static_promoted_and_interface_receivers(tmp_path: Path) -> None:
    calls = _calls(
        tmp_path,
        {
            "lib.php": r"""<?php
namespace Store;
interface Lookup { public function get(); }
class Base { public static function create() {} }
class Repo extends Base implements Lookup { public function get() {} }
""",
            "api.php": r"""<?php
namespace Site;
use Store\{Repo as Source, Lookup};
class Repo { public static function create() {} public function get() {} }
class Controller {
    public function __construct(private readonly Source $source) {}
    public function create() { Source::CREATE(); }
    public function absolute() { \Store\Repo::create(); }
    public function get() { $this->source->get(); }
    public function lookup(Lookup $value) { $value->get(); }
    public function local() { Repo::create(); }
}
""",
        },
    )
    for source, target in (
        ("create", "lib.Base.create"),
        ("absolute", "lib.Base.create"),
        ("get", "lib.Repo.get"),
        ("lookup", "lib.Lookup.get"),
        ("local", "api.Repo.create"),
    ):
        assert (f"api.Controller.{source}", target, "exact") in calls
    assert not any(src == dst for src, dst, _ in calls)


def test_unknown_receivers_do_not_assert_self_calls(tmp_path: Path) -> None:
    calls = _calls(
        tmp_path,
        {
            "service.php": r"""<?php
class First { public function run() {} }
class Second { public function run() {} }
class Service {
    private \Vendor\Missing $missing;
    public function run(First|Second $arg, First $changed, $unknown) {
        $arg->run();
        $changed = client();
        $changed->run();
        $unknown->run();
        $this->missing->run();
        \Vendor\Missing::run();
    }
    public function own() { $this->own(); }
    public function other(Service $s) { $s->own(); }
    public function local() { $f = new First(); $f->run(); }
}
"""
        },
    )
    assert ("service.Service.own", "service.Service.own", "exact") in calls
    assert ("service.Service.other", "service.Service.own", "exact") in calls
    assert ("service.Service.local", "service.First.run", "exact") in calls
    assert not any(
        src.endswith(".Service.run") and confidence == "exact"
        for src, _, confidence in calls
    )


@pytest.mark.parametrize(
    ("body", "target", "exact"),
    [
        # PR #4203 review: a named function sees nothing of what surrounds it.
        ("function inner() { $r = new Other(); $r->run(); }", "Other", True),
        ("$f = function () { $r = new Other(); $r->run(); };", "Other", True),
        (
            "$f = function () use ($r) { $r = new Other(); $r->run(); };",
            "Other",
            False,
        ),
        ("$f = function () use ($r) { $r->run(); };", "Repo", True),
        ("$f = fn() => $r->run();", "Repo", True),
        ("$f = fn() => fn(Other $r) => $r->run();", "Other", True),
    ],
)
def test_a_parameter_types_a_receiver_only_where_it_can_be_read(
    tmp_path: Path, body: str, target: str, exact: bool
) -> None:
    calls = _calls(
        tmp_path,
        {
            "app.php": f"""<?php
class Repo {{ public function run() {{}} }}
class Other {{ public function run() {{}} }}
function outer(Repo $r) {{ {body} }}
"""
        },
    )
    assert {(callee, how == "exact") for _, callee, how in calls} == {
        (f"app.{target}.run", exact)
    }


def test_a_variable_a_closure_shares_has_no_declared_type(tmp_path: Path) -> None:
    source = """<?php
class Repo { public function run() {} }
class Other { public function run() {} }
function outer(Repo $r) { $f = function () use (&$r) { $r->run(); }; }
"""
    assert not any(
        how == "exact" for _, _, how in _calls(tmp_path, {"app.php": source})
    )


_SHOP = r"""
namespace Shop;
trait Fluent {
    public function also(): static { return $this; }
    public function twin(): self { return $this; }
}
interface Store { public function save(); public function open(): self; }
class Mem implements Store {
    public function save() {}
    public function open(): Store { return $this; }
}
class Other { public function save() {} public function run() {} public function own() {} }
abstract class Base {
    protected ?Store $store = null;
    public static self $shared;
    public function getStore(): Store { return $this->store; }
    public function with(): static { return $this; }
    public static function make(): static { return new static(); }
    public function own() {}
}
class Box extends Base {
    use Fluent;
    public function run() {}
    public function next(): ?Box { return null; }
    public function loose() { return new Box(); }
    public function pdo(): \PDO {}
    public function test($unknown, self $box) { %s }
}
function make_box(): Box { return new Box(); }
"""


@pytest.mark.parametrize(
    ("body", "target"),
    [
        ("$box->run();", "Box.run"),
        ("$box->next()?->run();", "Box.run"),
        ("(new self())->run();", "Box.run"),
        ("$b = new static(); $b->run();", "Box.run"),
        ("$b = clone $box; $b->run();", "Box.run"),
        ("$this->getStore()->save();", "Store.save"),
        ("$this->store->open()->save();", "Store.save"),
        ("$this->with()->with()->run();", "Box.run"),
        # A trait's `static` and `self` are the class that uses it.
        ("$this->also()->twin()->run();", "Box.run"),
        ("self::$shared->own();", "Base.own"),
        ("static::make()->run();", "Box.run"),
        # `parent::` still runs for the class it is written in.
        ("parent::make()->run();", "Box.run"),
        ("Box::make()->run();", "Box.run"),
        ("$q = $this->next(); $q = $q->next(); $q->run();", "Box.run"),
        ("$q = null; if ($unknown) { $q = new Box(); } $q->run();", "Box.run"),
        ("($unknown ? $box : null)->run();", "Box.run"),
        ("($box ?? throw new \\Error())->run();", "Box.run"),
        ("make_box()->run();", "Box.run"),
        ("foreach ($box as $k) {} $box->run();", "Box.run"),
        ("$box::make()->run();", "Box.run"),
    ],
)
def test_a_receiver_has_the_class_its_declarations_give(
    tmp_path: Path, body: str, target: str
) -> None:
    calls = _calls(tmp_path, {"shop.php": "<?php" + _SHOP % body})
    assert ("shop.Box.test", f"shop.{target}", "exact") in calls


@pytest.mark.parametrize(
    "body",
    [
        "$unknown->run();",
        "$this->loose()->run();",
        "$q = $this->next(); $q = new Other(); $q->run();",
        # Read from `$q` before a later value disagrees with the earlier one.
        "$q = $box; $r = $q->next(); $q = new Other(); $r = $q; $r->run();",
        "($unknown ? $box : new Other())->run();",
        "($unknown ?? $box)->run();",
        "$q = $box; foreach ([] as $k => $q) {} $q->run();",
        "$box->next()->missing()->run();",
    ],
)
def test_a_receiver_without_one_known_class_asserts_no_call(
    tmp_path: Path, body: str
) -> None:
    calls = _calls(tmp_path, {"shop.php": "<?php" + _SHOP % body})
    assert not any(
        callee.endswith(".run") and resolution == "exact"
        for _, callee, resolution in calls
    )


def test_a_receiver_of_an_outside_class_calls_no_namesake(tmp_path: Path) -> None:
    body = "$this->pdo()->run(); $p = new \\PDO(); $p->run();"
    calls = _calls(tmp_path, {"shop.php": "<?php" + _SHOP % body})
    assert not any(callee.endswith(".run") for _, callee, _ in calls)


def test_a_trait_leaves_what_it_lacks_to_the_name(tmp_path: Path) -> None:
    source = """<?php
trait T {
    public function also(): static { return $this; }
    public function via() { $this->also()->own(); }
}
class C { use T; public function own() {} }
"""
    assert ("app.T.via", "app.C.own", "heuristic") in _calls(
        tmp_path, {"app.php": source}
    )


def test_a_long_chain_of_calls_keeps_its_class(tmp_path: Path) -> None:
    chain = "->next()" * 60
    calls = _calls(tmp_path, {"shop.php": "<?php" + _SHOP % f"$box{chain}->run();"})
    assert ("shop.Box.test", "shop.Box.run", "exact") in calls


def test_scripts_of_one_name_run_their_own_declarations(tmp_path: Path) -> None:
    script = """<?php
class Conf { public function read() {} }
function load(): Conf { return new Conf(); }
load()->read();
function use_it(Conf $conf) { $conf->read(); Conf::read(); }
"""
    calls = _calls(tmp_path, {"one.php": script, "two.php": script})
    for name in ("one", "two"):
        assert (name, f"{name}.load", "exact") in calls
        assert (name, f"{name}.Conf.read", "exact") in calls
        assert (f"{name}.use_it", f"{name}.Conf.read", "exact") in calls
    assert not any(src.split(".")[0] != dst.split(".")[0] for src, dst, _ in calls)


_STORES = """class One { public function save() {} public function next(): Two {} }
class Two { public function save() {} public function next(): One {} }
"""


@pytest.mark.parametrize(
    ("files", "edited"),
    [
        pytest.param(
            {
                "caller.php": "function f(A $a) { $a->p->save(); }",
                "a.php": "class A { public One $p; }",
            },
            {"a.php": "class A { public Two $p; }"},
            id="property of a parameter",
        ),
        pytest.param(
            {
                "caller.php": "class K extends B { function f() { $this->p->next()->save(); } }",
                "b.php": "class B extends A {}",
                "a.php": "class A { public $p; }",
            },
            {"a.php": "class A { public Two $p; }"},
            id="inherited property gains a type",
        ),
        pytest.param(
            {
                "caller.php": "class K extends B { function f() { $this->p->save(); } }",
                "b.php": "class B extends A {}",
            },
            {"a.php": "class A { public One $p; }"},
            id="base declared later",
        ),
        pytest.param(
            {
                "caller.php": "class K extends B { function f() { $this->p->save(); } }",
                "b.php": "class B extends A {}",
                "a.php": "class A { public One $p; }",
                "c.php": "class C { public Two $p; }",
            },
            {"b.php": "class B extends C {}"},
            id="another base",
        ),
        pytest.param(
            {
                "caller.php": "class K extends B { function f() { $this->p->save(); } }",
                "b.php": "class B extends A {}",
                "a.php": "class A { public One $p; }",
            },
            {"a.php": None},
            id="base deleted",
        ),
        pytest.param(
            {
                "caller.php": "function f(A $a) { $a->m()->save(); mk()->save(); }",
                "a.php": "class A { public function m(): One {} } function mk(): One {}",
            },
            {
                "a.php": "class A { public function m(): Two {} } function mk(): Two {}",
            },
            id="return types",
        ),
    ],
)
def test_a_sync_follows_the_types_of_other_files(
    tmp_path: Path, files: dict[str, str], edited: dict[str, str | None]
) -> None:
    def source(text: str) -> str:
        return f"<?php namespace S;\n{text}"

    root = tmp_path / "app"
    _materialise(
        root,
        {name: source(text) for name, text in files.items()}
        | {"stores.php": source(_STORES)},
    )
    store = _StatefulIngestor()
    _index_store(store, root, cs.SupportedLanguage.PHP, force=True)
    before = _snapshot(store)
    for name, text in edited.items():
        if text is None:
            (root / name).unlink()
        else:
            (root / name).write_text(source(text), encoding="utf-8")
    _index_store(store, root, cs.SupportedLanguage.PHP, force=False)
    clean = _StatefulIngestor()
    _index_store(clean, root, cs.SupportedLanguage.PHP, force=True)
    assert _snapshot(store) == _snapshot(clean)
    assert _snapshot(store) != before
