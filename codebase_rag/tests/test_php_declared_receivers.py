"""Do not discard the receiver of a PHP member or scoped call (#3011)."""

from pathlib import Path
from unittest.mock import MagicMock

import pytest

from codebase_rag.tests.test_rename_op import _index, _write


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
