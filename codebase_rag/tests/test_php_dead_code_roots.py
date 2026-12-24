# `cgr dead-code` on PHP reported 1,620 of flysystem's 1,647 functions and
# methods (issue #2472), for two reasons the other languages don't share:
# - PHP never set `is_exported`, so a `public` method or a top-level function
#   was not an API root the way `public` in C#/Java and `export` in TS are;
# - PHPUnit tests were recognised only under a `tests/` path, so a test class
#   kept beside the code (`src/**/XxxTest.php`, flysystem's
#   `src/AdapterTestUtilities/*TestCase.php`, Symfony's `Tests/`) was
#   reported as unreachable production code.
# Each test indexes a small project end to end and reads the dead set from
# the same node properties the `CYPHER_DEAD_CODE_NODES` fetch returns.


from __future__ import annotations

from pathlib import Path

from codebase_rag import constants as cs
from codebase_rag.dead_code import (
    _node_props,
    dead_code_from_graph,
    default_dead_code_config,
)
from evals.cgr_graph import _capture, _CapturingIngestor

_PROJECT = "phpdc"


_LIB = r"""<?php
namespace App;

class Lib
{
    public function __construct() {}
    public function publicApi(): int { return $this->internal(); }
    private function internal(): int { return 1; }
    function implicitlyPublic(): int { return 2; }
    protected function hook(): int { return $this->forHook(); }
    private function forHook(): int { return 3; }
    private function unused(): int { return 4; }
}

final class Sealed
{
    public function run(): int { return 1; }
    private function neverCalled(): int { return 2; }
    PRIVATE function shoutedPrivate(): int { return 3; }
}

interface Port { public function send(): void; }

trait Greets { protected function greet(): string { return 'hi'; } }

function helper(): int { return 1; }

if (!function_exists('App\polyfill')) {
    function polyfill(): int { return 2; }
}
"""


_LIB_TEST = r"""<?php
namespace App;

use PHPUnit\Framework\TestCase;
use PHPUnit\Framework\Attributes\Test;

class LibTest extends TestCase
{
    public function testPrefixed(): void { $this->helper(); }

    /** @test */
    public function annotated(): void { $this->helper(); }

    #[Test]
    public function attributed(): void { $this->helper(); }

    private function helper(): void {}

    private function leftoverFixture(): void {}
}
"""


def _index(tmp_path: Path, files: dict[str, str]) -> _CapturingIngestor:
    project = tmp_path / _PROJECT
    for rel, source in files.items():
        path = project / rel
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(source, encoding="utf-8")
    return _capture(project, _PROJECT)


def _dead(
    ingestor: _CapturingIngestor, include_tests: bool, include_classes: bool = False
) -> set[str]:
    # Only what the dead-code fetch returns reaches the engine in
    # production, so a rule keyed on any other property would pass here and
    # do nothing against Memgraph.
    nodes = {key: _node_props(props) for key, props in ingestor.nodes.items()}
    return dead_code_from_graph(
        nodes,
        list(ingestor.rels),
        f"{_PROJECT}.",
        default_dead_code_config(include_tests, include_classes),
    )


def _defined(ingestor: _CapturingIngestor, prefix: str) -> set[str]:
    # Every Function/Method under `prefix`, so "not dead" never passes for a
    # symbol that was not indexed at all.
    labels = {cs.NodeLabel.FUNCTION.value, cs.NodeLabel.METHOD.value}
    found = {
        str(uid)
        for label, uid in ingestor.nodes
        if label in labels and str(uid).startswith(prefix)
    }
    assert found, f"nothing indexed under {prefix!r}"
    return found


def _exported(ingestor: _CapturingIngestor, qn: str) -> bool:
    matches = [
        props
        for (label, uid), props in ingestor.nodes.items()
        if str(uid) == qn
        and label in (cs.NodeLabel.FUNCTION.value, cs.NodeLabel.METHOD.value)
    ]
    assert matches, f"{qn} not indexed"
    return matches[0].get(cs.KEY_IS_EXPORTED) is True


_LIB_QN = f"{_PROJECT}.src.Lib"


def test_implicit_public_protected_and_constructor_are_api_roots(
    tmp_path: Path,
) -> None:
    ingestor = _index(tmp_path, {"src/Lib.php": _LIB})
    dead = _dead(ingestor, include_tests=True)

    # PHP members without a visibility keyword are public; `protected` is
    # the inheritance surface a subclass outside the repo calls, as it is
    # for Java and TS.
    for member in ("__construct", "implicitlyPublic", "hook", "forHook"):
        assert f"{_LIB_QN}.Lib.{member}" not in dead, (member, sorted(dead))
    assert f"{_LIB_QN}.Sealed.run" not in dead, sorted(dead)
    assert f"{_LIB_QN}.Port.send" not in dead, sorted(dead)
    assert f"{_LIB_QN}.Greets.greet" not in dead, sorted(dead)


def test_top_level_and_conditionally_declared_functions_are_api_roots(
    tmp_path: Path,
) -> None:
    ingestor = _index(tmp_path, {"src/Lib.php": _LIB})
    dead = _dead(ingestor, include_tests=True)

    # A PHP function is global wherever its file is loaded, including the
    # `if (!function_exists(...))` polyfill shape.
    assert f"{_LIB_QN}.helper" not in dead, sorted(dead)
    assert f"{_LIB_QN}.polyfill" not in dead, sorted(dead)


def test_private_members_without_callers_are_still_reported(tmp_path: Path) -> None:
    ingestor = _index(tmp_path, {"src/Lib.php": _LIB})
    dead = _dead(ingestor, include_tests=True)

    assert f"{_LIB_QN}.Lib.unused" in dead, sorted(dead)
    # `final` hides nothing: a private method is not API on any class.
    assert f"{_LIB_QN}.Sealed.neverCalled" in dead, sorted(dead)
    # PHP keywords are case-insensitive.
    assert f"{_LIB_QN}.Sealed.shoutedPrivate" in dead, sorted(dead)
    assert not _exported(ingestor, f"{_LIB_QN}.Lib.internal")


def test_closures_nested_functions_and_anonymous_class_members_are_not_api(
    tmp_path: Path,
) -> None:
    source = r"""<?php
namespace App;

function outer(): void {
    function inner(): void {}
    $f = function () { return 1; };
    $g = fn() => 2;
}

$obj = new class {
    public function anonPub(): void {}
};
"""
    ingestor = _index(tmp_path, {"src/scopes.php": source})
    qn = f"{_PROJECT}.src.scopes"
    callables = _defined(ingestor, f"{qn}.")

    assert _exported(ingestor, f"{qn}.outer")
    # Reached only by running its enclosing scope, or by a value that
    # escapes it: the graph's own edges decide, not a root.
    assert not _exported(ingestor, f"{qn}.inner")
    closures = {c for c in callables if c.startswith(f"{qn}.outer.")}
    assert len(closures) == 2, sorted(callables)
    for closure in closures:
        assert not _exported(ingestor, closure), closure
    anon_members = {c for c in callables if c.endswith(".anonPub")}
    assert len(anon_members) == 1, sorted(callables)
    (anon_pub,) = anon_members
    assert not _exported(ingestor, anon_pub)

    dead = _dead(ingestor, include_tests=True)
    assert f"{qn}.inner" in dead, sorted(dead)
    assert anon_pub in dead, sorted(dead)


def test_named_classes_are_api_roots_and_anonymous_ones_are_not(
    tmp_path: Path,
) -> None:
    source = r"""<?php
namespace App;

class Shown {}
final class Sealed {}
trait Mixin {}
$o = new class {};
"""
    ingestor = _index(tmp_path, {"src/types.php": source})
    qn = f"{_PROJECT}.src.types"
    classes = {
        str(uid): props
        for (label, uid), props in ingestor.nodes.items()
        if label == cs.NodeLabel.CLASS.value and str(uid).startswith(f"{qn}.")
    }
    anonymous = [c for c in classes if c.rsplit(".", 1)[-1].startswith("anonymous_")]
    assert len(anonymous) == 1, sorted(classes)
    assert classes[anonymous[0]].get(cs.KEY_IS_EXPORTED) is not True

    dead = _dead(ingestor, include_tests=True, include_classes=True)
    for name in ("Shown", "Sealed", "Mixin"):
        assert f"{qn}.{name}" in classes, sorted(classes)
        assert f"{qn}.{name}" not in dead, (name, sorted(dead))


_NESTED = r"""<?php
namespace App;

class Host
{
    private function build(): object
    {
        class Inner { public function m(): int { return 1; } }
        return new Inner();
    }
}
"""


def test_class_built_by_a_live_callable_is_revived_through_it(tmp_path: Path) -> None:
    # Not a root of its own, but a class its live builder declares escapes
    # it (the factory-class rule), so its methods stay live.
    source = _NESTED.replace(
        "    private function build",
        "    public function run(): object { return $this->build(); }\n\n"
        "    private function build",
    )
    ingestor = _index(tmp_path, {"src/nested.php": source})
    qn = f"{_PROJECT}.src.nested"
    inner_qn = f"{qn}.Host.Inner"
    dead = _dead(ingestor, include_tests=True, include_classes=True)

    assert not {f"{qn}.Host.build", inner_qn, f"{inner_qn}.m"} & dead, sorted(dead)


def test_class_outside_any_namespace_records_none(tmp_path: Path) -> None:
    ingestor = _index(tmp_path, {"src/plain.php": "<?php\nclass Plain {}\n"})
    plain = ingestor.nodes[(cs.NodeLabel.CLASS.value, f"{_PROJECT}.src.plain.Plain")]

    assert cs.KEY_NAMESPACE not in plain


def test_production_code_beside_tests_is_still_analysed(tmp_path: Path) -> None:
    # The test class rule covers the test class only: the production class
    # in the next file keeps its own verdicts.
    ingestor = _index(tmp_path, {"src/Lib.php": _LIB, "src/LibTest.php": _LIB_TEST})
    dead = _dead(ingestor, include_tests=True)

    assert f"{_LIB_QN}.Lib.unused" in dead, sorted(dead)
    assert f"{_LIB_QN}.Sealed.neverCalled" in dead, sorted(dead)
