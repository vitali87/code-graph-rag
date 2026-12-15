# A PHP anonymous class (`new class (...) extends B implements I { ... }`) had
# no node: tree-sitter-php's `anonymous_class` was not a class type, so its
# methods were ingested as Functions named after the nearest NAMED class. The
# anonymous `handle()` took `Dispatcher.Dispatcher.handle`, pushed the real
# method to `handle@12`, and its CALLS rows pointed at Function endpoints that
# did not exist (issue #2538). The class now gets a Class node anchored under
# its enclosing callable, named `anonymous_<row>_<col>` like the PHP closures
# beside it, and its members are Methods under it.


from __future__ import annotations

from pathlib import Path
from unittest.mock import MagicMock

from codebase_rag.constants import NodeLabel, RelationshipType
from codebase_rag.dead_code import dead_code_from_graph, default_dead_code_config
from codebase_rag.tests.conftest import (
    create_and_run_updater,
    get_node_names,
    get_relationships,
)
from evals.cgr_graph import _capture

_DISPATCHER = """\
<?php
namespace App;

interface Handler { public function handle(string $req): string; }

class Dispatcher
{
    private Handler $tip;

    public function __construct(Handler $kernel) { $this->tip = $kernel; }

    public function handle(string $req): string
    {
        return $this->tip->handle($req);
    }

    public function add(string $name): void
    {
        $next = $this->tip;
        $this->tip = new class ($name, $next) implements Handler {
            public function __construct(private string $name, private Handler $next) {}

            public function handle(string $req): string
            {
                return $this->next->handle($req . $this->name);
            }
        };
    }
}
"""


_PIPELINE = """\
<?php
namespace App;

interface Stage { public function run(string $in): string; }

abstract class Base
{
    public function label(): string { return 'base'; }
}

class Pipeline
{
    public function helper(string $in): string { return $in; }

    public function build(int $n): Stage
    {
        return new class ($n) extends Base implements Stage, \\Countable {
            public function __construct(private int $n) {}

            public function run(string $in): string
            {
                return $this->helper($in);
            }

            public function helper(string $in): string { return $in; }

            public function count(): int { return $this->n; }
        };
    }

    public function plain(): object
    {
        return new class {
            public function ping(): string { return 'pong'; }
        };
    }
}
"""


_DISP = "php_anon.Dispatcher.Dispatcher"


_DISP_ANON = f"{_DISP}.add.anonymous_19_25"


_PIPE = "php_anon.Pipeline.Pipeline"


_BUILD_ANON = f"{_PIPE}.build.anonymous_16_19"


def _index(temp_repo: Path, mock_ingestor: MagicMock, **files: str) -> Path:
    project = temp_repo / "php_anon"
    project.mkdir(exist_ok=True)
    for name, body in files.items():
        (project / f"{name}.php").write_text(body, encoding="utf-8")
    create_and_run_updater(project, mock_ingestor, skip_if_missing="php")
    return project


def _edges(mock_ingestor: MagicMock, rel: RelationshipType) -> set[tuple[str, str]]:
    return {(c.args[0][2], c.args[2][2]) for c in get_relationships(mock_ingestor, rel)}


def _labelled_edges(
    mock_ingestor: MagicMock, rel: RelationshipType
) -> set[tuple[str, str, str, str]]:
    return {
        (str(c.args[0][0]), c.args[0][2], str(c.args[2][0]), c.args[2][2])
        for c in get_relationships(mock_ingestor, rel)
    }


def test_anonymous_class_gets_class_node_under_enclosing_method(
    temp_repo: Path, mock_ingestor: MagicMock
) -> None:
    _index(temp_repo, mock_ingestor, Dispatcher=_DISPATCHER)

    assert _DISP_ANON in get_node_names(mock_ingestor, NodeLabel.CLASS)
    defines = _labelled_edges(mock_ingestor, RelationshipType.DEFINES)
    assert (NodeLabel.METHOD, f"{_DISP}.add", NodeLabel.CLASS, _DISP_ANON) in defines


def test_anonymous_class_members_are_methods_of_it(
    temp_repo: Path, mock_ingestor: MagicMock
) -> None:
    _index(temp_repo, mock_ingestor, Dispatcher=_DISPATCHER)

    methods = get_node_names(mock_ingestor, NodeLabel.METHOD)
    assert {f"{_DISP_ANON}.__construct", f"{_DISP_ANON}.handle"} <= methods
    defines_method = _edges(mock_ingestor, RelationshipType.DEFINES_METHOD)
    assert (_DISP_ANON, f"{_DISP_ANON}.handle") in defines_method
    assert (_DISP_ANON, f"{_DISP_ANON}.__construct") in defines_method
    functions = get_node_names(mock_ingestor, NodeLabel.FUNCTION)
    assert not {qn for qn in functions if qn.startswith(_DISP)}, functions


def test_anonymous_class_implements_its_interface(
    temp_repo: Path, mock_ingestor: MagicMock
) -> None:
    _index(temp_repo, mock_ingestor, Dispatcher=_DISPATCHER)

    implements = _edges(mock_ingestor, RelationshipType.IMPLEMENTS)
    assert (_DISP_ANON, "php_anon.Dispatcher.Handler") in implements
    overrides = _edges(mock_ingestor, RelationshipType.OVERRIDES)
    assert (f"{_DISP_ANON}.handle", "php_anon.Dispatcher.Handler.handle") in overrides


def test_anonymous_class_with_args_extends_and_implements(
    temp_repo: Path, mock_ingestor: MagicMock
) -> None:
    _index(temp_repo, mock_ingestor, Pipeline=_PIPELINE)

    assert _BUILD_ANON in get_node_names(mock_ingestor, NodeLabel.CLASS)
    inherits = _edges(mock_ingestor, RelationshipType.INHERITS)
    implements = _edges(mock_ingestor, RelationshipType.IMPLEMENTS)
    assert (_BUILD_ANON, "php_anon.Pipeline.Base") in inherits
    assert (_BUILD_ANON, "php_anon.Pipeline.Stage") in implements
    methods = get_node_names(mock_ingestor, NodeLabel.METHOD)
    assert {
        f"{_BUILD_ANON}.__construct",
        f"{_BUILD_ANON}.run",
        f"{_BUILD_ANON}.helper",
        f"{_BUILD_ANON}.count",
    } <= methods


def test_this_call_inside_anonymous_class_resolves_to_its_own_method(
    temp_repo: Path, mock_ingestor: MagicMock
) -> None:
    _index(temp_repo, mock_ingestor, Pipeline=_PIPELINE)

    calls = _edges(mock_ingestor, RelationshipType.CALLS)
    assert (f"{_BUILD_ANON}.run", f"{_BUILD_ANON}.helper") in calls
    assert (f"{_BUILD_ANON}.run", f"{_PIPE}.helper") not in calls
    # Pipeline::helper keeps its bare name; the anonymous helper no longer
    # claims it.
    assert f"{_PIPE}.helper" in get_node_names(mock_ingestor, NodeLabel.METHOD)


_DEAD_CODE = """\
<?php
namespace App;

interface Handler { public function handle(string $req): string; }
interface Idle { public function idle(): void; }

abstract class Shape
{
    abstract public function area(): float;

    public function describe(): string { return (string) $this->area(); }
}

class Runner
{
    public function run(Handler $h): string { return $h->handle('x'); }
}

class Factory
{
    private function make(): Handler
    {
        return new class implements Handler, Idle {
            public function handle(string $req): string { return $req; }
            public function idle(): void {}
            public function extra(): void {}
        };
    }

    private function shape(): Shape
    {
        return new class extends Shape {
            public function area(): float { return 1.0; }
        };
    }
}

function show(Shape $s): string { return $s->describe(); }

$r = new Runner();
echo $r->run(null);
echo show(null);
"""


_MAKE_ANON = "php_dead.main.Factory.make.anonymous_22_19"


def _dead(tmp_path: Path, source: str) -> tuple[set[str], set[str]]:
    """The dead set, and every Method indexed, so "not dead" never passes
    for a method that was not indexed at all."""
    project = tmp_path / "php_dead"
    project.mkdir()
    (project / "main.php").write_text(source, encoding="utf-8")
    ingestor = _capture(project, "php_dead")
    dead = dead_code_from_graph(
        ingestor.nodes,
        list(ingestor.rels),
        "php_dead.",
        default_dead_code_config(False, False),
    )
    methods = {str(uid) for label, uid in ingestor.nodes if label == NodeLabel.METHOD}
    return dead, methods


def test_anonymous_override_of_live_interface_method_is_not_dead(
    tmp_path: Path,
) -> None:
    dead, methods = _dead(tmp_path, _DEAD_CODE)

    assert "php_dead.main.Factory.make" in dead, sorted(dead)
    assert f"{_MAKE_ANON}.handle" in methods - dead, sorted(dead)
