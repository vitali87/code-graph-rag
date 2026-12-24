"""Literal PHP framework routes under the io capture group (#3224)."""

from pathlib import Path

import pytest

from codebase_rag.capture import resolve_capture
from codebase_rag.graph_dialects import DIALECT_SQLITE, get_dialect
from codebase_rag.graph_updater import GraphUpdater
from codebase_rag.parser_loader import load_parsers
from codebase_rag.services.graph_service import MemgraphIngestor
from codebase_rag.tests.test_route_call_endpoints import _run

_CONTROLLER = r"""<?php
namespace App\Http\Controllers;
class PhotoController {
    public function index() {}
    public function create() {}
    public function store() {}
    public function show() {}
    public function edit() {}
    public function update() {}
    public function destroy() {}
    public function __invoke() {}
}
"""
_IMPORTS = r"""<?php
use App\Http\Controllers\PhotoController as Photo;
use Illuminate\Support\Facades\Route;
"""


def _routes(tmp_path: Path, path: str, source: str) -> set[tuple[str, str]]:
    edges = _run(
        tmp_path,
        {
            path: source,
            "app/Media.php": _CONTROLLER,
            "app/Legacy.php": _CONTROLLER.replace(r"App\Http\Controllers", "Legacy"),
        },
        "php",
    )
    return {
        (qn.removeprefix(f"{tmp_path.name}."), endpoint) for _, qn, endpoint in edges
    }


def test_laravel_grouped_routes_and_aliases(tmp_path: Path) -> None:
    routes = _routes(
        tmp_path,
        "routes/api.php",
        _IMPORTS
        + r"""
Route::name('api.')->middleware('auth')->group(function () {
    Route::group(['prefix' => 'v2/'], function () {
        Route::get('posts/{slug}', [Photo::class, 'show'])->name('show');
        Route::prefix('/staff')->group(fn () => Route::match(['POST', 'PUT'], 'new', [Photo::class, 'store']));
    });
    Route::any('ping', Photo::class);
    Route::options('/options', 'PhotoController@index');
    Route::patch('edit', 'App\Http\Controllers\PhotoController@edit');
});
""",
    )
    assert routes == {
        ("app.Media.PhotoController.show", "GET /api/v2/posts/{slug}"),
        ("app.Media.PhotoController.store", "POST /api/v2/staff/new"),
        ("app.Media.PhotoController.store", "PUT /api/v2/staff/new"),
        ("app.Media.PhotoController.__invoke", "ANY /api/ping"),
        ("app.Media.PhotoController.index", "OPTIONS /api/options"),
        ("app.Media.PhotoController.edit", "PATCH /api/edit"),
    }


@pytest.mark.parametrize("kind", ["resource", "apiResource"])
def test_laravel_resources(tmp_path: Path, kind: str) -> None:
    routes = _routes(
        tmp_path, "routes/web.php", _IMPORTS + f"Route::{kind}('photos', Photo::class);"
    )
    expected = {
        ("index", "GET /photos"),
        ("store", "POST /photos"),
        ("show", "GET /photos/{photo}"),
        ("update", "PUT /photos/{photo}"),
        ("destroy", "DELETE /photos/{photo}"),
    }
    if kind == "resource":
        expected |= {
            ("create", "GET /photos/create"),
            ("edit", "GET /photos/{photo}/edit"),
        }
    assert routes == {
        (f"app.Media.PhotoController.{method}", path) for method, path in expected
    }


def test_laravel_closures_and_file_evidence(tmp_path: Path) -> None:
    edges = _run(
        tmp_path,
        {
            "routes/web.php": """<?php
Route::get('/', function () { return 'home'; });
Route::delete('/cache', fn () => true);
"""
        },
        "php",
    )
    assert {e for _, _, e in edges} == {"GET /", "DELETE /cache"}
    assert all(".routes.web" in qn for _, qn, _ in edges)


def test_imported_facade_outside_routes_directory(tmp_path: Path) -> None:
    routes = _routes(
        tmp_path,
        "src/register.php",
        _IMPORTS.replace("Facades\\Route;", "Facades\\Route as Router;")
        + "Router::prefix('admin')->get('photo', Photo::class);",
    )
    assert routes == {("app.Media.PhotoController.__invoke", "GET /admin/photo")}


def test_symfony_route_attributes(tmp_path: Path) -> None:
    routes = _routes(
        tmp_path,
        "app/Blog.php",
        r"""<?php
namespace App;
use Symfony\Component\Routing\Attribute\Route as Http;
#[Http('/blog')]
class Post {
    #[Http(path: '/{slug}', name: 'post', methods: ['GET', 'PUT'])]
    public function show() {}
    #[Http('/all')]
    public function all() {}
    #[Http($dynamic)]
    public function noRoute() {}
}
""",
    )
    assert routes == {
        ("app.Blog.Post.show", "GET /blog/{slug}"),
        ("app.Blog.Post.show", "PUT /blog/{slug}"),
        ("app.Blog.Post.all", "ANY /blog/all"),
    }


def test_symfony_invokable_controller_routes(tmp_path: Path) -> None:
    routes = _routes(
        tmp_path,
        "app/Health.php",
        r"""<?php
namespace App;
use Symfony\Component\Routing\Attribute\Route;
#[Route('/health')]
class HealthController {
    public function __invoke() {}
}
#[Route('/metrics', methods: ['GET', 'HEAD'])]
class MetricsController {
    public function __invoke() {}
}
#[Route('/api')]
class CombinedController {
    #[Route('/ping', methods: ['GET'])]
    public function __invoke() {}
}
#[Route('/empty')]
class EmptyController {
    public function helper() {}
}
""",
    )
    assert routes == {
        ("app.Health.HealthController.__invoke", "ANY /health"),
        ("app.Health.MetricsController.__invoke", "GET /metrics"),
        ("app.Health.MetricsController.__invoke", "HEAD /metrics"),
        ("app.Health.CombinedController.__invoke", "GET /api/ping"),
    }


def test_symfony_string_and_empty_array_methods(tmp_path: Path) -> None:
    routes = _routes(
        tmp_path,
        "app/Status.php",
        r"""<?php
namespace App;
use Symfony\Component\Routing\Attribute\Route;
class StatusController {
    #[Route('/health', methods: 'GET')]
    public function health() {}
    #[Route('/any', methods: [])]
    public function anyMethod() {}
    #[Route('/dynamic', methods: $verbs)]
    public function dynamicMethods() {}
    #[Route('/bad', methods: 'UNKNOWN')]
    public function invalidMethod() {}
}
""",
    )
    assert routes == {
        ("app.Status.StatusController.health", "GET /health"),
        ("app.Status.StatusController.anyMethod", "ANY /any"),
    }


@pytest.mark.parametrize(
    "make",
    [
        r"\Slim\Factory\AppFactory::create()",
        r"new \Slim\App()",
        r"new \Laravel\Lumen\Application()",
        r"new \Mezzio\Application()",
    ],
)
def test_app_receivers_and_scoped_groups(tmp_path: Path, make: str) -> None:
    routes = _routes(
        tmp_path,
        "public/index.php",
        _IMPORTS
        + f"$app = {make};"
        + """
$app->group('/photos', function ($group) {
    $group->get('/{id}', [Photo::class, 'show']);
});
$app->post('/new', Photo::class);
$group->get('/leak', [Photo::class, 'show']);
$app = new Client();
$app->get('/client', [Photo::class, 'index']);
""",
    )
    assert routes == {
        ("app.Media.PhotoController.show", "GET /photos/{id}"),
        ("app.Media.PhotoController.__invoke", "POST /new"),
    }


def test_no_dynamic_or_unrelated_registrations(tmp_path: Path) -> None:
    files = {
        "app/Media.php": _CONTROLLER,
        "routes/web.php": _IMPORTS
        + r"""
Route::get("/$path", [Photo::class, 'show']);
Route::get('/dynamic', $handler);
Route::get('/unknown', [Missing::class, 'show']);
Route::get('/missing', [Photo::class, 'unknown']);
Route::prefix($prefix)->get('dynamic', Photo::class);
Route::prefix($prefix)->group(fn () => Route::get('leak', Photo::class));
Route::group(['prefix' => $prefix], fn () => Route::get('other', Photo::class));
Route::resource('photos', Photo::class)->only(['show']);
""",
        "routes/fake.php": r"""<?php
use Other\Route;
Route::get('/unrelated', fn () => true);
""",
        "src/index.php": r"""<?php
$client = new Client();
$client->get('/x', fn () => true);
Route::get('y', function () {});
class Page {
    #[Route('/z')]
    public function hello() {}
}
""",
        "tests/fixture.php": _IMPORTS + "Route::get('/test', Photo::class);",
    }
    assert not _run(tmp_path, files, "php")


def test_route_edit_refreshes_unchanged_controller(tmp_path: Path) -> None:
    parsers, queries = load_parsers()
    if "php" not in parsers:
        pytest.skip("PHP parser not available")
    repo = tmp_path / "app"
    route = repo / "routes" / "web.php"
    route.parent.mkdir(parents=True)
    (repo / "Media.php").write_text(_CONTROLLER, encoding="utf-8")
    route.write_text(_IMPORTS + "Route::get('old', Photo::class);", encoding="utf-8")
    with MemgraphIngestor(
        host="unused",
        port=0,
        dialect=get_dialect(DIALECT_SQLITE),
        sqlite_path=str(tmp_path / "graph.sqlite"),
    ) as graph:
        graph.ensure_constraints()

        def updater() -> GraphUpdater:
            return GraphUpdater(
                ingestor=graph,
                repo_path=repo,
                parsers=parsers,
                queries=queries,
                capture=resolve_capture(["io"]),
            )

        def routes() -> list[str]:
            graph.flush_all()
            rows = graph.fetch_all(
                "MATCH (m:Method)-[:EXPOSES]->(e:Resource) RETURN e.qualified_name AS qn"
            )
            return [str(row["qn"]).split("::")[-1] for row in rows]

        updater().run()
        assert routes() == ["GET /old"]
        route.write_text(
            _IMPORTS + "Route::get('new', Photo::class);", encoding="utf-8"
        )
        updater().reingest(["routes/web.php"])
        assert routes() == ["GET /new"]
        route.unlink()
        updater().reingest([], deleted=["routes/web.php"])
        assert routes() == []


def test_symfony_merges_and_deduplicates_class_and_method_verbs(tmp_path: Path) -> None:
    source = r"""<?php
namespace App\Controller;
use Symfony\Component\Routing\Attribute\Route;

#[Route('/api', methods: ['GET', 'HEAD'])]
class ItemController {
    #[Route('/items', methods: ['GET', 'POST'])]
    public function handle() {}

    #[Route('/read')]
    public function read() {}
}

#[Route('/open')]
class OpenController {
    #[Route('/any')]
    public function any() {}

    #[Route('/put', methods: ['PUT'])]
    public function put() {}
}
"""
    assert _routes(tmp_path, "src/Controller.php", source) == {
        ("src.Controller.ItemController.handle", "GET /api/items"),
        ("src.Controller.ItemController.handle", "HEAD /api/items"),
        ("src.Controller.ItemController.handle", "POST /api/items"),
        ("src.Controller.ItemController.read", "GET /api/read"),
        ("src.Controller.ItemController.read", "HEAD /api/read"),
        ("src.Controller.OpenController.any", "ANY /open/any"),
        ("src.Controller.OpenController.put", "PUT /open/put"),
    }


def test_incomplete_php_refresh_preserves_controller_edges_and_marks_retry(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from codebase_rag import constants as cs
    from codebase_rag.graph_updater import CYPHER_PROJECT_MODULES

    parsers, queries = load_parsers()
    if "php" not in parsers:
        pytest.skip("php parser not installed")
    repo = tmp_path / "repo"
    (repo / "app").mkdir(parents=True)
    (repo / "routes").mkdir()
    (repo / "app/Media.php").write_text(_CONTROLLER, encoding="utf-8")
    route = repo / "routes/web.php"
    route.write_text(_IMPORTS + "Route::get('old', Photo::class);", encoding="utf-8")
    other = repo / "routes/extra.php"
    other.write_text("<?php\n", encoding="utf-8")

    with MemgraphIngestor(
        host="unused",
        port=0,
        dialect=get_dialect(DIALECT_SQLITE),
        sqlite_path=str(tmp_path / "graph.sqlite"),
    ) as graph:
        graph.ensure_constraints()

        def updater() -> GraphUpdater:
            return GraphUpdater(
                ingestor=graph,
                repo_path=repo,
                parsers=parsers,
                queries=queries,
                capture=resolve_capture(["io"]),
            )

        def routes() -> list[str]:
            graph.flush_all()
            rows = graph.fetch_all(
                "MATCH (m:Method)-[:EXPOSES]->(e:Resource) RETURN e.qualified_name AS qn"
            )
            return [str(row["qn"]).split("::")[-1] for row in rows]

        first = updater()
        first.run()
        assert routes() == ["GET /old"]

        # An unreadable PHP route file during scoped refresh must preserve
        # existing controller EXPOSES edges and owe a cleanup retry.
        u_unreadable = updater()
        cache_cls = type(u_unreadable.ast_cache)
        real_load = cache_cls.load

        def fail_route_load(self, path: Path):
            if path.resolve() == route.resolve():
                return None
            return real_load(self, path)

        with monkeypatch.context() as ctx:
            ctx.setattr(cache_cls, "load", fail_route_load)
            other.write_text("<?php\n// changed\n", encoding="utf-8")
            u_unreadable.reingest(["routes/extra.php"])
        assert routes() == ["GET /old"]
        assert (u_unreadable.state_dir / cs.EXPOSES_CLEANUP_PENDING_FILENAME).exists()

        # A failed PHP route-module discovery query when editing a controller
        # must abort BEFORE deleting the controller subtree so its EXPOSES
        # edge from an unchanged route file is never lost.
        from codebase_rag.graph_updater import ReingestAborted

        u_failed = updater()
        graph_cls = type(graph)
        real_fetch = graph_cls.fetch_all

        def fail_module_query(self, query: str, params=None):
            if query == CYPHER_PROJECT_MODULES:
                raise RuntimeError("transient query failure")
            return real_fetch(self, query, params)

        with monkeypatch.context() as ctx:
            ctx.setattr(graph_cls, "fetch_all", fail_module_query)
            (repo / "app/Media.php").write_text(
                _CONTROLLER + "\n// edited\n", encoding="utf-8"
            )
            with pytest.raises(ReingestAborted):
                u_failed.reingest(["app/Media.php"])
        assert not u_failed.reingest_mutated
        assert routes() == ["GET /old"]

        # A previously indexed PHP route path replaced by a symlink outside
        # the checkout must never be opened or leak routes during scoped refresh.
        outside = tmp_path / "outside.php"
        outside.write_text(
            _IMPORTS + "Route::get('leaked', Photo::class);", encoding="utf-8"
        )
        route.unlink()
        try:
            route.symlink_to(outside)
        except OSError:
            pytest.skip("symlinks not supported on this platform")
        u_symlink = updater()
        other.write_text("<?php\n// trigger php refresh\n", encoding="utf-8")
        u_symlink.reingest(["routes/extra.php"])
        assert "GET /leaked" not in routes()
