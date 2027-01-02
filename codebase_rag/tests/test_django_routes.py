"""Django URLconfs and DRF routers under the io capture group (#3177)."""

import ast
from collections import Counter
from pathlib import Path

import pytest

from codebase_rag.tests.engine_modes import not_compared
from codebase_rag.tests.test_route_call_endpoints import _endpoint, _run

BLOG = {
    "settings.py": 'ROOT_URLCONF = "site_urls"',
    "site_urls.py": """from django.urls import path, include
urlpatterns = [path("blog/", include("blog.urls"))]
""",
    "blog/__init__.py": "",
    "blog/urls.py": r"""from django.urls import path, re_path
from . import views
urlpatterns = [
    path("articles/<int:year>/", views.year_archive, name="year"),
    path("articles/", views.ArticleView.as_view()),
]
urlpatterns += [re_path(r"^legacy/(?P<slug>[-\w]+)/$", views.year_archive)]
""",
    "blog/base.py": "class Base:\n    def post(self, request): pass",
    "blog/views.py": """from .base import Base
def year_archive(request, year): pass
class ArticleView(Base):
    def get(self, request): pass
    def helper(self): pass
""",
    "other.py": 'from django.urls import path\ndef other(request): pass\nurlpatterns = [path("wrong/", other)]',
    "shop/app.py": 'from flask import Flask\napp=Flask(__name__)\n@app.get("/health")\ndef health(): pass',
}


def test_root_include_converters_regex_and_bases(tmp_path: Path) -> None:
    edges = _run(tmp_path, BLOG, "python")
    assert _endpoint(edges, ".views.year_archive", "ANY /blog/articles/<int:year>/")
    assert _endpoint(edges, ".views.ArticleView.get", "GET /blog/articles/")
    assert _endpoint(edges, ".base.Base.post", "POST /blog/articles/")
    assert _endpoint(edges, ".views.year_archive", "ANY /blog/legacy/{slug}/")
    assert _endpoint(edges, ".app.health", "GET /health")
    assert len(edges) == 5


def test_inline_module_include_and_method_evidence(tmp_path: Path) -> None:
    edges = _run(
        tmp_path,
        {
            "urls.py": """from django.urls import path as route, include
import nested as api
urlpatterns = [route("v1/", include(api)),route("v2/", include(api))]
""",
            "nested.py": """from django.urls import path, include
from handlers import get_view as get, post, many, other, View
urlpatterns = [
 path("a/", get), path("b/", post), path("c/", many),
 path("x/",include([path("y/",other)])),
 path("fallback/",View.as_view()),
 path("unknown/", missing),
 path(compute(), get),
]
""",
            "handlers.py": """from django.views.decorators.http import require_GET, require_POST, require_http_methods
from rest_framework.decorators import api_view
@require_GET
def get_view(request): pass
@require_POST
def post(request): pass
@require_http_methods(["GET","POST"])
def many(request): pass
@api_view(["PATCH"])
def other(request): pass
class View:
    def dispatch(self, request): pass
""",
            "tests/test_urls.py": 'from django.urls import path\ndef test_view(request): pass\nurlpatterns=[path("forbidden",test_view)]',
        },
        "python",
    )
    for root in ("v1", "v2"):
        for name, method, path in (
            ("get_view", "GET", "a/"),
            ("post", "POST", "b/"),
            ("many", "GET", "c/"),
            ("many", "POST", "c/"),
            ("other", "PATCH", "x/y/"),
            ("View.dispatch", "ANY", "fallback/"),
            ("get_view", "GET", "<dynamic>"),
        ):
            assert _endpoint(edges, f".handlers.{name}", f"{method} /{root}/{path}")
    assert len(edges) == 14


def test_drf_standard_actions_and_decorated_extras(tmp_path: Path) -> None:
    edges = _run(
        tmp_path,
        {
            "urls.py": """from django.urls import path, include
from rest_framework.routers import DefaultRouter
from api import UserViewSet
router=DefaultRouter()
router.register(r"users", UserViewSet, basename="user")
urlpatterns=[path("api/",include(router.urls))]
""",
            "api.py": """from rest_framework.decorators import action
class Base:
    def list(self, request): pass
class UserViewSet(Base):
    def create(self,request): pass
    def retrieve(self,request,pk): pass
    def update(self,request,pk): pass
    def partial_update(self,request,pk): pass
    def destroy(self,request,pk): pass
    @action(detail=False)
    def latest(self,request): pass
    @action(detail=True, methods=["post","put"], url_path="set-password")
    def set_password(self,request,pk): pass
    def helper(self): pass
""",
        },
        "python",
    )
    for name, method, suffix in (
        ("Base.list", "GET", ""),
        ("UserViewSet.create", "POST", ""),
        ("UserViewSet.retrieve", "GET", "{pk}/"),
        ("UserViewSet.update", "PUT", "{pk}/"),
        ("UserViewSet.partial_update", "PATCH", "{pk}/"),
        ("UserViewSet.destroy", "DELETE", "{pk}/"),
        ("UserViewSet.latest", "GET", "latest/"),
        ("UserViewSet.set_password", "POST", "{pk}/set-password/"),
        ("UserViewSet.set_password", "PUT", "{pk}/set-password/"),
    ):
        assert _endpoint(edges, f".api.{name}", f"{method} /api/users/{suffix}")
    assert len(edges) == 9


@pytest.mark.parametrize("reingest", [True, False], ids=["reingest", "sync"])
def test_mount_edit_and_removal_clear_stale_routes(
    tmp_path: Path, reingest: bool
) -> None:
    from codebase_rag.capture import resolve_capture
    from codebase_rag.graph_updater import GraphUpdater
    from codebase_rag.parser_loader import load_parsers
    from codebase_rag.tests.conftest import force_mtime_after_cache
    from codebase_rag.tests.test_handoff import _embedded_graph
    from codebase_rag.tests.test_incremental_js_module_exports import _write

    repo = tmp_path / "repo"
    _write(repo, BLOG)
    parsers, queries = load_parsers()
    with _embedded_graph(tmp_path / "graph.sqlite") as sink:

        def updater() -> GraphUpdater:
            return GraphUpdater(
                ingestor=sink,
                repo_path=repo,
                parsers=parsers,
                queries=queries,
                project_name="demo",
                capture=resolve_capture(["io"]),
                skip_embeddings=True,
            )

        def endpoints() -> set[str]:
            return {
                str(r["endpoint"])
                for r in sink.fetch_all(
                    "MATCH ()-[:EXPOSES]->(e:Resource) RETURN e.name AS endpoint"
                )
            }

        updater().run(force=True)
        assert "ANY /blog/articles/<int:year>/" in endpoints()
        _write(
            repo, {"blog/views.py": BLOG["blog/views.py"].replace("def get", "def put")}
        )
        force_mtime_after_cache(repo, repo / "blog/views.py")
        if reingest:
            updater().reingest(["blog/views.py"])
        else:
            updater().run()
        assert "PUT /blog/articles/" in endpoints()
        assert "GET /blog/articles/" not in endpoints()
        for source in (
            BLOG["site_urls.py"].replace("blog/", "posts/"),
            "urlpatterns = []",
        ):
            _write(repo, {"site_urls.py": source})
            force_mtime_after_cache(repo, repo / "site_urls.py")
            if reingest:
                updater().reingest(["site_urls.py"])
            else:
                updater().run()
            assert "GET /health" in endpoints()
            assert not any("/blog/" in name for name in endpoints())
            assert ("PUT /posts/articles/" in endpoints()) == ("posts/" in source)
        assert endpoints() == {"GET /health"}


def test_cyclic_includes_and_unrelated_path_factory(tmp_path: Path) -> None:
    edges = _run(
        tmp_path,
        {
            "settings.py": 'ROOT_URLCONF = "urls"',
            "urls.py": """from django.urls import path as route, include
from rest_framework.decorators import api_view
@api_view()
def index(request): pass
def path(name, view): pass
urlpatterns = [
    route("ok/", index),
    route("cycle/", include("urls")),
    path("wrong/", index),
]
""",
        },
        "python",
    )
    assert _endpoint(edges, ".urls.index", "GET /ok/")
    assert len(edges) == 1


def test_namespaced_includes_router_no_slash_mro_action_map_and_method_names(
    tmp_path: Path,
) -> None:
    # Codex P2 & Greptile P1, PR #4123: unwrap namespaced include tuples, honor
    # router trailing_slash=False, use C3 MRO for diamond CBVs, bind literal
    # ViewSet.as_view({...}) action maps, and respect http_method_names.
    edges = _run(
        tmp_path,
        {
            "blog/views.py": """class A:
    def get(self, request): pass
    def post(self, request): pass
class B(A):
    pass
class C(A):
    def get(self, request): pass
class Diamond(B, C):
    pass
class ReadOnly(A):
    http_method_names = ["get"]
class UserViewSet:
    def list(self, request): pass
    def create(self, request): pass
    def retrieve(self, request, pk=None): pass
    def dispatch(self, request): pass
    @action(detail=True, methods=["post"])
    def activate(self, request, pk=None): pass
""",
            "blog/urls.py": """from django.urls import path
from rest_framework.routers import SimpleRouter
from .views import A, Diamond, ReadOnly, UserViewSet

router = SimpleRouter(trailing_slash=False)
router.register("items", UserViewSet)

urlpatterns = [
    path("diamond/", Diamond.as_view()),
    path("readonly/", ReadOnly.as_view()),
    path("postonly/", A.as_view(http_method_names=["post"])),
    path("manual/", UserViewSet.as_view({"get": "list", "post": "create"})),
] + router.urls
""",
            "urls.py": """from django.urls import include, path
urlpatterns = [
    path("api/", include(("blog.urls", "blog"), namespace="blog")),
]
""",
        },
        "python",
    )
    assert _endpoint(edges, ".blog.views.C.get", "GET /api/diamond/")
    assert not _endpoint(edges, ".blog.views.A.get", "GET /api/diamond/")
    assert _endpoint(edges, ".blog.views.A.post", "POST /api/diamond/")
    assert _endpoint(edges, ".blog.views.A.get", "GET /api/readonly/")
    assert not _endpoint(edges, ".blog.views.A.post", "POST /api/readonly/")
    assert _endpoint(edges, ".blog.views.A.post", "POST /api/postonly/")
    assert not _endpoint(edges, ".blog.views.A.get", "GET /api/postonly/")
    assert _endpoint(edges, ".blog.views.UserViewSet.list", "GET /api/manual/")
    assert _endpoint(edges, ".blog.views.UserViewSet.create", "POST /api/manual/")
    assert not any(src.endswith(".UserViewSet.dispatch") for _, src, _ in edges)
    assert _endpoint(edges, ".blog.views.UserViewSet.list", "GET /api/items")
    assert _endpoint(edges, ".blog.views.UserViewSet.create", "POST /api/items")
    assert _endpoint(edges, ".blog.views.UserViewSet.retrieve", "GET /api/items/{pk}")
    assert _endpoint(
        edges, ".blog.views.UserViewSet.activate", "POST /api/items/{pk}/activate"
    )
    assert not any(ep == "GET /api/items/" for _, _, ep in edges)
    assert not any(ep.startswith("GET /diamond/") for _, _, ep in edges)


def test_a_router_mounts_only_the_methods_a_viewset_allows(tmp_path: Path) -> None:
    # Codex P2, PR #4295: `http_method_names` limited `as_view` routes alone, so
    # a router still gave a read-only viewset a POST route for its `create`.
    edges = _run(
        tmp_path,
        {
            "views.py": """from rest_framework.decorators import action
class Base:
    http_method_names = ["get"]
class Limited(Base):
    def list(self, request): pass
    def create(self, request): pass
    def retrieve(self, request, pk=None): pass
    @action(detail=True, methods=["get", "post"])
    def notes(self, request, pk=None): pass
class Open(Base):
    http_method_names = ["get", "post"]
    def list(self, request): pass
    def create(self, request): pass
    def destroy(self, request, pk=None): pass
""",
            "urls.py": """from rest_framework.routers import DefaultRouter
from views import Limited, Open
router = DefaultRouter()
router.register("limited", Limited)
router.register("open", Open)
urlpatterns = router.urls
""",
        },
        "python",
    )
    routes = {(src.rsplit(".", 2)[-2], ep) for _, src, ep in edges}
    assert routes == {
        ("Limited", "GET /limited/"),
        ("Limited", "GET /limited/{pk}/"),
        ("Limited", "GET /limited/{pk}/notes/"),
        ("Open", "GET /open/"),
        ("Open", "POST /open/"),
    }


def test_scoped_view_only_reingest_preserves_all_django_routes(tmp_path: Path) -> None:
    # Codex P1 & Greptile P1, PR #4123: when a scoped reingest edits the sole
    # module owning Django endpoints (neither views.py nor router.py has
    # urlpatterns/ROOT_URLCONF), all its old EXPOSES edges were deleted before
    # _django_routes ran; URLconfs must still be rediscovered.
    from codebase_rag.capture import resolve_capture
    from codebase_rag.graph_updater import GraphUpdater
    from codebase_rag.parser_loader import load_parsers
    from codebase_rag.tests.test_handoff import _embedded_graph
    from codebase_rag.tests.test_incremental_js_module_exports import _write

    repo = tmp_path / "repo"
    _write(
        repo,
        {
            "api.py": """class ItemViewSet:
    def list(self, request):
        return 1
""",
            "router.py": """from rest_framework.routers import DefaultRouter
from api import ItemViewSet
router = DefaultRouter()
router.register("items", ItemViewSet)
""",
            "urls.py": """from django.urls import include, path
import router
urlpatterns = [path("api/", include(router.router.urls))]
""",
        },
    )
    parsers, queries = load_parsers()
    with _embedded_graph(tmp_path / "graph.sqlite") as sink:

        def updater() -> GraphUpdater:
            return GraphUpdater(
                ingestor=sink,
                repo_path=repo,
                parsers=parsers,
                queries=queries,
                project_name="demo",
                capture=resolve_capture(["io"]),
                skip_embeddings=True,
            )

        def endpoints() -> set[str]:
            return {
                str(r["endpoint"])
                for r in sink.fetch_all(
                    "MATCH ()-[:EXPOSES]->(e:Resource) RETURN e.name AS endpoint"
                )
            }

        updater().run(force=True)
        assert endpoints() == {"GET /api/items/"}

        _write(
            repo,
            {
                "api.py": """class ItemViewSet:
    def list(self, request):
        return 2
"""
            },
        )
        updater().reingest(["api.py"])
        assert endpoints() == {"GET /api/items/"}


def test_mro_diamond_lattice_deep_chain_pattern_ref_and_dynamic_matching(
    tmp_path: Path,
) -> None:
    # Greptile Security P1 & CodeRabbit QUIET, PR #4123:
    # 1. Diamond CBV lattice is memoized (linear, not exponential) and deep
    #    chains stay within _MAX_DEPTH without RecursionError.
    # 2. _included_modules follows pattern-name references so included child
    #    modules do not leak as fallback roots.
    # 3. Unresolved DYNAMIC_TARGET segments never match concrete URLs.
    from codebase_rag.parsers import django_routes
    from codebase_rag.parsers.endpoints import (
        template_mount_lead,
        url_matches_template,
        url_suffix_match_lead,
    )

    lattice = ["class L0:\n    def get(self, r): pass"]
    for i in range(1, 30):
        lattice.append(f"class A{i}(L{i - 1}): pass")
        lattice.append(f"class B{i}(L{i - 1}): pass")
        lattice.append(f"class L{i}(A{i}, B{i}): pass")
    chain = ["class C0:\n    def get(self, r): pass"]
    for i in range(1, 80):
        chain.append(f"class C{i}(C{i - 1}): pass")

    edges = _run(
        tmp_path,
        {
            "views.py": "\n".join(lattice + chain) + "\n",
            "child.py": """from django.urls import path
from views import L29, C79
urlpatterns = [path("lat/", L29.as_view()), path("deep/", C79.as_view())]
""",
            "urls.py": """from django.urls import include, path
api_patterns = [path("v1/", include("child"))]
urlpatterns = api_patterns
""",
        },
        "python",
    )
    assert _endpoint(edges, ".views.L0.get", "GET /v1/lat/")
    assert not any(ep == "GET /lat/" for _, _, ep in edges)
    assert not url_matches_template("/users/42", "/<dynamic>")
    assert not url_matches_template("/api/users/42", "/api/<dynamic>")
    assert url_suffix_match_lead("/api/users", "/<dynamic>") is None
    assert template_mount_lead("/users", "/<dynamic>/users") is None
    assert template_mount_lead("/list/", "/<dynamic>users/list/") is None

    # Exponential acyclic include fanout trips the visit budget without hanging.
    from codebase_rag.parser_loader import load_parsers

    parsers, _ = load_parsers()
    py_parser = parsers["python"]
    fanout_lines = ["from django.urls import include, path"]
    fanout_lines.append("p0 = [path('leaf/', leaf)]")
    for i in range(1, 20):
        fanout_lines.append(
            f"p{i} = [path('a/', include(p{i - 1})), path('b/', include(p{i - 1}))]"
        )
    fanout_lines.append("urlpatterns = p19")
    fanout_lines.append("def leaf(r): pass")
    root = py_parser.parse("\n".join(fanout_lines).encode("utf-8")).root_node
    found = django_routes.collect_checked({"demo.urls": root}, frozenset())
    assert found.complete is False


def test_has_django_candidate_skips_disk_parse_and_preserves_unreadable_and_flask(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Greptile P1 + CodeRabbit Major/Minor, PR #4123:
    # 1. _has_django_candidate checks in-memory cache + raw bytes without
    #    calling ast_cache.peek() / disk parsing on non-Django files.
    # 2. An unreadable known source during scoped re-ingest preserves prior
    #    Django EXPOSES edges, sets _exposes_cleanup_skipped, and marks retry.
    # 3. Removing a Django mount for a handler that also has a Flask @app.get
    #    decorator leaves the Flask EXPOSES edge intact.
    from codebase_rag.capture import resolve_capture
    from codebase_rag.graph_updater import GraphUpdater
    from codebase_rag.parser_loader import load_parsers
    from codebase_rag.tests.test_handoff import _embedded_graph
    from codebase_rag.tests.test_incremental_js_module_exports import _write

    parsers, queries = load_parsers()

    # Part 1: non-Django project must never invoke ast_cache.peek on scoped edit.
    plain = tmp_path / "plain"
    _write(plain, {"a.py": "def fa(): return 1\n", "b.py": "def fb(): return 2\n"})
    with _embedded_graph(tmp_path / "plain.sqlite") as sink:
        gu = GraphUpdater(
            ingestor=sink,
            repo_path=plain,
            parsers=parsers,
            queries=queries,
            project_name="plain",
            capture=resolve_capture(["io"]),
            skip_embeddings=True,
        )
        gu.run(force=True)
        gu2 = GraphUpdater(
            ingestor=sink,
            repo_path=plain,
            parsers=parsers,
            queries=queries,
            project_name="plain",
            capture=resolve_capture(["io"]),
            skip_embeddings=True,
        )

        def fail_peek(_self: object, _path: Path) -> object:
            raise AssertionError("ast_cache.peek must not be called")

        monkeypatch.setattr(type(gu2.ast_cache), "peek", fail_peek)
        _write(plain, {"a.py": "def fa(): return 2\n"})
        gu2.reingest(["a.py"])
        monkeypatch.undo()

    # Parts 2 & 3: unreadable source preservation + Flask/Django coexistence.
    repo = tmp_path / "mixed"
    _write(
        repo,
        {
            "app.py": """from django.views.decorators.http import require_GET
from flask import Flask
app = Flask(__name__)

@app.get("/shared")
@require_GET
def shared(request=None):
    return 1

def only_django(request):
    return 2
""",
            "urls.py": """from django.urls import path
from app import only_django, shared
urlpatterns = [path("shared", shared), path("only/", only_django)]
""",
            "other.py": "def touch(): return 1\n",
        },
    )
    with _embedded_graph(tmp_path / "mixed.sqlite") as sink:

        def mk() -> GraphUpdater:
            return GraphUpdater(
                ingestor=sink,
                repo_path=repo,
                parsers=parsers,
                queries=queries,
                project_name="mixed",
                capture=resolve_capture(["io"]),
                skip_embeddings=True,
            )

        def endpoints() -> set[str]:
            return {
                str(r["endpoint"])
                for r in sink.fetch_all(
                    "MATCH ()-[:EXPOSES]->(e:Resource) RETURN DISTINCT e.name AS endpoint"
                )
            }

        mk().run(force=True)
        assert endpoints() == {"GET /shared", "ANY /only/"}

        # Simulate temporarily unreadable urls.py during scoped re-ingest of other.py.
        gu_unreadable = mk()
        cache_cls = type(gu_unreadable.ast_cache)
        real_load = cache_cls.load
        urls_path = repo / "urls.py"

        def fail_urls(cache_self: object, path: Path) -> object:
            if path == urls_path:
                return None
            return real_load(cache_self, path)

        monkeypatch.setattr(cache_cls, "load", fail_urls)
        _write(repo, {"other.py": "def touch(): return 2\n"})
        gu_unreadable.reingest(["other.py"])
        monkeypatch.undo()
        assert gu_unreadable._exposes_cleanup_skipped is True
        assert "urls.py" in gu_unreadable._unreadable_for_retry
        assert endpoints() == {"GET /shared", "ANY /only/"}

        # Now remove Django mount for shared (where GET /shared ALSO came from Flask).
        _write(
            repo,
            {
                "urls.py": """from django.urls import path
from app import only_django
urlpatterns = [path("only/", only_django)]
""",
            },
        )
        mk().reingest(["urls.py"])
        assert endpoints() == {"GET /shared", "ANY /only/"}


def test_edited_django_view_keeps_route_when_unrelated_file_unreadable_or_incomplete(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Greptile P1 + CodeRabbit Major, PR #4123: editing one Django view deletes
    # its prior EXPOSES edge before _django_routes runs; an unrelated unreadable
    # module or incomplete visit budget must skip stale cleanup without
    # suppressing emission of the edited view's available route.
    from codebase_rag.capture import resolve_capture
    from codebase_rag.graph_updater import GraphUpdater
    from codebase_rag.parser_loader import load_parsers
    from codebase_rag.parsers import django_routes
    from codebase_rag.tests.test_handoff import _embedded_graph
    from codebase_rag.tests.test_incremental_js_module_exports import _write

    parsers, queries = load_parsers()
    repo = tmp_path / "app"
    _write(
        repo,
        {
            "views_a.py": "def alpha(request):\n    return 1\n",
            "views_b.py": "def beta(request):\n    return 2\n",
            "urls.py": (
                "from django.urls import path\n"
                "from views_a import alpha\n"
                "from views_b import beta\n"
                'urlpatterns = [path("alpha/", alpha), path("beta/", beta)]\n'
            ),
            "helper.py": "def util():\n    return 0\n",
        },
    )
    with _embedded_graph(tmp_path / "app.sqlite") as sink:

        def mk() -> GraphUpdater:
            return GraphUpdater(
                ingestor=sink,
                repo_path=repo,
                parsers=parsers,
                queries=queries,
                project_name="app",
                capture=resolve_capture(["io"]),
                skip_embeddings=True,
            )

        def exposed() -> set[tuple[str, str]]:
            return {
                (str(r["handler"]), str(r["endpoint"]))
                for r in sink.fetch_all(
                    "MATCH (h)-[:EXPOSES]->(e:Resource) "
                    "RETURN h.qualified_name AS handler, e.name AS endpoint"
                )
            }

        mk().run(force=True)
        expected = {
            ("app.views_a.alpha", "ANY /alpha/"),
            ("app.views_b.beta", "ANY /beta/"),
        }
        assert exposed() == expected

        # Case 1: edit views_a.py while unrelated helper.py is unreadable.
        gu_unreadable = mk()
        cache_cls = type(gu_unreadable.ast_cache)
        real_load = cache_cls.load
        helper_path = repo / "helper.py"

        def fail_helper(cache_self: object, path: Path) -> object:
            if path == helper_path:
                return None
            return real_load(cache_self, path)

        monkeypatch.setattr(cache_cls, "load", fail_helper)
        _write(repo, {"views_a.py": "def alpha(request):\n    return 11\n"})
        gu_unreadable.reingest(["views_a.py"])
        monkeypatch.undo()
        assert gu_unreadable._exposes_cleanup_skipped is True
        assert "helper.py" in gu_unreadable._unreadable_for_retry
        assert exposed() == expected

        # Case 2: edit views_a.py while collect_checked reports incomplete budget.
        real_collect = django_routes.collect_checked

        def incomplete_collect(
            asts: dict[str, object], packages: frozenset[str]
        ) -> django_routes.Collected:
            return real_collect(asts, packages)._replace(complete=False)

        gu_incomplete = mk()
        monkeypatch.setattr(django_routes, "collect_checked", incomplete_collect)
        _write(repo, {"views_a.py": "def alpha(request):\n    return 12\n"})
        gu_incomplete.reingest(["views_a.py"])
        monkeypatch.undo()
        assert gu_incomplete._exposes_cleanup_skipped is True
        assert exposed() == expected

        # Case 3: edit helper.py while urls.py is half written (CodeRabbit
        # Major, PR #4295). Its routes stay; the edit that finishes it scans
        # them again, so no other run owes a cleanup.
        whole = (repo / "urls.py").read_text()
        _write(repo, {"urls.py": f"{whole}urlpatterns +=\n"})
        mk().reingest(["helper.py"])
        assert exposed() == expected
        unfinished = mk()
        unfinished.reingest(["urls.py"])
        assert unfinished._exposes_cleanup_skipped is False
        assert exposed() == expected
        _write(repo, {"urls.py": whole.replace('path("beta/", beta)', "")})
        mk().reingest(["urls.py"])
        assert exposed() == {("app.views_a.alpha", "ANY /alpha/")}


def test_single_file_run_with_incomplete_inventory_preserves_django_routes(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # CodeRabbit Major, PR #4123: on a fresh single-file run (only=None) where
    # the graph's Python module inventory query fails, _django_routes must keep
    # existing Django EXPOSES edges and set _exposes_cleanup_skipped instead of
    # deleting routes from unchanged modules.
    from codebase_rag.capture import resolve_capture
    from codebase_rag.graph_updater import GraphUpdater
    from codebase_rag.parser_loader import load_parsers
    from codebase_rag.tests.test_handoff import _embedded_graph
    from codebase_rag.tests.test_incremental_js_module_exports import _write

    parsers, queries = load_parsers()
    repo = tmp_path / "app"
    _write(
        repo,
        {
            "views.py": "def alpha(request):\n    return 1\n",
            "urls.py": (
                "from django.urls import path\n"
                "from views import alpha\n"
                'urlpatterns = [path("alpha/", alpha)]\n'
            ),
            "helper.py": "def util():\n    return 0\n",
        },
    )
    with _embedded_graph(tmp_path / "app.sqlite") as sink:

        def mk(target: Path) -> GraphUpdater:
            return GraphUpdater(
                ingestor=sink,
                repo_path=target,
                parsers=parsers,
                queries=queries,
                project_name="app",
                capture=resolve_capture(["io"]),
                skip_embeddings=True,
            )

        def exposed() -> set[tuple[str, str]]:
            return {
                (str(r["handler"]), str(r["endpoint"]))
                for r in sink.fetch_all(
                    "MATCH (h)-[:EXPOSES]->(e:Resource) "
                    "RETURN h.qualified_name AS handler, e.name AS endpoint"
                )
            }

        mk(repo).run(force=True)
        expected = {("app.views.alpha", "ANY /alpha/")}
        assert exposed() == expected

        _write(repo, {"helper.py": "def util():\n    return 1\n"})
        gu_single = mk(repo / "helper.py")

        def incomplete_inventory() -> tuple[dict[str, Path], bool]:
            return (
                dict(gu_single.factory.definition_processor.module_qn_to_file_path),
                False,
            )

        monkeypatch.setattr(
            gu_single, "_python_module_files_checked", incomplete_inventory
        )
        gu_single.run()

        assert gu_single._exposes_cleanup_skipped is True
        assert exposed() == expected


def test_path_present_on_disk_treats_permission_denied_as_present(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import errno
    import os

    from codebase_rag.graph_updater import GraphUpdater

    missing = tmp_path / "missing.py"
    assert GraphUpdater._path_present_on_disk(missing) is False

    inaccessible = tmp_path / "locked" / "urls.py"

    def deny_lstat(_path: Path) -> os.stat_result:
        raise PermissionError(errno.EACCES, "Permission denied", str(_path))

    monkeypatch.setattr(os, "lstat", deny_lstat)
    assert GraphUpdater._path_present_on_disk(inaccessible) is True


@not_compared()
def test_a_deep_diamond_reads_each_class_once(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Two levels a class: 40 diamonds pass the depth limit, and what a cut
    # walk finds is never stored for good, so each diamond doubled the work.
    from codebase_rag.parsers import django_routes

    lattice = ["class L0:\n    def get(self, r): pass"]
    for i in range(1, 41):
        lattice.append(f"class A{i}(L{i - 1}): pass")
        lattice.append(f"class B{i}(L{i - 1}): pass")
        lattice.append(f"class L{i}(A{i}, B{i}): pass")
    lattice.append("class Top(L40):\n    def post(self, r): pass")
    lattice.append("def health(request): pass")
    reads: list[str] = []
    direct_bases = django_routes._Registry._direct_bases

    def counted(
        self: django_routes._Registry, owner: django_routes._Module, view: ast.ClassDef
    ) -> list[tuple[django_routes._Module, ast.ClassDef]]:
        reads.append(view.name)
        assert len(reads) < 1000
        return direct_bases(self, owner, view)

    monkeypatch.setattr(django_routes._Registry, "_direct_bases", counted)
    edges = _run(
        tmp_path,
        {
            "views.py": "\n".join(lattice) + "\n",
            "urls.py": """from django.urls import path
from views import Top, health
urlpatterns = [path("top/", Top.as_view()), path("health/", health)]
""",
        },
        "python",
    )
    assert _endpoint(edges, ".views.Top.post", "POST /top/")
    assert _endpoint(edges, ".views.health", "ANY /health/")
    assert max(Counter(reads).values()) == 1
