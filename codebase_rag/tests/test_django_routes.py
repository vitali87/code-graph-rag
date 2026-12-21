"""Django URLconfs and DRF routers under the io capture group (#3177)."""

from pathlib import Path

import pytest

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
