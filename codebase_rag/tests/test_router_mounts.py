"""A path is relative to every literal mount of its router (#3017)."""

from pathlib import Path

from codebase_rag.tests.test_route_call_endpoints import _endpoint, _run


def test_gin_echo_groups_and_chi_mounts(tmp_path: Path) -> None:
    edges = _run(
        tmp_path,
        {
            "svc.go": """
package svc
func first() {}
func second() {}
func register() {
    r := gin.Default()
    v1 := r.Group("/v1/")
    v2 := r.Group("/v2")
    v1.GET("/users", first)
    {
        v1 := v1.Group("/internal")
        v1.GET("/stats", first)
    }
    v2.GET("/users", second)
    sub := v1.Group("/team", auth)
    sub.POST("/me", handlers.Update)
    r.Group("/inline").GET("/x", first)
    r.Group(dynamic).GET("/skip", second)
    v3 := r.Group("/api/" + version)
    v3.GET("/bad", first)
}
func registerOther() {
    r := echo.New()
    v1 := r.Group("/other")
    v1.GET("/users", second)
}
func chiRoutes(r chi.Router) {
    sub := chi.NewRouter()
    sub.Get("/items", first)
    r.Mount("/api", sub)
    r.Route("/outer", func(r chi.Router) {
        r.Route("/inner", func(r chi.Router) {
            r.Get("/items/{id}", second)
        })
    })
    r.Get("/health", first)
    r.Route(dynamic, func(r chi.Router) { r.Get("/bad", first) })
}
"""
        },
        "go",
    )
    assert _endpoint(edges, ".first", "GET /v1/users")
    assert _endpoint(edges, ".second", "GET /v2/users")
    assert _endpoint(edges, ".second", "GET /other/users")
    assert {identity for _, _, identity in edges} == {
        "GET /v1/users",
        "GET /v1/internal/stats",
        "GET /v2/users",
        "GET /other/users",
        "POST /v1/team/me",
        "GET /inline/x",
        "GET /api/items",
        "GET /outer/inner/items/{id}",
        "GET /health",
    }
    assert len(edges) == 9


def test_express_late_and_multiple_mounts(tmp_path: Path) -> None:
    edges = _run(
        tmp_path,
        {
            "api.js": """
const express = require("express");
const app = express();
const api = express.Router();
const orders = express.Router();
orders.get("/:id", function read(req, res) {});
orders.route("/info").get(show).post(save);
api.use("/orders", auth, orders);
app.use("/v1", api);
app.use("/v2/", api);
const unknown = express.Router();
app.use(prefix, unknown);
unknown.get("/lost", show);
const cycle = express.Router();
cycle.use("/self", cycle);
cycle.get("/loop", show);
app.get("/health", show);
function other() {
    const orders = express.Router();
    orders.get("/separate", show);
}
"""
        },
        "javascript",
    )
    for prefix in ("/v1/orders", "/v2/orders"):
        assert _endpoint(edges, ".read", f"GET {prefix}/:id")
        assert ("Module", f"GET {prefix}/info") in {
            (label, route) for label, _, route in edges
        }
        assert ("Module", f"POST {prefix}/info") in {
            (label, route) for label, _, route in edges
        }
    assert {identity for _, _, identity in edges if "orders" not in identity} == {
        "GET /health",
        "GET /separate",
    }
    assert len(edges) == 8


def test_fastify_named_and_nested_register(tmp_path: Path) -> None:
    edges = _run(
        tmp_path,
        {
            "api.ts": """
fastify.register(routes, {prefix: '/v2'})
fastify.register(routes, {prefix: '/v3/'})
async function routes(instance: FastifyInstance) {
    instance.get('/status', function status() {})
    instance.register(async (child) => {
        child.route({ method:'POST', url:'/create', handler: () => {} })
    }, { prefix: '/jobs' })
}
const unknown = (instance) => instance.post('/bad', () => {})
fastify.register(unknown, {prefix: compute()})
fastify.register(async app => app.get('/health', () => {}))
"""
        },
        "typescript",
    )
    assert {identity for _, _, identity in edges} == {
        "GET /v2/status",
        "GET /v3/status",
        "POST /v2/jobs/create",
        "POST /v3/jobs/create",
        "GET /health",
    }


def test_pathless_middleware_and_reassigned_express_routers(tmp_path: Path) -> None:
    edges = _run(
        tmp_path,
        {
            "api.js": """
const app = express();
function auth(req, res, next) { next(); }
const publicRoutes = express.Router();
publicRoutes.get("/health", show);
app.use(auth, publicRoutes);
const privateRoutes = express.Router();
app.use((req, res, next) => next(), privateRoutes);
privateRoutes.get("/account", show);
const firstRoutes = express.Router();
const secondRoutes = express.Router();
app.use(firstRoutes, secondRoutes);
firstRoutes.get("/first", show);
secondRoutes.get("/second", show);
app.use(computed, hiddenRoutes);
const hiddenRoutes = express.Router();
hiddenRoutes.get("/hidden", show);
let router = express.Router();
router.get("/one", show);
app.use("/v1", router);
router = express.Router();
app.use("/v2", router);
router.get("/two", show);
"""
        },
        "javascript",
    )
    assert {identity for _, _, identity in edges} == {
        "GET /health",
        "GET /account",
        "GET /first",
        "GET /second",
        "GET /v1/one",
        "GET /v2/two",
    }


def test_middleware_calls_name_no_mount_path(tmp_path: Path) -> None:
    edges = _run(
        tmp_path,
        {
            "api.js": """
const app = express();
const parse = express.urlencoded({extended: true});
const inline = express.Router();
inline.get("/inline", show);
app.use(express.json(), inline);
const named = express.Router();
named.get("/named", show);
app.use(parse, cors({origin: "*"}), named);
const placed = express.Router();
placed.get("/placed", show);
app.use("/v1", express.json(), placed);
const computed = express.Router();
computed.get("/computed", show);
app.use(prefix(), computed);
"""
        },
        "javascript",
    )
    assert {identity for _, _, identity in edges} == {
        "GET /inline",
        "GET /named",
        "GET /v1/placed",
    }


def test_empty_plugin_prefix_keeps_parent_mount(tmp_path: Path) -> None:
    edges = _run(
        tmp_path,
        {
            "api.js": """
fastify.register(app => {
    app.register(router => router.get('/health', show), {prefix: ''});
    app.register(router => router.get('/unknown', show), {prefix: computed});
}, {prefix: '/v1'});
"""
        },
        "javascript",
    )
    assert {identity for _, _, identity in edges} == {"GET /v1/health"}


def test_empty_go_group_keeps_parent_mount(tmp_path: Path) -> None:
    edges = _run(
        tmp_path,
        {
            "svc.go": """
package svc
func show() {}
func register() {
    r := gin.Default()
    parent := r.Group("/v1")
    child := parent.Group("")
    child.GET("/items", show)
}
"""
        },
        "go",
    )
    assert {identity for _, _, identity in edges} == {"GET /v1/items"}
