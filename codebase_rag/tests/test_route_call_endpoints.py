"""Call-registered routes must become ENDPOINT resources (issue #886)."""

from __future__ import annotations

from pathlib import Path
from unittest.mock import MagicMock

import pytest

from codebase_rag import constants as cs
from codebase_rag.capture import resolve_capture
from codebase_rag.graph_updater import GraphUpdater
from codebase_rag.parser_loader import load_parsers
from codebase_rag.parsers.endpoint_prefixes import (
    CYPHER_PROJECT_PY_MODULES,
    CYPHER_PROJECT_ROUTE_HANDLERS,
)
from codebase_rag.parsers.endpoints import (
    _has_literal_segment,
    link_endpoints,
    url_matches_template,
)

_CAPTURE_IO = resolve_capture([cs.CaptureGroup.IO.value])
EXPOSES = cs.RelationshipType.EXPOSES.value


def _run(
    tmp_path: Path, files: dict[str, str], language: str
) -> set[tuple[str, str, str]]:
    parsers, queries = load_parsers()
    if language not in parsers:
        pytest.skip(f"{language} parser not available")
    for rel, content in files.items():
        p = tmp_path / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(content, encoding="utf-8")
    mock = MagicMock()
    GraphUpdater(
        ingestor=mock,
        repo_path=tmp_path,
        parsers=parsers,
        queries=queries,
        capture=_CAPTURE_IO,
    ).run()
    return {
        (str(c.args[0][0]), c.args[0][2], c.args[2][2].split("::")[-1])
        for c in mock.ensure_relationship_batch.call_args_list
        if str(c.args[1]) == EXPOSES
    }


def _endpoint(
    edges: set[tuple[str, str, str]], source_suffix: str, identity: str
) -> bool:
    return any(qn.endswith(source_suffix) and e == identity for _label, qn, e in edges)


def test_express_routes_and_non_route_controls(tmp_path: Path) -> None:
    files = {
        "server.js": (
            "const express = require('express')\nconst app = express()\n"
            "function getProduct(req, res) { res.json({}) }\n"
            "function createOrder(req, res) { res.json({}) }\n"
            "app.get('/gateway/products/:id', getProduct)\n"
            "app.post('/gateway/orders', createOrder)\n"
            "app.listen(3000)\n"
        ),
        "routes.js": (
            "const express = require('express')\nconst app = express()\n"
            "function list(req, res) { res.json([]) }\n"
            "function create(req, res) { res.json({}) }\n"
            "app.route('/todos').get(list).post(create)\n"
        ),
        "anon.js": (
            "const express = require('express')\nconst app = express()\n\n"
            "app.get('/health', (req, res) => res.json({ok: true}))\n"
            "app.get(`/ready`, (req, res) => res.json({ok: true}))\n"
        ),
        "neg.js": (
            "const apiClient = require('./api')\nconst request = require('superagent')\n"
            "const express = require('express')\nconst app = express()\n"
            "const cache = new Map()\nconst options = {timeout: 5}\n"
            "function mw(req, res, next) { next() }\n"
            "apiClient.get('/users', options)\nrequest.get('/users')\n"
            "app.use(mw)\nfunction peek(id) { return cache.get(id) }\n"
        ),
    }
    edges = _run(tmp_path, files, "javascript")
    assert _endpoint(edges, "server.getProduct", "GET /gateway/products/:id"), edges
    assert _endpoint(edges, "server.createOrder", "POST /gateway/orders"), edges
    assert _endpoint(edges, "routes.list", "GET /todos"), edges
    assert _endpoint(edges, "routes.create", "POST /todos"), edges
    assert (
        cs.NodeLabel.FUNCTION.value,
        f"{tmp_path.name}.anon.anonymous_3_19",
        "GET /health",
    ) in edges
    assert _endpoint(edges, "anon.anonymous_4_18", "GET /ready"), edges
    assert not any(".neg" in qn for _, qn, _ in edges), edges


def test_go_routes_std_echo_gin_chi_and_controls(tmp_path: Path) -> None:
    files = {
        "std/main.go": (
            'package std\n\nimport "net/http"\n\n'
            "func handleInv(w http.ResponseWriter, r *http.Request) {}\n"
            "func getProd(w http.ResponseWriter, r *http.Request) {}\n"
            "func handleHealth(w http.ResponseWriter, r *http.Request) {}\n"
            "func main() {\n"
            '\thttp.HandleFunc("/inventory", handleInv)\n'
            '\thttp.HandleFunc("GET /products/{id}", getProd)\n'
            "\thttp.HandleFunc(`/health`, handleHealth)\n"
            "}\n"
        ),
        "echo/main.go": (
            'package echop\n\nimport "github.com/labstack/echo/v4"\n\n'
            "func main() {\n\te := echo.New()\n"
            '\te.GET("/version", func(c echo.Context) error { return nil })\n'
            '\te.POST("/login", getLoginHandler())\n}\n'
            "func getLoginHandler() echo.HandlerFunc { return nil }\n"
        ),
        "gin/main.go": (
            'package ginp\n\nimport "github.com/gin-gonic/gin"\n\n'
            "func getUser(c *gin.Context) {}\n"
            'func main() { r := gin.Default(); r.GET("/users/:id", getUser) }\n'
        ),
        "chi/main.go": (
            'package chip\n\nimport "github.com/go-chi/chi/v5"\n\n'
            "func listArticles(w http.ResponseWriter, r *http.Request) {}\n"
            'func main() { r := chi.NewRouter(); r.Get("/articles", listArticles) }\n'
        ),
        "neg/main.go": (
            'package neg\n\nimport "strings"\n\n'
            "func main() {\n\tclient := NewClient()\n"
            '\tclient.GET("/users")\n\tregistry.Handle("/key", value)\n'
            '\t_ = strings.Split("/a/b", "/")\n}\n'
        ),
    }
    edges = _run(tmp_path, files, "go")
    assert _endpoint(edges, "std.main.handleInv", "ANY /inventory"), edges
    assert _endpoint(edges, "std.main.getProd", "GET /products/{id}"), edges
    assert _endpoint(edges, "std.main.handleHealth", "ANY /health"), edges
    assert _endpoint(edges, "echo.main.main", "GET /version"), edges
    assert _endpoint(edges, "echo.main.main", "POST /login"), edges
    assert _endpoint(edges, "gin.main.getUser", "GET /users/:id"), edges
    assert _endpoint(edges, "chi.main.listArticles", "GET /articles"), edges
    assert not any(".neg." in qn for _, qn, _ in edges), edges


def test_route_template_colon_params_and_any_method() -> None:
    assert (
        url_matches_template(
            "http://svc:3000/gateway/products/7", "/gateway/products/:id"
        )
        is True
    )
    assert (
        url_matches_template(
            "http://svc:3000/gateway/products", "/gateway/products/:id"
        )
        is False
    )
    assert url_matches_template("http://svc:9000/users/42", "/users/:id") is True
    assert not _has_literal_segment("/:id")
    assert _has_literal_segment("/users/:id")

    ingestor = MagicMock()
    ingestor.fetch_all.return_value = [
        {
            "qualified_name": "resource::NETWORK::http://svc:9000/inventory/reserve",
            "name": "http://svc:9000/inventory/reserve",
            "kind": "NETWORK",
            "directions": ["WRITES_TO"],
        },
        {
            "qualified_name": "resource::ENDPOINT::inv__1a2::ANY /inventory/reserve",
            "name": "ANY /inventory/reserve",
            "kind": "ENDPOINT",
            "project": "inv__1a2",
        },
    ]
    assert link_endpoints(ingestor) == 1


def test_stale_route_cleanup_for_module_without_routes(tmp_path: Path) -> None:
    parsers, queries = load_parsers()
    (tmp_path / "server.js").write_text(
        "const express = require('express')\nconst app = express()\n", encoding="utf-8"
    )

    class _QueryableIngestor:
        def __init__(self) -> None:
            self.ensure_node_batch = MagicMock()
            self.ensure_relationship_batch = MagicMock()
            self.flush_all = MagicMock()
            self.fetch_all = MagicMock(return_value=[])
            self.execute_write = MagicMock()

    mock = _QueryableIngestor()
    GraphUpdater(
        ingestor=mock,
        repo_path=tmp_path,
        parsers=parsers,
        queries=queries,
        capture=_CAPTURE_IO,
    ).run()
    module_qn = f"{tmp_path.name}.server"
    cleanups = [
        c
        for c in mock.execute_write.call_args_list
        if c.args and "EXPOSES" in c.args[0] and len(c.args) > 1
    ]
    assert any(module_qn in (c.args[1].get("module_qns") or []) for c in cleanups), (
        cleanups
    )


def test_go_generated_routes_positive(tmp_path: Path) -> None:
    files = {
        "chi/gen.go": (
            'package chi\n\nimport "github.com/go-chi/chi/v5"\n\n'
            'const BaseURL = "/api/v1"\n'
            "type ServerInterfaceWrapper struct { Handler ServerInterface }\n"
            "func (siw *ServerInterfaceWrapper) GetMe(w ResponseWriter, r *Request) {}\n"
            "func (siw *ServerInterfaceWrapper) PostLogout(w ResponseWriter, r *Request) {}\n"
            "func HandlerFromMux(si ServerInterface, router chi.Router) {\n"
            "\twrapper := ServerInterfaceWrapper{Handler: si}\n"
            '\trouter.Get(BaseURL+"/me", wrapper.GetMe)\n'
            '\trouter.Post(BaseURL+"/logout", wrapper.PostLogout)\n}\n'
        ),
        "blk/routes.go": (
            'package blk\n\nconst (\n\tprefix = "/internal"\n)\n'
            "type healthWrapper struct{}\n"
            "func (h healthWrapper) Health(w ResponseWriter, r *Request) {}\n"
            "var modWrapper = healthWrapper{}\n"
            "func mount(router Router) {\n\tw := healthWrapper{}\n"
            '\trouter.Get(prefix+"/health", w.Health)\n'
            '\trouter.Get(prefix+"/mod", modWrapper.Health)\n}\n'
        ),
        "fiber/gen.go": (
            'package fiberp\n\nimport "github.com/gofiber/fiber/v2"\n\n'
            "type FiberServerOptions struct { BaseURL string }\n"
            "type ServerInterfaceWrapper struct { Handler ServerInterface }\n"
            "func (siw *ServerInterfaceWrapper) CreateThing(c *fiber.Ctx) error { return nil }\n"
            "func (siw *ServerInterfaceWrapper) GetThing(c *fiber.Ctx) error { return nil }\n"
            "func RegisterHandlersWithOptions(router fiber.Router, si ServerInterface, options FiberServerOptions) {\n"
            "\twrapper := ServerInterfaceWrapper{Handler: si}\n"
            '\trouter.Post(options.BaseURL+"/v2/things", wrapper.CreateThing)\n'
            '\trouter.Get(options.BaseURL+"/v2/things/:id", wrapper.GetThing)\n}\n'
        ),
        "ctx/routes.go": (
            'package ctxp\n\nconst base = "/api"\n'
            "type ServerInterfaceWrapper struct{}\n"
            "func (w *ServerInterfaceWrapper) GetMe(ctx echo.Context) error { return nil }\n"
            'func register(router Router) { wrapper := ServerInterfaceWrapper{}; router.Get(base+"/me", wrapper.GetMe) }\n'
        ),
    }
    edges = _run(tmp_path, files, "go")
    assert _endpoint(edges, "chi.gen.HandlerFromMux", "GET /api/v1/me"), edges
    assert _endpoint(edges, "chi.gen.HandlerFromMux", "POST /api/v1/logout"), edges
    assert _endpoint(edges, "blk.routes.mount", "GET /internal/health"), edges
    assert _endpoint(edges, "blk.routes.mount", "GET /internal/mod"), edges
    assert _endpoint(
        edges, "fiber.gen.RegisterHandlersWithOptions", "POST /**/v2/things"
    ), edges
    assert _endpoint(
        edges, "fiber.gen.RegisterHandlersWithOptions", "GET /**/v2/things/:id"
    ), edges
    assert _endpoint(edges, "ctx.routes.register", "GET /api/me"), edges


def test_go_generated_routes_negative_controls(tmp_path: Path) -> None:
    files = {
        "cb1.go": (
            "package p1\ntype Options struct { BaseURL string }\nfunc assertBody(resp *Response) {}\n"
            'func check(c HTTPClient, o Options) { c.Get(o.BaseURL+"/v2/things", assertBody) }\n'
        ),
        "cb2.go": (
            "package p2\ntype Options struct { BaseURL string }\n"
            'func check(c HTTPClient, o Options) { c.Get(o.BaseURL+"/v2/things", func(b []byte) {}) }\n'
        ),
        "loc.go": (
            "package p3\nfunc getThings(c Ctx) error { return nil }\n"
            'func mount(r Router) { base := "/api/v1"; r.Get(base+"/things", getThings) }\n'
        ),
        "unrooted.go": (
            'package p4\nimport "net/http"\ntype Opts struct { Prefix string }\n'
            "func h(w http.ResponseWriter, r *http.Request) {}\n"
            'func mount(mux *http.ServeMux, o Opts) { mux.Handle(o.Prefix+"GET /things", h) }\n'
        ),
        "rel.go": (
            "package p5\ntype Opts struct { BaseURL string }\ntype wrap struct{}\n"
            "func (w wrap) Thing(c Ctx) error { return nil }\n"
            'func mount(r Router, o Opts) { w := wrap{}; r.Get(o.BaseURL+"things", w.Thing) }\n'
        ),
        "nohandler.go": 'package p6\nconst baseURL = "/api/v1"\nfunc f(c HTTPClient) { c.Get(baseURL + "/me") }\n',
        "otherfn_local.go": (
            'package p7\nfunc other() { prefix := "/wrong"; _ = prefix }\n'
            'func mount(r Router) { r.Get(prefix+"/health", wrapper.Health) }\n'
        ),
        "plain_sel.go": 'package p8\nfunc f(c HTTPClient, o Options) { c.Get("/users", o.Header) }\n',
        "param_sel.go": (
            'package p9\nconst baseURL = "/api/v1"\n'
            'func f(c HTTPClient, o Options) { c.Get(baseURL + "/me", o.Header) }\n'
        ),
        "bare_const.go": (
            'package p10\nconst baseURL = "/users"\n'
            "func f(c HTTPClient, o Options) { c.Get(baseURL, o.Header) }\n"
        ),
        "opt_field.go": (
            'package p11\nconst baseURL = "/api/v1"\ntype Options struct{}\n'
            'func f(c HTTPClient) { opts := Options{}; c.Get(baseURL + "/me", opts.Header) }\n'
        ),
        "opt_nonhandler.go": (
            'package p12\nconst baseURL = "/api/v1"\ntype Options struct{}\n'
            'func (o Options) Header(timeout int) string { return "" }\n'
            'func f(c HTTPClient) { opts := Options{}; c.Get(baseURL + "/me", opts.Header) }\n'
        ),
        "otherfn_wrap.go": (
            'package p13\nconst baseURL = "/api/v1"\ntype Options struct{}\n'
            "func setup() { opts := Options{}; _ = opts }\n"
            'func f(c HTTPClient, opts Options) { c.Get(baseURL + "/me", opts.Header) }\n'
        ),
    }
    edges = _run(tmp_path, files, "go")
    assert not edges, edges


def test_options_object_routes_and_controls(tmp_path: Path) -> None:
    ts_files = {
        "gateway.ts": (
            "const app = createApp()\n"
            'app.endpoint({ method: "GET", route: "/stems/:stemId/artifacts", handler: async (ctx) => { return ctx.json([]) } })\n'
        ),
        "gateway2.ts": (
            "const app = createApp()\n"
            'app.endpoint({ method: "GET", route: "/users", async handler(ctx) { return ctx.json([]) } })\n'
        ),
        "client.ts": (
            "const client = getClient()\n"
            'client.request({ method: "GET", url: "/users", async transform(res) { return res } })\n'
        ),
    }
    ts_edges = _run(tmp_path / "ts", ts_files, "typescript")
    assert _endpoint(ts_edges, "gateway.handler", "GET /stems/:stemId/artifacts"), (
        ts_edges
    )
    assert _endpoint(ts_edges, "gateway2.handler", "GET /users"), ts_edges
    assert not any(".client" in qn for _, qn, _ in ts_edges), ts_edges

    js_files = {
        "fastify.js": (
            "const fastify = require('fastify')()\n"
            "function handler(req, reply) { reply.send({}) }\n"
            "fastify.route({ method: 'GET', url: '/users/:id', handler })\n"
        ),
        "hapi.js": (
            "function createOrder(request, h) { return h.response({}) }\n"
            "server.route({ method: 'POST', path: '/orders', handler: createOrder })\n"
        ),
        "arr.js": "fastify.route({ method: ['GET', 'HEAD'], url: '/ping', handler: async () => 'pong' })\n",
        "arrow.js": (
            "const handler = async (req, reply) => reply.send({})\n"
            "fastify.route({ method: 'GET', url: '/x', handler })\n"
        ),
        "neg.js": (
            "const client = require('./api')\n"
            "const { listUsers } = require('./handlers')\n"
            "function onDone(res) { return res }\n"
            "client.request({ url: '/users', method: 'GET' })\n"
            "sdk.describe({ method: 'GET', path: '/users', handler: listUsers })\n"
            "client.request({ method: 'GET', url: '/users', handler: onDone })\n"
        ),
    }
    js_edges = _run(tmp_path / "js", js_files, "javascript")
    assert _endpoint(js_edges, "fastify.handler", "GET /users/:id"), js_edges
    assert _endpoint(js_edges, "hapi.createOrder", "POST /orders"), js_edges
    assert _endpoint(js_edges, "arr.handler", "GET /ping"), js_edges
    assert _endpoint(js_edges, "arr.handler", "HEAD /ping"), js_edges
    assert _endpoint(js_edges, "arrow.handler", "GET /x"), js_edges
    assert not any(".neg" in qn for _, qn, _ in js_edges), js_edges


def test_test_modules_emit_no_endpoints_and_rehydration_exclusion(
    tmp_path: Path,
) -> None:
    go_src = (
        'package main\n\nimport "github.com/gofiber/fiber/v2"\n\n'
        'func serveCases() { app := fiber.New(); app.Get("/cases", func(c *fiber.Ctx) error { return nil }) }\n'
    )
    js_src = (
        "const express = require('express')\nconst app = express()\n"
        "function getCases(req, res) { res.json([]) }\napp.get('/cases', getCases)\n"
    )
    py_src = (
        'app = object()\n\n\n@app.get("/cases")\ndef list_cases():\n    return []\n'
    )

    go_edges = _run(
        tmp_path / "go", {"main_test.go": go_src, "routes.go": go_src}, "go"
    )
    assert _endpoint(go_edges, "routes.serveCases", "GET /cases")
    assert not any("main_test" in qn for _, qn, _ in go_edges)

    assert not _run(tmp_path / "js", {"api.test.js": js_src}, "javascript")

    py_edges = _run(
        tmp_path / "py",
        {
            "tests/test_api.py": py_src,
            "Tests/api.py": py_src,
            "api.py": py_src,
            "latest_prices.py": py_src,
        },
        "python",
    )
    assert _endpoint(py_edges, "api.list_cases", "GET /cases")
    assert _endpoint(py_edges, "latest_prices.list_cases", "GET /cases")
    assert not any("tests." in qn or "Tests." in qn for _, qn, _ in py_edges)

    # Rehydrated graph handler inside tests/ stays excluded.
    parsers, queries = load_parsers()
    rehyd = tmp_path / "rehyd"
    source = rehyd / "tests" / "test_api.py"
    source.parent.mkdir(parents=True)
    source.write_text(py_src, encoding="utf-8")
    module_qn = f"{rehyd.name}.tests.test_api"

    class _Ingestor:
        def __init__(self) -> None:
            self.ensure_node_batch = MagicMock()
            self.ensure_relationship_batch = MagicMock()
            self.flush_all = MagicMock()
            self.execute_write = MagicMock()

        def fetch_all(
            self, query: str, params: dict[str, object] | None = None
        ) -> list[dict[str, object]]:
            if query == CYPHER_PROJECT_PY_MODULES:
                return [{"qualified_name": module_qn, "path": "tests/test_api.py"}]
            if query == CYPHER_PROJECT_ROUTE_HANDLERS:
                return [
                    {
                        "qualified_name": f"{module_qn}.list_cases",
                        "decorators": ['@app.get("/cases")'],
                        "labels": ["Function"],
                    }
                ]
            return []

    ingestor = _Ingestor()
    GraphUpdater(
        ingestor=ingestor,
        repo_path=rehyd,
        parsers=parsers,
        queries=queries,
        capture=_CAPTURE_IO,
    )._emit_pending_endpoints()
    exposes = [
        c
        for c in ingestor.ensure_relationship_batch.call_args_list
        if str(c.args[1]) == EXPOSES
    ]
    assert not exposes, exposes
