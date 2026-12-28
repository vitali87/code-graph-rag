"""A shared URL must not turn every client into a caller of every verb (#2674)."""

from pathlib import Path

import codec.schema_pb2 as pb
from codebase_rag import constants as cs
from codebase_rag import cypher_queries as cq
from codebase_rag import graph_query as g
from codebase_rag.capture import resolve_capture
from codebase_rag.graph_dialects import DIALECT_SQLITE, get_dialect
from codebase_rag.graph_updater import GraphUpdater
from codebase_rag.parser_loader import load_parsers
from codebase_rag.services.graph_service import MemgraphIngestor
from codebase_rag.services.protobuf_service import ProtobufFileIngestor

_ROUTES = """
from fastapi import FastAPI
app = FastAPI()
@app.get("/users/{id}")
def get_user(id): return id
@app.put("/users/{id}")
def put_user(id): return id
@app.delete("/users/{id}")
def delete_user(id): return id
"""
_CLIENT = """
import requests as req
from httpx import delete as remove_user
def show(): return req.get("http://svc/users/1")
def remove(): return remove_user("http://svc/users/1")
"""


def _index(
    graph: MemgraphIngestor | ProtobufFileIngestor,
    root: Path,
    source: str,
    name: str = "app.py",
) -> None:
    root.mkdir()
    (root / name).write_text(source, encoding="utf-8")
    GraphUpdater(
        graph,
        root,
        *load_parsers(),
        capture=resolve_capture(["io"]),
        skip_embeddings=True,
    ).run(force=True)


def _graph(tmp_path: Path) -> MemgraphIngestor:
    return MemgraphIngestor(
        host="unused",
        port=0,
        dialect=get_dialect(DIALECT_SQLITE),
        sqlite_path=str(tmp_path / "graph.sqlite"),
    )


def test_shared_url_keeps_only_the_actual_callers(tmp_path: Path) -> None:
    with _graph(tmp_path) as graph:
        _index(graph, tmp_path / "svc", _ROUTES)
        _index(graph, tmp_path / "cli", _CLIENT)
        fetch = graph.fetch_all
        rows = g.endpoints(fetch, "svc")
        counts = {"GET /users/{id}": 1, "DELETE /users/{id}": 1, "PUT /users/{id}": 0}
        assert {r["endpoint"]: r["callers"] for r in rows} == counts
        assert {
            r["endpoint"]: r["callers"]
            for r in fetch(
                cq.CYPHER_DEAD_CODE_ENDPOINT_LINKS, {"project_prefix": "svc."}
            )
        } == counts
        expected = {
            ("cli.app.show", "GET /users/{id}"),
            ("cli.app.remove", "DELETE /users/{id}"),
        }
        assert {
            (c["qualified_name"], endpoint)
            for endpoint in counts
            for c in g.endpoint_callers(fetch, "svc", endpoint)
        } == expected
        assert {
            (d["qualified_name"], d["endpoint"])
            for d in g.remote_dependencies(fetch, "cli")
        } == expected
        delta = fetch(
            cq.CYPHER_DELTA_REMOTE_CALLERS_OF,
            {"project_prefix": "svc.", "qns": [r["handler"] for r in rows]},
        )
        assert {(r["qualified_name"], r["endpoint"]) for r in delta} == expected


def test_two_writes_and_an_unmatched_method_keep_separate_edges(tmp_path: Path) -> None:
    with _graph(tmp_path) as graph:
        _index(graph, tmp_path / "svc", _ROUTES)
        _index(
            graph,
            tmp_path / "cli",
            """
import httpx
import requests
def both():
    client = httpx.Client()
    client.put("http://svc/users/1")
    client.request("delete", "http://svc/users/1")
def create(): requests.request(method="POST", url="http://svc/users/1")
def read(): requests.Session().get("http://svc/users/1")
""",
        )
        deps = g.remote_dependencies(graph.fetch_all, "cli")
        assert {(r["qualified_name"], r["endpoint"]) for r in deps} == {
            ("cli.app.both", "PUT /users/{id}"),
            ("cli.app.both", "DELETE /users/{id}"),
            ("cli.app.create", None),
            ("cli.app.read", "GET /users/{id}"),
        }


def test_protobuf_links_only_matching_methods(tmp_path: Path) -> None:
    root, out = tmp_path / "svc", tmp_path / "out"
    _index(ProtobufFileIngestor(str(out), repo_path=str(root)), root, _ROUTES + _CLIENT)
    index = pb.GraphCodeIndex.FromString((out / cs.PROTOBUF_INDEX_FILE).read_bytes())
    links = {
        r.target_id
        for r in index.relationships
        if r.type == pb.Relationship.RESOLVES_TO
    }
    assert len(links) == 2
    assert {
        n.resource.name for n in index.nodes if n.resource.qualified_name in links
    } == {"GET /users/{id}", "DELETE /users/{id}"}


def test_unknown_and_literal_methods_sharing_a_url(tmp_path: Path) -> None:
    with _graph(tmp_path) as graph:
        _index(graph, tmp_path / "svc", _ROUTES)
        _index(
            graph,
            tmp_path / "cli",
            """
import requests
import urllib.request
def any_method(verb): return requests.request(verb, "http://svc/users/1")
def legacy(): return urllib.request.urlopen("http://svc/users/1")
def drop(): return requests.request("DELETE", "http://svc/users/1")
""",
        )
        rows = g.remote_dependencies(graph.fetch_all, "cli")
        assert {(r["qualified_name"], r["direction"], r["endpoint"]) for r in rows} == {
            ("cli.app.any_method", "READS_FROM", "GET /users/{id}"),
            ("cli.app.any_method", "WRITES_TO", "PUT /users/{id}"),
            ("cli.app.any_method", "WRITES_TO", "DELETE /users/{id}"),
            ("cli.app.legacy", "READS_FROM", "GET /users/{id}"),
            ("cli.app.drop", "WRITES_TO", "DELETE /users/{id}"),
        }


def test_fetch_options_keep_the_final_method(tmp_path: Path) -> None:
    with _graph(tmp_path) as graph:
        _index(graph, tmp_path / "svc", _ROUTES)
        _index(
            graph,
            tmp_path / "client",
            """
import axios from "axios";
const api = axios.create({baseURL: "http://svc"});
function erase() { return api.delete("/users/1"); }
function show() { return fetch('http://svc/users/1'); }
function drop(opts) { return fetch('http://svc/users/1', {...opts, method: 'delete'}); }
function update() { return fetch('http://svc/users/1', {method: 'PUT'}); }
""",
            "api.js",
        )
        rows = g.remote_dependencies(graph.fetch_all, "client")
        assert {(r["qualified_name"], r["endpoint"]) for r in rows} == {
            ("client.api.show", "GET /users/{id}"),
            ("client.api.drop", "DELETE /users/{id}"),
            ("client.api.erase", "DELETE /users/{id}"),
            ("client.api.update", "PUT /users/{id}"),
        }


def test_go_sent_request_keeps_the_constructor_method(tmp_path: Path) -> None:
    with _graph(tmp_path) as graph:
        _index(graph, tmp_path / "svc", _ROUTES)
        _index(
            graph,
            tmp_path / "cli",
            """package cli
import h "net/http"
func Drop() {
    req, _ := h.NewRequest(h.MethodDelete, "http://svc/users/1", nil)
    h.DefaultClient.Do(req)
}
func Show() {
    req, _ := h.NewRequest("GET", "http://svc/users/1", nil)
    h.DefaultClient.Do(req)
}
""",
            "client.go",
        )
        rows = g.remote_dependencies(graph.fetch_all, "cli")
        assert {(r["qualified_name"].split(".")[-1], r["endpoint"]) for r in rows} == {
            ("Show", "GET /users/{id}"),
            ("Drop", "DELETE /users/{id}"),
        }


def test_options_sinks_do_not_claim_get_on_the_same_url(tmp_path: Path) -> None:
    with _graph(tmp_path) as graph:
        _index(
            graph,
            tmp_path / "svc",
            _ROUTES
            + """
@app.options("/users/{id}")
def user_options(id): return id
""",
        )
        _index(
            graph,
            tmp_path / "cli",
            """
import requests
import httpx
def first(): return requests.options(url="http://svc/users/1")
def second(): return httpx.options("http://svc/users/1")
""",
        )
        _index(
            graph,
            tmp_path / "web",
            """
import axios from "axios";
function preflight() { return axios.options("http://svc/users/1"); }
""",
            "api.js",
        )
        assert {
            (row["qualified_name"], row["endpoint"])
            for client in ("cli", "web")
            for row in g.remote_dependencies(graph.fetch_all, client)
        } == {
            ("cli.app.first", "OPTIONS /users/{id}"),
            ("cli.app.second", "OPTIONS /users/{id}"),
            ("web.api.preflight", "OPTIONS /users/{id}"),
        }
