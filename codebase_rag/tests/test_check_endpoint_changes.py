from pathlib import Path

import pytest

from codebase_rag.capture import resolve_capture
from codebase_rag.graph_dialects import DIALECT_SQLITE, get_dialect
from codebase_rag.graph_updater import GraphUpdater
from codebase_rag.parser_loader import load_parsers
from codebase_rag.parsers.endpoints import segment_shape
from codebase_rag.services.graph_service import MemgraphIngestor
from codebase_rag.structural_delta import StructuralDelta, has_findings, observe

_HEADER = "from fastapi import FastAPI\napp = FastAPI()\n"
_GET = '@app.get("/users/{uid}")\ndef get_user(uid: int): return uid\n'
_DELETE = '@app.delete("/users/{uid}")\ndef delete_user(uid: int): return uid\n'
_CLIENT = """import requests
def show(): return requests.get("http://routesvc/users/7")
def remove(): return requests.delete("http://routesvc/users/7")
"""


def _edit(
    root: Path,
    before: str,
    after: str,
    client: str = _CLIENT,
    *,
    javascript: bool = False,
) -> StructuralDelta:
    header = "" if javascript else _HEADER
    parsers, queries = load_parsers()
    with MemgraphIngestor(
        host="", port=0, dialect=get_dialect(DIALECT_SQLITE), sqlite_path=":memory:"
    ) as store:
        store.ensure_constraints()
        for project, file, text in [
            ("routeweb", "client.py", client),
            ("routesvc", "api.js" if javascript else "api.py", header + before),
        ]:
            repo = root / project
            repo.mkdir()
            (repo / file).write_text(text, encoding="utf-8")
            updater = GraphUpdater(
                store,
                repo,
                parsers,
                queries,
                project_name=project,
                capture=resolve_capture(["io"]),
                skip_embeddings=True,
            )
            updater.run()
        (repo / file).write_text(header + after, encoding="utf-8")
        return observe(
            store.fetch_all,
            project,
            [file],
            lambda: updater.reingest([file], deleted=[]),
            repo_root=repo,
        )


def test_same_url_routes_report_only_the_affected_client(tmp_path: Path) -> None:
    delta = _edit(tmp_path, _GET + _DELETE, _GET.replace("/users", "/members"))
    assert not delta["signature_changes"]
    assert has_findings(delta)
    changes = {item["before"]: item for item in delta["endpoint_changes"]}
    assert set(changes) == {"GET /users/{uid}", "DELETE /users/{uid}"}
    moved = changes["GET /users/{uid}"]
    assert moved["kind"] == "moved"
    assert moved["handler"] == "routesvc.api.get_user"
    assert moved["after"] == "GET /members/{uid}"
    assert [c["qualified_name"] for c in moved["remote_callers"]] == [
        "routeweb.client.show"
    ]
    removed = changes["DELETE /users/{uid}"]
    assert removed["kind"] == "removed"
    assert removed["after"] is None
    assert [c["qualified_name"] for c in removed["remote_callers"]] == [
        "routeweb.client.remove"
    ]


def test_changing_the_verb_breaks_clients_even_with_the_same_direction(
    tmp_path: Path,
) -> None:
    delta = _edit(tmp_path, _DELETE, _DELETE.replace("app.delete", "app.put"))
    (change,) = delta["endpoint_changes"]
    assert change["kind"] == "method_changed"
    assert change["after"] == "PUT /users/{uid}"
    assert has_findings(delta)


def test_two_writes_to_one_url_are_told_apart_by_their_methods(
    tmp_path: Path,
) -> None:
    put = _DELETE.replace("app.delete", "app.put").replace("delete_user", "put_user")
    client = """import requests
def store(): return requests.put("http://routesvc/users/7")
def remove(): return requests.delete("http://routesvc/users/7")
"""
    delta = _edit(tmp_path, put + _DELETE, _DELETE, client=client)
    (change,) = delta["endpoint_changes"]
    assert change["before"] == "PUT /users/{uid}"
    assert [caller["qualified_name"] for caller in change["remote_callers"]] == [
        "routeweb.client.store"
    ]


def test_an_uncalled_route_is_informational(tmp_path: Path) -> None:
    delta = _edit(tmp_path, _GET, "", client="")
    (removed,) = delta["endpoint_changes"]
    assert not removed["remote_callers"]
    assert not has_findings(delta)


@pytest.mark.parametrize(
    "after",
    [
        _GET.replace("get_user", "load"),
        _GET.replace("{uid}", "{other}"),
        _GET.replace("@app.get", '@app.get("/members/{uid}")\n@app.get'),
    ],
)
def test_equivalent_or_additional_routes_leave_callers_intact(
    tmp_path: Path, after: str
) -> None:
    delta = _edit(tmp_path, _GET, after)
    assert not delta["endpoint_changes"]
    assert not has_findings(delta)


def test_a_concrete_url_still_served_by_a_new_route_is_not_broken(
    tmp_path: Path,
) -> None:
    delta = _edit(tmp_path, _GET, _GET.replace("{uid}", "7"))
    (change,) = delta["endpoint_changes"]
    assert change["kind"] == "moved"
    assert change["remote_callers"] == []
    assert not has_findings(delta)


def test_one_handler_loses_only_one_of_its_routes(tmp_path: Path) -> None:
    before = '@app.get("/other/{uid}")\n' + _GET
    delta = _edit(
        tmp_path,
        before,
        _GET,
        client=_CLIENT
        + 'def other(): return requests.get("http://routesvc/other/7")\n',
    )
    (change,) = delta["endpoint_changes"]
    assert change["before"] == "GET /other/{uid}"
    assert change["kind"] == "removed"
    assert [caller["qualified_name"] for caller in change["remote_callers"]] == [
        "routeweb.client.other"
    ]


def test_narrowing_a_wildcard_route_reports_only_unserved_clients(
    tmp_path: Path,
) -> None:
    before = """const express = require("express");
const app = express();
function handler(req, res) { res.send("ok"); }
app.all("/users/:id", handler);
"""
    client = (
        _CLIENT
        + """def both():
    requests.get("http://routesvc/users/7")
    requests.delete("http://routesvc/users/7")
"""
    )
    delta = _edit(
        tmp_path, before, before.replace("app.all", "app.get"), client, javascript=True
    )
    (change,) = delta["endpoint_changes"]
    assert change["kind"] == "method_changed"
    assert {caller["qualified_name"] for caller in change["remote_callers"]} == {
        "routeweb.client.remove",
        "routeweb.client.both",
    }


def test_a_catch_all_narrowed_to_one_segment_reports_the_lost_client(
    tmp_path: Path,
) -> None:
    client = """import requests
def nested(): return requests.get("http://routesvc/files/a/b")
def single(): return requests.get("http://routesvc/files/a")
"""
    handler = "export async function GET() { return Response.json({}); }\n"
    parsers, queries = load_parsers()
    before, after = "app/files/[...path]/route.ts", "app/files/[id]/route.ts"
    with MemgraphIngestor(
        host="", port=0, dialect=get_dialect(DIALECT_SQLITE), sqlite_path=":memory:"
    ) as store:
        store.ensure_constraints()
        for project, files in {
            "routeweb": {"client.py": client},
            "routesvc": {
                before: handler,
                "package.json": '{"dependencies": {"next": "15"}}',
            },
        }.items():
            repo = tmp_path / project
            for file, text in files.items():
                (repo / file).parent.mkdir(parents=True, exist_ok=True)
                (repo / file).write_text(text, encoding="utf-8")
            updater = GraphUpdater(
                store,
                repo,
                parsers,
                queries,
                project_name=project,
                capture=resolve_capture(["io"]),
                skip_embeddings=True,
            )
            updater.run()
        (repo / after).parent.mkdir(parents=True)
        (repo / before).rename(repo / after)
        delta = observe(
            store.fetch_all,
            "routesvc",
            [before, after],
            lambda: updater.reingest([after], deleted=[before]),
            repo_root=repo,
        )
    (change,) = delta["endpoint_changes"]
    assert change["before"] == "GET /files/{...path}"
    assert [caller["qualified_name"] for caller in change["remote_callers"]] == [
        "routeweb.client.nested"
    ]


@pytest.mark.parametrize(
    ("segment", "shape"),
    [
        ("{id}", "{}"),
        (":id", "{}"),
        ("user-{id}", "user-{}"),
        ("{...path}", "{...}"),
        ("{...path?}", "{...?}"),
        ("files", "files"),
    ],
)
def test_a_segment_shape_keeps_how_much_it_matches(segment: str, shape: str) -> None:
    assert segment_shape(segment) == shape
