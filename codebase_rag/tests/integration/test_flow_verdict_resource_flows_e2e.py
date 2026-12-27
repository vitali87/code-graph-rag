"""Issue #2747: `flow_verdict` walks the resource flows the indexer writes.

The I/O capture group answers the leak question with a resource-to-resource
edge (`ENV::K -FLOWS_TO {kind: resource}-> STDOUT`), but the verdict loaded
only FLOWS_TO edges with a project-prefixed endpoint, which a `resource::...`
name never has. So `ENV::K -> STDOUT` answered NO_FLOW with no gaps, a
verified absence, while the edge was in the graph; a function that leaked a
value had no way onto a resource; and the cross-service walk only worked
when it started at the NETWORK resource itself.
"""

from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING

import pytest

from codebase_rag import constants as cs
from codebase_rag.capture import resolve_capture
from codebase_rag.flow_verdict import (
    FLOW_VERDICT_FOUND,
    FLOW_VERDICT_NO_FLOW,
    FLOW_VERDICT_UNKNOWN,
    flow_reachability_verdict,
)
from codebase_rag.graph_updater import GraphUpdater
from codebase_rag.parser_loader import load_parsers

if TYPE_CHECKING:
    from codebase_rag.services.graph_service import MemgraphIngestor

pytestmark = [pytest.mark.integration]

SLACK = "resource::ENV::SLACK_TOKEN"
OTHER = "resource::ENV::OTHER_TOKEN"
STDOUT = "resource::STDOUT::<dynamic>"
CLIENT_TOKEN = "resource::ENV::CLIENT_TOKEN"
URL = "http://user-service:8000/items"
NETWORK = f"resource::NETWORK::{URL}"

NOTIFY = """import os


def send(v):
    print(v)


def notify():
    token = os.getenv("SLACK_TOKEN")
    send(token)
    print(token)


def quiet():
    other = os.getenv("OTHER_TOKEN")
    return len(other)


def hello():
    print("hi")
"""

CLIENT = f"""import os

import requests


def push_plain():
    requests.post("{URL}", json=os.getenv("CLIENT_TOKEN"))
"""

# `build` returns the env value, and `caller` posts that return to the
# other service (Greptile review on PR #2762).
CLIENT_RELAY = f"""import os

import requests


def build():
    return os.getenv("CLIENT_TOKEN")


def caller():
    requests.post("{URL}", json=build())
"""

SERVER = """app = object()


@app.post("/items")
def create_item(item):
    print(item)
"""

# The same endpoint, with a handler that ignores what it was sent.
SERVER_OK = SERVER.replace("print(item)", 'print("ok")')
HANDLER = "server.api.create_item"


def _index(ingestor: MemgraphIngestor, root: Path, project: str) -> None:
    parsers, queries = load_parsers()
    GraphUpdater(
        ingestor=ingestor,
        repo_path=root,
        parsers=parsers,
        queries=queries,
        project_name=project,
        capture=resolve_capture([cs.CaptureGroup.IO.value]),
    ).run(force=True)
    ingestor.flush_all()


def _project(tmp_path: Path, name: str, rel: str, text: str) -> Path:
    root = tmp_path / name
    root.mkdir()
    (root / rel).write_text(text, encoding="utf-8")
    return root


# The embedded engine is the default backend, and the verdict's reads must
# run there too.
@pytest.fixture(params=["memgraph_ingestor", "sqlite_ingestor"])
def ingestor(request: pytest.FixtureRequest) -> MemgraphIngestor:
    return request.getfixturevalue(request.param)


@pytest.fixture
def notify(ingestor: MemgraphIngestor, tmp_path: Path) -> MemgraphIngestor:
    _index(ingestor, _project(tmp_path, "notify", "app.py", NOTIFY), "notify")
    return ingestor


def _services(
    ingestor: MemgraphIngestor, tmp_path: Path, server: str, client: str = CLIENT
) -> MemgraphIngestor:
    _index(ingestor, _project(tmp_path, "server", "api.py", server), "server")
    _index(ingestor, _project(tmp_path, "client", "client.py", client), "client")
    return ingestor


@pytest.fixture
def services(ingestor: MemgraphIngestor, tmp_path: Path) -> MemgraphIngestor:
    return _services(ingestor, tmp_path, SERVER)


def test_intra_project_resource_and_function_flows(notify: MemgraphIngestor) -> None:
    res_env = flow_reachability_verdict(notify.fetch_all, "notify", SLACK, STDOUT)
    assert res_env.verdict == FLOW_VERDICT_FOUND
    assert res_env.path == (SLACK, STDOUT)

    for fn in ("notify.app.notify", "notify.app.send", "notify.app.hello"):
        res_fn = flow_reachability_verdict(notify.fetch_all, "notify", fn, STDOUT)
        assert res_fn.verdict == FLOW_VERDICT_FOUND
        assert res_fn.path == (fn, STDOUT)

    f2f = flow_reachability_verdict(
        notify.fetch_all, "notify", "notify.app.notify", "notify.app.send"
    )
    assert f2f.verdict == FLOW_VERDICT_FOUND
    assert f2f.path == ("notify.app.notify", "notify.app.send")


def test_negative_and_unknown_intra_project_verdicts(
    notify: MemgraphIngestor, tmp_path: Path
) -> None:
    unknown = flow_reachability_verdict(
        notify.fetch_all, "notify", SLACK, "notify.app.notify"
    )
    assert unknown.verdict == FLOW_VERDICT_UNKNOWN
    assert unknown.gaps == ("notify.app.notify",)

    assert (
        flow_reachability_verdict(notify.fetch_all, "notify", OTHER, STDOUT).verdict
        == FLOW_VERDICT_NO_FLOW
    )
    assert (
        flow_reachability_verdict(
            notify.fetch_all, "notify", "notify.app.quiet", STDOUT
        ).verdict
        == FLOW_VERDICT_NO_FLOW
    )

    _index(notify, _project(tmp_path, "solo", "solo.py", "x = 1\n"), "solo")
    assert (
        flow_reachability_verdict(notify.fetch_all, "solo", SLACK, STDOUT).verdict
        == FLOW_VERDICT_NO_FLOW
    )


def test_what_a_handler_prints_is_unknown_for_the_value_sent_to_it(
    services: MemgraphIngestor,
) -> None:
    for source in (CLIENT_TOKEN, "client.client.push_plain"):
        result = flow_reachability_verdict(services.fetch_all, "client", source, STDOUT)
        assert result.verdict == FLOW_VERDICT_UNKNOWN
        assert result.path == ()
        assert result.gaps == (HANDLER,)


def test_cross_service_client_and_env_reach_remote_handler(
    services: MemgraphIngestor,
) -> None:
    fn_res = flow_reachability_verdict(
        services.fetch_all, "client", "client.client.push_plain", HANDLER
    )
    assert fn_res.verdict == FLOW_VERDICT_FOUND
    assert fn_res.path == ("client.client.push_plain", NETWORK, HANDLER)
    assert fn_res.remote_hops == ((NETWORK, HANDLER),)

    env_res = flow_reachability_verdict(
        services.fetch_all, "client", CLIENT_TOKEN, HANDLER
    )
    assert env_res.verdict == FLOW_VERDICT_FOUND
    assert env_res.path == (CLIENT_TOKEN, NETWORK, HANDLER)


def test_a_function_reaches_a_handler_through_the_function_that_posts_it(
    ingestor: MemgraphIngestor, tmp_path: Path
) -> None:
    services = _services(ingestor, tmp_path, SERVER, CLIENT_RELAY)

    result = flow_reachability_verdict(
        services.fetch_all, "client", "client.client.build", HANDLER
    )

    assert result.verdict == FLOW_VERDICT_FOUND
    assert result.path == (
        "client.client.build",
        "client.client.caller",
        NETWORK,
        HANDLER,
    )
    assert result.remote_hops == ((NETWORK, HANDLER),)


def test_handler_printing_constant_is_also_unknown(
    ingestor: MemgraphIngestor, tmp_path: Path
) -> None:
    services = _services(ingestor, tmp_path, SERVER_OK)
    result = flow_reachability_verdict(
        services.fetch_all, "client", CLIENT_TOKEN, STDOUT
    )
    assert result.verdict == FLOW_VERDICT_UNKNOWN
    assert result.gaps == (HANDLER,)


_BODY_SERVER = """from typing import Annotated
from fastapi import Body as Input, FastAPI

app = FastAPI()


@app.post("/items")
def create_item(item: Annotated[str, Input()], verbose: bool = False):
    value = item
    print(value)
"""


@pytest.mark.parametrize(
    ("server", "client", "sender"),
    [
        (_BODY_SERVER, CLIENT, "push_plain"),
        (_BODY_SERVER.replace("Input()", "Input(embed=False)"), CLIENT, "push_plain"),
        (
            _BODY_SERVER.replace("print(value)", "relay(data=value)")
            + "\ndef relay(data): show(data)\ndef show(value): print(value)\n",
            CLIENT,
            "push_plain",
        ),
        (
            _BODY_SERVER.replace(
                "item: Annotated[str, Input()]", "item: str = Input(...)"
            ),
            CLIENT_RELAY,
            "caller",
        ),
    ],
)
def test_http_body_reaches_only_its_handler_parameter_sink(
    ingestor: MemgraphIngestor,
    tmp_path: Path,
    server: str,
    client: str,
    sender: str,
) -> None:
    graph = _services(ingestor, tmp_path, server, client)
    for source in (CLIENT_TOKEN, f"client.client.{sender}"):
        result = flow_reachability_verdict(graph.fetch_all, "client", source, STDOUT)
        assert result.verdict == FLOW_VERDICT_FOUND
        assert result.path == (source, NETWORK, HANDLER, STDOUT)
        assert result.remote_hops == ((NETWORK, HANDLER),)


@pytest.mark.parametrize(
    ("server", "client"),
    [
        (_BODY_SERVER.replace("print(value)", 'print("ok")'), CLIENT),
        (_BODY_SERVER.replace("print(value)", "print(verbose)"), CLIENT),
        (
            _BODY_SERVER.replace("Input()", "Input(embed=True)"),
            CLIENT.replace(
                'os.getenv("CLIENT_TOKEN")',
                '{"item": "safe", "secret": os.getenv("CLIENT_TOKEN")}',
            ),
        ),
        (_BODY_SERVER.replace("Input()", "Input(embed=flag)"), CLIENT),
        (_BODY_SERVER.replace("Input()", "Input(**options)"), CLIENT),
        (
            _BODY_SERVER.replace(
                "verbose: bool = False", "second: str = Input(embed=True)"
            ),
            CLIENT,
        ),
        (
            _BODY_SERVER.replace("verbose: bool = False", "second: str = Input(...)"),
            CLIENT,
        ),
        (
            _BODY_SERVER.replace("print(value)", "relay(value, verbose)")
            + "\ndef relay(data, debug): print(debug)\n",
            CLIENT,
        ),
        (
            _BODY_SERVER.replace("print(value)", 'value = "ok"\n    print(value)'),
            CLIENT,
        ),
        (
            _BODY_SERVER.replace(
                "from fastapi import Body as Input", "from other import Body as Input"
            ),
            CLIENT,
        ),
        (_BODY_SERVER, CLIENT.replace("json=", "headers=")),
        (_BODY_SERVER, CLIENT.replace("json=", "params=")),
        (
            _BODY_SERVER.replace("@app.post", "@app.put"),
            CLIENT + f'\ndef put(): requests.put("{URL}", json="unrelated")\n',
        ),
    ],
)
def test_http_request_alone_does_not_prove_a_body_flow(
    ingestor: MemgraphIngestor, tmp_path: Path, server: str, client: str
) -> None:
    graph = _services(ingestor, tmp_path, server, client)
    result = flow_reachability_verdict(graph.fetch_all, "client", CLIENT_TOKEN, STDOUT)
    assert result.verdict != FLOW_VERDICT_FOUND


def test_http_sender_can_supply_a_body_without_reading_a_resource(
    ingestor: MemgraphIngestor, tmp_path: Path
) -> None:
    client = f'''import requests

def send():
    requests.post("{URL}", json="hello")

def ping():
    requests.post("{URL}", headers={{"X-Id": "hello"}})
'''
    graph = _services(ingestor, tmp_path, _BODY_SERVER, client)
    sender = "client.client.send"
    sent = flow_reachability_verdict(graph.fetch_all, "client", sender, STDOUT)
    assert sent.path == (sender, NETWORK, HANDLER, STDOUT)
    ping = flow_reachability_verdict(
        graph.fetch_all, "client", "client.client.ping", STDOUT
    )
    assert ping.verdict == FLOW_VERDICT_UNKNOWN


def test_http_headers_and_body_do_not_share_a_channel(
    ingestor: MemgraphIngestor, tmp_path: Path
) -> None:
    client = f'''import os
import requests

def push():
    session = requests.Session()
    session.post("{URL}", headers={{"X-T": os.getenv("OTHER_TOKEN")}}, json=os.getenv("CLIENT_TOKEN"))
'''
    graph = _services(ingestor, tmp_path, _BODY_SERVER, client)
    payload = flow_reachability_verdict(graph.fetch_all, "client", CLIENT_TOKEN, STDOUT)
    assert payload.path == (CLIENT_TOKEN, NETWORK, HANDLER, STDOUT)
    header = flow_reachability_verdict(graph.fetch_all, "client", OTHER, STDOUT)
    assert header.verdict == FLOW_VERDICT_UNKNOWN


_STORE_URL = "http://store:8000/saved"
_STORE = """from fastapi import Body, FastAPI

app = FastAPI()


@app.put("/saved")
def save(item: str = Body(...)):
    print(item)


@app.get("/saved")
def show():
    return "saved"
"""
# Its last function makes the URL one that a GET asks for too.
_FORWARDER = _BODY_SERVER.replace(
    "print(value)", f'requests.put("{_STORE_URL}", json=value)'
).replace("app = FastAPI()", "import requests\n\napp = FastAPI()") + (
    f'\n\ndef peek():\n    requests.get("{_STORE_URL}")\n'
)
_FORWARDER_BY_WRAPPER = _FORWARDER.replace(
    f'requests.put("{_STORE_URL}", json=value)', "send(value)"
) + (f'\n\ndef send(v):\n    requests.put("{_STORE_URL}", json=v)\n')


@pytest.mark.parametrize("server", [_FORWARDER, _FORWARDER_BY_WRAPPER])
def test_a_forwarded_body_reaches_only_the_method_it_is_sent_on_with(
    ingestor: MemgraphIngestor, tmp_path: Path, server: str
) -> None:
    _index(ingestor, _project(tmp_path, "store", "db.py", _STORE), "store")
    graph = _services(ingestor, tmp_path, server)

    def verdict(sink: str) -> str:
        return flow_reachability_verdict(
            graph.fetch_all, "client", CLIENT_TOKEN, sink
        ).verdict

    assert verdict("store.db.save") == FLOW_VERDICT_FOUND
    assert verdict(STDOUT) == FLOW_VERDICT_FOUND
    assert verdict("store.db.show") != FLOW_VERDICT_FOUND


@pytest.mark.parametrize("server", [_FORWARDER, _FORWARDER_BY_WRAPPER])
@pytest.mark.parametrize(
    ("sent", "proven"),
    [
        (("json=", "headers="), {"store.db.save"}),
        (("json=", "params="), {"store.db.save"}),
        # Which verb a request takes at run time proves no single route.
        (("requests.put(", "requests.request(verb, "), set()),
    ],
)
def test_a_value_sent_on_beside_the_body_keeps_the_verb(
    ingestor: MemgraphIngestor,
    tmp_path: Path,
    server: str,
    sent: tuple[str, str],
    proven: set[str],
) -> None:
    _index(ingestor, _project(tmp_path, "store", "db.py", _STORE), "store")
    graph = _services(ingestor, tmp_path, server.replace(*sent))
    sinks = ("store.db.save", "store.db.show", STDOUT)
    found = {
        sink: flow_reachability_verdict(graph.fetch_all, "client", CLIENT_TOKEN, sink)
        for sink in sinks
    }
    # What the store prints comes from its body, which the value is not in.
    assert {
        sink for sink, r in found.items() if r.verdict == FLOW_VERDICT_FOUND
    } == proven
    assert all(
        r.verdict == FLOW_VERDICT_UNKNOWN
        for sink, r in found.items()
        if sink not in proven
    )


def test_a_body_sent_through_wrappers_keeps_its_method(
    ingestor: MemgraphIngestor, tmp_path: Path
) -> None:
    # An edit of the caller reads the wrapper it calls again, but not the one
    # behind it, so that flow comes back from the graph.
    put = f'import requests\n\n\ndef put(v):\n    requests.put("{URL}", json=v)\n'
    root = _project(tmp_path, "client", "web.py", put)
    (root / "relay.py").write_text(
        "from web import put\n\n\ndef send(v):\n    put(v)\n", encoding="utf-8"
    )
    caller = root / "app.py"
    text = (
        "import os\nfrom relay import send\n\n\n"
        "def run():\n    send(os.getenv('CLIENT_TOKEN'))\n"
    )
    caller.write_text(text, encoding="utf-8")
    _index(ingestor, root, "client")
    vias = (
        "MATCH (a:Resource)-[r:FLOWS_TO]->(b:Resource) "
        "RETURN a.qualified_name AS src, b.qualified_name AS dst, r.via AS via"
    )
    expected = [{"src": CLIENT_TOKEN, "dst": NETWORK, "via": "body:PUT"}]
    assert ingestor.fetch_all(vias) == expected

    caller.write_text(text + "    return None\n", encoding="utf-8")
    parsers, queries = load_parsers()
    report = GraphUpdater(
        ingestor, root, parsers, queries, project_name="client"
    ).reingest([caller])
    ingestor.flush_all()
    assert "web.py" not in report.affected
    assert ingestor.fetch_all(vias) == expected
