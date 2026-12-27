"""Client URLs built from constants and concatenation link (issue #2521).

`requests.get(f"{BASE}/users/{uid}")` over a module-level `BASE` recorded
`{BASE}/users/{uid}`, and `requests.post(BASE + "/users")` or
`fetch("/orders/" + id)` recorded `<dynamic>`: both are statically
resolvable, yet neither could link to the endpoint it calls. A literal
prefix plus an expression now renders like the template-literal form does
(`/orders/{id}`), and a module-level string constant folds into the URL.
"""

from __future__ import annotations

from pathlib import Path
from unittest.mock import MagicMock

import pytest

from codebase_rag import constants as cs
from codebase_rag.capture import resolve_capture
from codebase_rag.graph_updater import GraphUpdater
from codebase_rag.parser_loader import load_parsers
from codebase_rag.parsers.endpoints import url_matches_template
from codebase_rag.parsers.io_access.constants import DYNAMIC_TARGET

_CAPTURE_IO = resolve_capture([cs.CaptureGroup.IO.value])
_ACCESS_RELS = {
    cs.RelationshipType.READS_FROM.value,
    cs.RelationshipType.WRITES_TO.value,
}


def _accesses(
    tmp_path: Path, files: dict[str, str], language: str, kind: str = "NETWORK"
) -> dict[str, set[tuple[str, str]]]:
    # caller leaf name -> {(relationship, resource identity)} for one kind
    parsers, queries = load_parsers()
    if language not in parsers:
        pytest.skip(f"{language} parser not available")
    for rel, content in files.items():
        path = tmp_path / rel
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(content, encoding="utf-8")
    mock = MagicMock()
    GraphUpdater(
        ingestor=mock,
        repo_path=tmp_path,
        parsers=parsers,
        queries=queries,
        capture=_CAPTURE_IO,
    ).run()
    marker = f"resource::{kind}::"
    out: dict[str, set[tuple[str, str]]] = {}
    for call in mock.ensure_relationship_batch.call_args_list:
        rel = str(call.args[1])
        target_qn = call.args[2][2]
        if rel not in _ACCESS_RELS or not target_qn.startswith(marker):
            continue
        caller_qn = str(call.args[0][2])
        # A rootful URL's resource is scoped to the project requesting it
        # (issue #3190); what is folded here is the URL itself.
        scope = f"{caller_qn.split('.', 1)[0]}::"
        identity = target_qn.removeprefix(marker).removeprefix(scope)
        out.setdefault(caller_qn.rsplit(".", 1)[-1], set()).add((rel, identity))
    return out


def _urls(accesses: dict[str, set[tuple[str, str]]], caller: str) -> set[str]:
    return {url for _rel, url in accesses.get(caller, set())}


_ISSUE_CLIENT = (
    "import requests\n\n"
    'BASE = "http://localhost:5000"\n\n\n'
    "def fetch_user(uid):\n"
    '    return requests.get(f"{BASE}/users/{uid}").json()\n\n\n'
    "def make_user():\n"
    '    return requests.post(BASE + "/users", json={})\n'
)

_ISSUE_WEB = (
    "export async function loadOrder(id) {\n"
    "  const r = await fetch(`/orders/${id}`);\n"
    "  return r.json();\n"
    "}\n"
    "export function removeOrder(id) {\n"
    '  return fetch("/orders/" + id, { method: "DELETE" });\n'
    "}\n"
)


def test_python_url_folding(tmp_path: Path) -> None:
    cases = [
        (
            "issue",
            {"client/client.py": _ISSUE_CLIENT},
            "fetch_user",
            {"http://localhost:5000/users/{uid}"},
        ),
        (
            "concat",
            {
                "client.py": (
                    "import requests\n\n\n"
                    "def get_order(order_id):\n"
                    '    return requests.get("/orders/" + str(order_id) + "/items")\n'
                )
            },
            "get_order",
            {"/orders/{str(order_id)}/items"},
        ),
        (
            "kwarg",
            {
                "client.py": (
                    "import requests\n\n"
                    'BASE = "http://orders:8000"\n\n\n'
                    "def ping():\n"
                    '    return requests.get(url=BASE + "/health")\n'
                )
            },
            "ping",
            {"http://orders:8000/health"},
        ),
        (
            "chained",
            {
                "client.py": (
                    "import requests\n\n"
                    'HOST = "http://localhost:5000"\n'
                    'API = HOST + "/api/v1"\n\n\n'
                    "def list_users():\n"
                    '    return requests.get(f"{API}/users")\n'
                )
            },
            "list_users",
            {"http://localhost:5000/api/v1/users"},
        ),
        (
            "plain",
            {
                "client.py": (
                    "import requests\n\n\n"
                    "def health():\n"
                    '    return requests.get("http://svc:8000/health")\n'
                )
            },
            "health",
            {"http://svc:8000/health"},
        ),
        (
            "named_import",
            {
                "settings.py": "TIMEOUT = 5\n",
                "client.py": (
                    "import requests\n"
                    "from settings import TIMEOUT\n\n"
                    'BASE = "http://localhost:5000"\n\n\n'
                    "def get_users():\n"
                    '    return requests.get(BASE + "/users", timeout=TIMEOUT)\n'
                ),
            },
            "get_users",
            {"http://localhost:5000/users"},
        ),
    ]
    for name, files, caller, expected in cases:
        accesses = _accesses(tmp_path / name, files, "python")
        assert _urls(accesses, caller) == expected, name
        if name == "issue":
            assert accesses["make_user"] == {
                (cs.RelationshipType.WRITES_TO.value, "http://localhost:5000/users")
            }


def test_js_and_ts_url_folding(tmp_path: Path) -> None:
    web = _accesses(tmp_path / "web", {"node/web.js": _ISSUE_WEB}, "javascript")
    assert _urls(web, "removeOrder") == {"/orders/{id}"}
    assert _urls(web, "loadOrder") == {"/orders/{id}"}

    const_js = _accesses(
        tmp_path / "const_js",
        {
            "web.js": (
                'const API = "http://orders:3000";\n'
                "export function loadOrder(id) {\n"
                "  return fetch(`${API}/orders/${id}`);\n"
                "}\n"
                "export function cancel(id) {\n"
                '  return fetch(API + "/orders/" + id + "/cancel", { method: "POST" });\n'
                "}\n"
            )
        },
        "javascript",
    )
    assert _urls(const_js, "loadOrder") == {"http://orders:3000/orders/{id}"}
    assert _urls(const_js, "cancel") == {"http://orders:3000/orders/{id}/cancel"}

    ts = _accesses(
        tmp_path / "ts",
        {
            "web.ts": (
                'export const API: string = "http://orders:3000";\n'
                "export async function list(): Promise<Response> {\n"
                '  return fetch(API + "/orders");\n'
                "}\n"
            )
        },
        "typescript",
    )
    assert _urls(ts, "list") == {"http://orders:3000/orders"}

    for name, src in (
        (
            "let_binding",
            'let API = "http://orders:3000";\n'
            'export function list() {\n  return fetch(API + "/orders");\n}\n',
        ),
        (
            "shadowed_param",
            'const API = "http://orders:3000";\n'
            "export function list(API) {\n  return fetch(`${API}/orders`);\n}\n",
        ),
    ):
        acc = _accesses(tmp_path / name, {"web.js": src}, "javascript")
        assert _urls(acc, "list") == {"{API}/orders"}, name


def test_unresolved_and_non_url_expressions_do_not_fold(tmp_path: Path) -> None:
    param_acc = _accesses(
        tmp_path / "param",
        {
            "client.py": (
                "import requests\n\n\n"
                "def get_users(base):\n"
                '    return requests.get(base + "/users")\n'
            )
        },
        "python",
    )
    param_urls = _urls(param_acc, "get_users")
    assert param_urls == {"{base}/users"}
    assert not any(url_matches_template(url, "/users") for url in param_urls)

    shadowed = _accesses(
        tmp_path / "shadow",
        {
            "client.py": (
                "import requests\n\n"
                'BASE = "http://localhost:5000"\n\n\n'
                "def get_users(BASE):\n"
                '    return requests.get(BASE + "/users")\n\n\n'
                "def get_orders():\n"
                '    BASE = "http://orders:9000"\n'
                '    return requests.get(f"{BASE}/orders")\n'
            )
        },
        "python",
    )
    assert _urls(shadowed, "get_users") == {"{BASE}/users"}
    assert _urls(shadowed, "get_orders") == {"{BASE}/orders"}

    rebound = _accesses(
        tmp_path / "rebound",
        {
            "client.py": (
                "import requests\n\n"
                'BASE = "http://localhost:5000"\n'
                'BASE = "http://localhost:6000"\n\n\n'
                "def get_users():\n"
                '    return requests.get(BASE + "/users")\n'
            )
        },
        "python",
    )
    assert _urls(rebound, "get_users") == {"{BASE}/users"}

    for idx, client in enumerate(
        (
            "import requests\nfrom settings import *\n\n\n"
            'def get_users():\n    return requests.get(BASE + "/users")\n\n\n'
            'get_users()\nBASE = "/other"\n',
            'import requests\n\nBASE = "/other"\n'
            "try:\n    from settings import *\nexcept ImportError:\n    pass\n\n\n"
            'def get_users():\n    return requests.get(BASE + "/users")\n',
        )
    ):
        acc = _accesses(
            tmp_path / f"star_{idx}",
            {"settings.py": 'BASE = "/imported"\n', "client.py": client},
            "python",
        )
        assert _urls(acc, "get_users") == {"{BASE}/users"}, idx

    conv = _accesses(
        tmp_path / "conv",
        {
            "client.py": (
                'import requests\n\nBASE = "http://localhost:5000"\n\n\n'
                'def debug():\n    return requests.get(f"{BASE!r}/users")\n'
            )
        },
        "python",
    )
    assert _urls(conv, "debug") == {"{BASE!r}/users"}

    dyn = _accesses(
        tmp_path / "dyn",
        {
            "client.py": (
                "import requests\n\n\n"
                "def get(base, path):\n    return requests.get(base + path)\n"
            )
        },
        "python",
    )
    assert _urls(dyn, "get") == {DYNAMIC_TARGET}

    file_acc = _accesses(
        tmp_path / "file",
        {
            "loader.py": (
                'DATA = "/var/data"\n\n\n'
                'def load():\n    with open(DATA + "/seed.json") as fh:\n'
                "        return fh.read()\n"
            )
        },
        "python",
        kind="FILE",
    )
    assert _urls(file_acc, "load") == {DYNAMIC_TARGET}


def test_python_constant_client_urls(tmp_path: Path) -> None:
    accesses = _accesses(
        tmp_path,
        {
            "settings.py": """API_URL = "http://inventory:9000"
""",
            "app.py": """import requests, httpx, os
from settings import API_URL as INVENTORY
BASE = "https://api.stripe.com"
PAYMENTS = os.environ.get("PAYMENTS_URL", "http://payments:8080")
api = httpx.Client(base_url=INVENTORY)
def charge(): return requests.post(f"{BASE}/v1/charges")
def refund(rid): return requests.post(BASE + "/v1/refunds/" + rid)
def health(): return httpx.Client(base_url="http://inventory:9000").get("/health")
def imported(): return requests.get(INVENTORY + "/status")
def stock(): return api.get("/stock")
def orders(oid):
    c = httpx.Client(base_url=BASE + "/v1")
    return c.get(f"/orders/{oid}")
def pay(): return requests.post(f"{PAYMENTS}/pay")
""",
        },
        "python",
    )
    assert _urls(accesses, "charge") == {"https://api.stripe.com/v1/charges"}
    assert _urls(accesses, "refund") == {"https://api.stripe.com/v1/refunds/{rid}"}
    assert _urls(accesses, "pay") == {"{PAYMENTS}/pay"}
    assert _urls(accesses, "health") == {"http://inventory:9000/health"}
    assert _urls(accesses, "stock") == {"http://inventory:9000/stock"}
    assert _urls(accesses, "imported") == {"http://inventory:9000/status"}
    assert _urls(accesses, "orders") == {"https://api.stripe.com/v1/orders/{oid}"}


def test_javascript_constant_client_urls(tmp_path: Path) -> None:
    accesses = _accesses(
        tmp_path,
        {
            "config.js": """export const API = "https://api.github.com";
""",
            "web.js": """import { API as HOST } from "./config";
import axios from "axios";
const git = axios.create({baseURL: HOST + "/v1/"});
export function repos(user) { return fetch(`${HOST}/users/${user}/repos`); }
export function branch(n) { return git.get("/branch/" + n); }
export function local() {
    const service = axios.create({baseURL: "https://local"});
    return service.post("/resource", {});
}
""",
        },
        "javascript",
    )
    assert _urls(accesses, "repos") == {"https://api.github.com/users/{user}/repos"}
    assert _urls(accesses, "branch") == {"https://api.github.com/v1/branch/{n}"}
    assert _urls(accesses, "local") == {"https://local/resource"}


def test_go_constant_client_urls(tmp_path: Path) -> None:
    accesses = _accesses(
        tmp_path,
        {
            "metrics.go": """package metrics
import "net/http"
const metricsURL = "http://metrics:9090/api/v1/query"
const (
    root = `http://metrics:9090`
    base = root + "/api"
)
func Scrape() { http.Get(metricsURL) }
func Detail(id string) { http.Get(base + "/stats/" + id) }
func Send(id string) {
    req, _ := http.NewRequest("GET", base + "/jobs/" + id, nil)
    http.DefaultClient.Do(req)
}
""",
        },
        "go",
    )
    assert _urls(accesses, "Scrape") == {"http://metrics:9090/api/v1/query"}
    assert _urls(accesses, "Detail") == {"http://metrics:9090/api/stats/{id}"}
    assert _urls(accesses, "Send") == {"http://metrics:9090/api/jobs/{id}"}


def test_client_base_cannot_override_an_absolute_url_or_supply_an_unknown_path(
    tmp_path: Path,
) -> None:
    accesses = _accesses(
        tmp_path,
        {
            "calls.py": """import httpx
client = httpx.AsyncClient(base_url="https://api.example/v1")
async def direct(): return await client.get("https://other.example/status")
async def variable(url): return await client.get(url)
async def relative(uid): return await client.request("GET", url=f"/users/{uid}")
async def rebound(client): return await client.get("/not-ours")
"""
        },
        "python",
    )
    assert _urls(accesses, "direct") == {"https://other.example/status"}
    assert _urls(accesses, "relative") == {"https://api.example/v1/users/{uid}"}
    assert _urls(accesses, "variable") == {DYNAMIC_TARGET}
    assert not _urls(accesses, "rebound")


def test_imported_constant_keeps_shadow_and_dynamic_guards(tmp_path: Path) -> None:
    py = _accesses(
        tmp_path / "py",
        {
            "config.py": """import os
HOST = "https://unsafe.example"
OTHER = os.environ.get("URL", "https://fallback.example")
X = "https://one"
X = "https://two"
""",
            "main.py": """from config import HOST, OTHER, X
import httpx
def shadow(HOST): return httpx.get(f"{HOST}/health")
def env(): return httpx.get(OTHER + "/path")
def multiple(): return httpx.get(X)
""",
        },
        "python",
    )
    assert _urls(py, "shadow") == {"{HOST}/health"}
    assert _urls(py, "env") == {"{OTHER}/path"}
    assert _urls(py, "multiple") == {DYNAMIC_TARGET}
    js = _accesses(
        tmp_path / "ts",
        {
            "config.ts": 'export const HOST = "https://unsafe.example";\n',
            "client.ts": """import { HOST } from "./config";
export function shadow(HOST: string) { return fetch(HOST + "/health"); }
""",
        },
        "typescript",
    )
    assert _urls(js, "shadow") == {"{HOST}/health"}


def test_go_shadowed_const_and_an_unsent_request(tmp_path: Path) -> None:
    accesses = _accesses(
        tmp_path,
        {
            "client.go": """package client
import "net/http"
const host = "https://api.example"
func Load(host string) { http.Get(host + "/items") }
func Build() { http.NewRequest("GET", host + "/items", nil) }
"""
        },
        "go",
    )
    assert _urls(accesses, "Load") == {"{host}/items"}
    assert not _urls(accesses, "Build")


def test_java_class_constant_url(tmp_path: Path) -> None:
    accesses = _accesses(
        tmp_path,
        {
            "Api.java": """import java.net.URL;
public class Api {
    static final String BASE = "https://java.example";
    public void read(String id) throws Exception {
        URL url = new URL(BASE + "/jobs/" + id);
        url.openStream();
    }
}
"""
        },
        "java",
    )
    assert _urls(accesses, "read(String)") == {"https://java.example/jobs/{id}"}


def test_c_sharp_class_constant_url(tmp_path: Path) -> None:
    accesses = _accesses(
        tmp_path,
        {
            "Client.cs": """using System.Net.Http;
class Client {
    const string Host = "https://cs.example";
    void Read(string id) {
        var client = new HttpClient();
        client.GetAsync(Host + "/jobs/" + id);
    }
}
"""
        },
        "c_sharp",
    )
    assert _urls(accesses, "Read(string)") == {"https://cs.example/jobs/{id}"}


def test_url_client_scope_and_explicit_overrides(tmp_path: Path) -> None:
    js = _accesses(
        tmp_path / "js",
        {
            "client.js": """import axios from "axios";
const baseURL = "https://service";
const api = axios.create({baseURL});
const uncertain = axios.create({baseURL, ...opts});
function ok() { return api.get("ok"); }
function override() { return api.get("https://other.example/items"); }
function options() { return uncertain.get("items"); }
function shadow(apiProxy) { return apiProxy.get("/not-the-api"); }
function define() { const hidden = axios.create({baseURL}); }
function use() { return hidden.get("no"); }
"""
        },
        "javascript",
    )
    assert _urls(js, "ok") == {"https://service/ok"}
    assert _urls(js, "override") == {"https://other.example/items"}
    assert _urls(js, "options") == {"<dynamic>"}
    assert not _urls(js, "use") | _urls(js, "shadow")


def test_go_request_requires_http_client_and_the_original_request(
    tmp_path: Path,
) -> None:
    accesses = _accesses(
        tmp_path,
        {
            "client.go": """package client
import h "net/http"
import "context"
const jobs = "https://jobs.example"
func Post(client *h.Client, ctx context.Context) {
    req, _ := h.NewRequestWithContext(ctx, h.MethodPost, jobs + "/new", nil)
    client.Do(req)
}
func Read() {
    c := &h.Client{}
    req, _ := h.NewRequest("GET", jobs, nil)
    c.Do(req)
}
func Changed(r *h.Request) {
    req, _ := h.NewRequest("GET", jobs, nil)
    req = r
    h.DefaultClient.Do(req)
}
type Fake struct{}
func (f Fake) Do(r *h.Request) {}
func Other(c Fake) {
    req, _ := h.NewRequest("GET", jobs, nil)
    c.Do(req)
}
"""
        },
        "go",
    )
    assert accesses.get("Post") == {("WRITES_TO", "https://jobs.example/new")}
    assert accesses.get("Read") == {("READS_FROM", "https://jobs.example")}
    assert not _urls(accesses, "Changed") | _urls(accesses, "Other")


def test_axios_factory_must_name_the_import(tmp_path: Path) -> None:
    js = _accesses(
        tmp_path,
        {
            "custom.js": """function make(axios) {
    const c = axios.create({baseURL: "https://not-axios.example"});
    return c.get("/unknown");
}
"""
        },
        "javascript",
    )
    assert not _urls(js, "make")


def test_axios_clients_without_a_base_send_absolute_urls(tmp_path: Path) -> None:
    js = _accesses(
        tmp_path,
        {
            "client.js": """import axios from "axios";
const plain = axios.create();
const timed = axios.create({timeout: 5});
const given = axios.create(settings);
function absolute() { return plain.get("https://svc/items"); }
function based() { return timed.get("/items", {baseURL: "https://svc"}); }
function unread() { return given.post("https://svc/jobs", {}); }
function relative() { return plain.get("/items"); }
"""
        },
        "javascript",
    )
    assert _urls(js, "absolute") == {"https://svc/items"}
    assert _urls(js, "based") == {"https://svc/items"}
    assert _urls(js, "unread") == {"https://svc/jobs"}
    assert _urls(js, "relative") == {"<dynamic>"}


def test_axios_request_config_and_changed_defaults(tmp_path: Path) -> None:
    js = _accesses(
        tmp_path,
        {
            "client.js": """import axios from "axios";
const api = axios.create({baseURL: "https://svc/v1"});
const edited = axios.create({baseURL: "https://svc/v1"});
edited.defaults.baseURL = "https://svc/v2";
function post(payload) { api.post("/jobs", payload, {baseURL: "https://svc/v2"}); }
function read() { api.get("/jobs", {"baseURL": "https://other"}); }
function remove() { api.delete("/jobs", {baseURL: "https://svc/v3"}); }
function send() { api.put("/jobs", {baseURL: "https://data"}); }
function unknown(opts) { api.patch("/jobs", {}, {...opts}); }
function untouched() { api.get("/jobs", {timeout: 5}); }
function changed() { edited.post("/jobs", {}); }
function overridden() { edited.post("/jobs", {}, {baseURL: "https://other"}); }
"""
        },
        "javascript",
    )
    assert _urls(js, "post") == {"https://svc/v2/jobs"}
    assert _urls(js, "read") == {"https://other/jobs"}
    assert _urls(js, "remove") == {"https://svc/v3/jobs"}
    assert _urls(js, "send") == _urls(js, "untouched") == {"https://svc/v1/jobs"}
    assert _urls(js, "unknown") == _urls(js, "changed") == {DYNAMIC_TARGET}
    assert _urls(js, "overridden") == {"https://other/jobs"}
