"""File-system routes with real module names, handler lookup and capture (#3185)."""

from pathlib import Path

import pytest

from codebase_rag.capture import resolve_capture
from codebase_rag.graph_updater import GraphUpdater
from codebase_rag.parser_loader import load_parsers
from codebase_rag.parsers.endpoints import _EndpointIndex, url_matches_template
from codebase_rag.tests.test_go_engine_index import _embedded_graph
from codebase_rag.tests.test_route_call_endpoints import _endpoint, _run


def test_next_routes_and_normal_registrations(tmp_path: Path) -> None:
    files = {
        "package.json": '{"dependencies":{"next":"15"}}',
        "src/app/(main)/api/users/route.ts": (
            "export async function GET(){}\nexport const POST = async () => 1"
        ),
        "src/app/api/users/[id]/route.ts": "export function GET(){}",
        "src/app/llm/[[...slug]]/route.ts": "export const {GET, set: PUT} = factory()",
        "src/app/rss.xml/route.ts": "function feed(){} export {feed as GET}",
        "src/pages/api/hello/index.ts": "export default function hello(){}",
        "src/pages/api/[...path].js": "const serve = () => {}; export default serve",
        "server.js": "function health(){}; app.get('/health', health)",
        "app/_private/route.ts": "export function GET(){}",
        "app/@modal/route.ts": "export function GET(){}",
        "app/test/route.ts": "export function GET(){}",
        "app/literal/route.ts": "export const GET = 20; export const POST = false",
        "pages/api/data.ts": "export default { data: [] }",
        "app/not/page.ts": "export function POST(){}",
        "app/bad/route.ts": "function POST(){}; export type { GET } from './other'",
        "pages/api/helper.ts": "export const helper = 1",
        "pages/api/types.d.ts": "export default function handler(): void",
    }
    edges = _run(tmp_path, files, "typescript")
    assert _endpoint(edges, ".route.GET", "GET /api/users")
    assert _endpoint(edges, ".route.POST", "POST /api/users")
    assert _endpoint(edges, ".route.GET", "GET /api/users/{id}")
    assert _endpoint(edges, ".route.feed", "GET /rss.xml")
    assert _endpoint(edges, ".hello", "ANY /api/hello")
    assert _endpoint(edges, ".serve", "ANY /api/{...path}")
    assert _endpoint(edges, ".health", "GET /health")
    assert {(label, identity) for label, _, identity in edges if "llm" in identity} == {
        ("Module", "GET /llm/{...slug?}"),
        ("Module", "PUT /llm/{...slug?}"),
    }
    assert len(edges) == 9


def test_config_is_local_to_each_app(tmp_path: Path) -> None:
    files = {
        "a/next.config.ts": (
            "const cfg = {basePath: '/a'} satisfies NextConfig; export default cfg"
        ),
        "b/next.config.js": "module.exports = {basePath: '/b'}",
        "c/next.config.js": "module.exports = {basePath: getPrefix()}",
        "d/next.config.mjs": "// basePath: '/comment'\nexport default {}",
    }
    for app in "abcde":
        files[f"{app}/app/users/route.ts"] = "export function GET(){}"
    edges = _run(tmp_path, files, "typescript")
    assert sorted(e for _, _, e in edges) == [
        "GET /**/users",
        "GET /a/users",
        "GET /b/users",
        "GET /users",
    ]


def test_other_frameworks(tmp_path: Path) -> None:
    files = {
        "s/svelte.config.js": "",
        "s/src/routes/(private)/posts/[id]/+server.ts": "export const PATCH = () => {}",
        "n/nuxt.config.ts": "",
        "n/server/api/users/[id].get.ts": "export default defineEventHandler(() => 1)",
        "n/server/api/health/index.js": "export default function health(){}",
        "n/server/api/fake.ts": "export function POST(){}",
        "r/package.json": '{"devDependencies":{"@remix-run/dev":"2"}}',
        "r/app/routes/_auth.users.$id.tsx": (
            "export function loader(){}; export const action = () => {}"
        ),
        "r/app/routes/_index/route.tsx": "export function loader(){}",
        "a/astro.config.mjs": "",
        "a/src/pages/posts/[id].json.ts": "export function GET(){}",
        "e/src/routes/x/+server.ts": "export const GET = () => {}",
    }
    edges = _run(tmp_path, files, "typescript")
    assert _endpoint(edges, ".PATCH", "PATCH /posts/{id}")
    assert _endpoint(edges, ".health", "ANY /api/health")
    assert _endpoint(edges, ".loader", "GET /users/{id}")
    for method in ("POST", "PUT", "PATCH", "DELETE"):
        assert _endpoint(edges, ".action", f"{method} /users/{{id}}")
    assert _endpoint(edges, ".loader", "GET /")
    assert _endpoint(edges, ".GET", "GET /posts/{id}.json")
    assert _endpoint(edges, ".get", "GET /api/users/{id}")
    assert len(edges) == 10


@pytest.mark.parametrize(
    ("tail", "required", "optional"),
    [("", False, True), ("/a", True, True), ("/a/b?q=1", True, True)],
)
def test_client_catch_all_matches(tail: str, required: bool, optional: bool) -> None:
    for template, expected in (
        ("/llm/{...slug}", required),
        ("/llm/{...slug?}", optional),
    ):
        index = _EndpointIndex({"route": (f"GET {template}", "web")})
        for path, match in (("/llm" + tail, expected), ("/other" + tail, False)):
            assert url_matches_template(path, template) is match
            assert (
                bool(index.match(path, frozenset(), frozenset({"web"})).exact) is match
            )


def test_file_suffix_and_unknown_prefix() -> None:
    for template, paths, misses in (
        ("/posts/{id}.json", ["/posts/a.json"], ["/posts/a.html", "/posts/.json"]),
        ("/**/llm/{...slug?}", ["/llm", "/a/llm/1/2"], ["/a/other/1"]),
    ):
        index = _EndpointIndex({"match": (f"GET {template}", "web")})
        for path in paths + misses:
            assert url_matches_template(path, template) == (path in paths)
            assert bool(index.match(path, frozenset(), frozenset({"web"})).exact) == (
                path in paths
            )


def test_svelte_optional_segments(tmp_path: Path) -> None:
    edges = _run(
        tmp_path,
        {
            "svelte.config.js": "",
            "src/routes/[[lang]]/api/users/+server.ts": "export function GET(){}",
        },
        "typescript",
    )
    assert _endpoint(edges, ".GET", "GET /api/users")
    assert _endpoint(edges, ".GET", "GET /{lang}/api/users")
    assert len(edges) == 2


def test_mixed_segment_matches_in_both_directions() -> None:
    template = "/api/user-{id}.json"
    index = _EndpointIndex({"route": (f"GET {template}", "web")})
    for value in ("user-42.json", "user-.json", "admin-42.json", "user-42.txt"):
        path = "/api/" + value
        expected = value == "user-42.json"
        assert url_matches_template(path, template) == expected
        assert (
            bool(index.match(path, frozenset(), frozenset({"web"})).exact) == expected
        )


def test_scoped_next_config_edit_refreshes_routes(tmp_path: Path) -> None:
    root = tmp_path / "web"
    route = root / "app" / "status" / "route.ts"
    route.parent.mkdir(parents=True)
    route.write_text("export function GET(){}")
    config = root / "next.config.js"
    config.write_text("module.exports = { basePath: '/v1' }")
    parsers, queries = load_parsers()
    with _embedded_graph(tmp_path / "web.sqlite") as store:

        def endpoints() -> set[str]:
            return {
                str(row["qn"]).split("::")[-1]
                for row in store.fetch_all(
                    "MATCH ()-[:EXPOSES]->(r:Resource) RETURN r.qualified_name AS qn"
                )
            }

        updater = GraphUpdater(
            store, root, parsers, queries, capture=resolve_capture(["io"])
        )
        updater.run()
        assert endpoints() == {"GET /v1/status"}
        config.write_text("module.exports = { basePath: '/v2' }")
        updater.reingest(["next.config.js"])
        assert endpoints() == {"GET /v2/status"}
