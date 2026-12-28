from unittest.mock import MagicMock, patch

from codebase_rag.parsers import endpoints as ep


def _links(
    templates: dict[str, tuple[str, str | None]], url: str, project: str = "app"
) -> set[tuple[str, str, str]]:
    writer = MagicMock()
    count = ep.link_endpoint_resources(
        writer, {"n": (url, frozenset(), frozenset({project}))}, templates
    )
    actual: set[tuple[str, str, str]] = set()
    for call in writer.ensure_relationship_batch.call_args_list:
        props: dict[str, str] = call.kwargs.get("properties", {})
        key, lead = next(iter(props.items()), ("", ""))
        actual.add((call.args[2][2], key, lead))
    assert count == len(actual)
    return actual


def test_parse_each_url_once_and_skip_unrelated_routes() -> None:
    size = 120
    templates: dict[str, tuple[str, str | None]] = {
        f"e{i}": (f"GET /api/items/{i}/:id", "inventory__0123") for i in range(size)
    }
    networks: dict[str, tuple[str, frozenset[str], frozenset[str]]] = {
        f"n{i}": (
            f"http://localhost/api/items/{i}/7",
            frozenset({"READS_FROM"}),
            frozenset(),
        )
        for i in range(size)
    }
    with (
        patch.object(ep, "urlparse", wraps=ep.urlparse) as parse,
        patch.object(
            ep, "_direction_compatible", wraps=ep._direction_compatible
        ) as directions,
        patch.object(ep, "_project_stem", wraps=ep._project_stem) as stem,
    ):
        assert ep.link_endpoint_resources(MagicMock(), networks, templates) == size
    assert parse.call_count <= size
    assert directions.call_count <= size
    assert stem.call_count <= size


def test_a_host_with_no_matching_paths_still_scopes_the_search() -> None:
    templates: dict[str, tuple[str, str | None]] = {
        "pin": ("POST /{id}", "a_service__abc"),
        "other": ("GET /health", "b"),
        "legacy": ("GET /health", None),
    }
    assert _links(templates, "https://a-service/health") == {("legacy", "", "")}
    assert _links(templates, "/health") == {("legacy", "", "")}
    assert _links(templates, "http://unknown/health") == {
        ("legacy", "", ""),
        ("other", "", ""),
    }


def test_parameter_and_literal_branches_both_survive_unknown_leads() -> None:
    templates: dict[str, tuple[str, str | None]] = {
        "param": ("GET /a/:id", "app"),
        "exact": ("POST /a/b", "app"),
        "tail": ("GET /**/<path>/b", "app"),
        "catch": ("GET /**/{id}", "app"),
        "lead": ("GET /b", "app"),
    }
    assert _links(templates, "/a/b?q=1") == {
        ("exact", "", ""),
        ("param", "", ""),
        ("tail", "", ""),
    }
    assert _links(templates, "/w/x/y/z/b") == {("tail", "", "")}


def test_scoped_inference_precedes_widening_and_mounts_need_literal_tails() -> None:
    templates: dict[str, tuple[str, str | None]] = {
        "remote": ("GET /items/:id", "other"),
        "own": ("GET /admin/items/:id", "app"),
        "empty": ("GET /mount/:id", "app"),
        "param_mount": ("GET /:tenant/items/:id", "app"),
    }
    assert _links(templates, "/items/1") == {("own", "mount_prefix", "/admin")}
    assert _links(templates, "/y/other/items/1") == {
        ("param_mount", "lead_prefix", "/y")
    }
    assert _links(templates, "/y/other/items/1", project="web") == {
        ("remote", "lead_prefix", "/y/other")
    }
    assert not _links(templates, "/1")
    assert not _links(templates, "//other/items/1")


def test_an_unknown_segment_in_a_route_never_stands_for_a_parameter() -> None:
    templates: dict[str, tuple[str, str | None]] = {
        "unknown": ("GET /<dynamic>/items", "app"),
        "tail": ("GET /<dynamic>/items/:id", "app"),
        "joined": ("GET /<dynamic>admin/users", "app"),
        "known": ("GET /<shop>/items", "app"),
    }
    assert _links(templates, "/a/items") == {("known", "", "")}
    assert _links(templates, "/items/7") == set()
    assert _links(templates, "/users") == set()
