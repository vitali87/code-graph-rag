"""Server route decorators must become endpoint Resource nodes (issue #425)."""

from __future__ import annotations

from unittest.mock import MagicMock

from codebase_rag import constants as cs
from codebase_rag.parsers.endpoints import (
    CYPHER_DELETE_RESOLVES_TO,
    CYPHER_LIVE_ENDPOINT_RESOURCES,
    CYPHER_LIVE_NETWORK_RESOURCES,
    emit_endpoints,
    link_endpoints,
    parse_route_decorator,
    url_matches_template,
)


def _net(
    url: str,
    directions: list[str] | None = None,
    caller_projects: list[str] | None = None,
) -> dict[str, object]:
    row: dict[str, object] = {
        "qualified_name": f"resource::NETWORK::{url}",
        "name": url,
        "kind": "NETWORK",
    }
    if directions is not None:
        row["directions"] = directions
    if caller_projects is not None:
        row["caller_projects"] = caller_projects
    return row


def _ep(identity: str, project: str | None = None) -> dict[str, object]:
    if project is None:
        return {
            "qualified_name": f"resource::ENDPOINT::{identity}",
            "name": identity,
            "kind": "ENDPOINT",
        }
    return {
        "qualified_name": f"resource::ENDPOINT::{project}::{identity}",
        "name": identity,
        "kind": "ENDPOINT",
        "project": project,
    }


def _link(rows: list[dict[str, object]]) -> tuple[int, MagicMock]:
    ingestor = MagicMock()
    ingestor.fetch_all.return_value = rows
    return link_endpoints(ingestor), ingestor


def test_parse_route_decorator_verbs_iterables_websocket_and_negatives() -> None:
    positives = [
        ('@app.get("/users/{id}")', [("GET", "/users/{id}")]),
        ("@router.post('/orders')", [("POST", "/orders")]),
        ('@api.put("/items/{item_id}/name")', [("PUT", "/items/{item_id}/name")]),
        ('@app.delete("/users/{id}")', [("DELETE", "/users/{id}")]),
        ('@app.patch("/users/{id}")', [("PATCH", "/users/{id}")]),
        ('@app.route("/health")', [("GET", "/health")]),
        (
            '@app.route("/users", methods=["GET", "POST"])',
            [("GET", "/users"), ("POST", "/users")],
        ),
        ("@bp.route('/login', methods=['POST'])", [("POST", "/login")]),
        ('@app.websocket("/ws")', [("WEBSOCKET", "/ws")]),
        ('@bp.route("/login", methods=("POST",))', [("POST", "/login")]),
        ('@bp.route("/login", methods={"POST"})', [("POST", "/login")]),
        (
            '@bp.route("/x", methods=("PUT", "DELETE"))',
            [("PUT", "/x"), ("DELETE", "/x")],
        ),
    ]
    for deco, expected in positives:
        assert parse_route_decorator(deco) == expected, deco

    negatives = [
        "@staticmethod",
        "@property",
        '@pytest.mark.parametrize("x", [1])',
        "@app.get",
        "@app.get()",
        '@task("/not/a/route")',
        '@app.get(prefix + "/users")',
        "@lru_cache(maxsize=128)",
    ]
    for deco in negatives:
        assert parse_route_decorator(deco) == [], deco


def test_url_matches_template_absolute_flask_and_rootful_relative() -> None:
    cases = [
        ("http://user-service:8000/users/42", "/users/{id}", True),
        ("https://api.internal/users/42", "/users/{id}", True),
        ("http://svc/users", "/users", True),
        ("http://svc/users/", "/users", True),
        ("http://svc/users/42/name", "/users/{id}", False),
        ("http://svc/orders/42", "/users/{id}", False),
        ("http://svc/users/42?verbose=1", "/users/{id}", True),
        ("http://svc/items/7/name", "/items/{item_id}/name", True),
        ("not a url", "/users/{id}", False),
        ("http://svc/", "/", True),
        ("http://svc/users/42", "/users/<int:user_id>", True),
        ("http://svc/users/42", "/users/<user_id>", True),
        ("http://svc/files/report", "/files/<path:name>", True),
        ("http://svc/users/42/x", "/users/<int:user_id>", False),
        ("/users/42", "/users/{id}", True),
        ("/users/42?verbose=1", "/users/{id}", True),
        ("/users/42/", "/users/{id}", True),
        ("/api/users", "/users", False),
        ("users/42", "/users/{id}", False),
        ("//cdn.example.com/users/42", "/users/{id}", False),
    ]
    for url, tmpl, expected in cases:
        assert url_matches_template(url, tmpl) is expected, (url, tmpl)


def test_emit_endpoints_scoped_and_plain() -> None:
    ingestor = MagicMock()
    emit_endpoints(
        ingestor,
        cs.NodeLabel.FUNCTION,
        "user-service.api.get_user",
        ['@app.get("/users/{id}")'],
    )
    ingestor.ensure_node_batch.assert_called_once_with(
        cs.NodeLabel.RESOURCE,
        {
            "qualified_name": "resource::ENDPOINT::user-service::GET /users/{id}",
            "name": "GET /users/{id}",
            "kind": "ENDPOINT",
            "project": "user-service",
        },
    )
    ingestor.ensure_relationship_batch.assert_called_once_with(
        (cs.NodeLabel.FUNCTION, "qualified_name", "user-service.api.get_user"),
        cs.RelationshipType.EXPOSES,
        (
            cs.NodeLabel.RESOURCE,
            "qualified_name",
            "resource::ENDPOINT::user-service::GET /users/{id}",
        ),
    )

    ingestor2 = MagicMock()
    emit_endpoints(
        ingestor2,
        cs.NodeLabel.FUNCTION,
        "user-service__abc.app.main.health",
        ['@app.get("/health")'],
    )
    node = ingestor2.ensure_node_batch.call_args.args[1]
    assert (
        node["qualified_name"] == "resource::ENDPOINT::user-service__abc::GET /health"
    )
    assert node["project"] == "user-service__abc"

    ingestor3 = MagicMock()
    emit_endpoints(ingestor3, cs.NodeLabel.FUNCTION, "proj.mod.fn", ["@staticmethod"])
    ingestor3.ensure_node_batch.assert_not_called()
    ingestor3.ensure_relationship_batch.assert_not_called()


def test_link_endpoints_basic_relink_and_wildcard_guards() -> None:
    # Basic match + relink deletes old RESOLVES_TO first.
    net_qn = "resource::NETWORK::http://user-service:8000/users/42"
    ep_qn = "resource::ENDPOINT::GET /users/{id}"
    created, ing = _link(
        [
            _net("http://user-service:8000/users/42"),
            _ep("GET /users/{id}"),
            _ep("POST /orders"),
        ]
    )
    assert created == 1
    ing.execute_write.assert_called_once_with(CYPHER_DELETE_RESOLVES_TO)
    ing.ensure_relationship_batch.assert_called_once_with(
        (cs.NodeLabel.RESOURCE, "qualified_name", net_qn),
        cs.RelationshipType.RESOLVES_TO,
        (cs.NodeLabel.RESOURCE, "qualified_name", ep_qn),
    )

    # Dynamic URL does not link.
    c_dyn, ing_dyn = _link([_net("<dynamic>"), _ep("GET /users/{id}")])
    assert c_dyn == 0
    ing_dyn.ensure_relationship_batch.assert_not_called()

    # All-parameter and root templates never link; literal segment still links.
    c_wild, ing_wild = _link(
        [
            _net("http://localhost:8000/docs"),
            _ep("GET /{id}/"),
            _ep("GET /<path:path>"),
            _ep("GET /docs"),
        ]
    )
    assert c_wild == 1
    assert (
        ing_wild.ensure_relationship_batch.call_args.args[2][2]
        == "resource::ENDPOINT::GET /docs"
    )

    c_root, ing_root = _link([_net("http://svc/"), _ep("GET /")])
    assert c_root == 0
    ing_root.ensure_relationship_batch.assert_not_called()

    # Live-anchor queries require active sink / EXPOSES edges and directions.
    assert "READS_FROM|WRITES_TO" in CYPHER_LIVE_NETWORK_RESOURCES
    assert "directions" in CYPHER_LIVE_NETWORK_RESOURCES
    assert "EXPOSES" in CYPHER_LIVE_ENDPOINT_RESOURCES


def test_direction_aware_linking() -> None:
    assert (
        _link(
            [_net("http://svc/orders/9", ["READS_FROM"]), _ep("DELETE /orders/{id}")]
        )[0]
        == 0
    )
    assert (
        _link([_net("http://svc/users/1", ["WRITES_TO"]), _ep("GET /users/{id}")])[0]
        == 0
    )
    assert (
        _link([_net("http://svc/orders/9", ["READS_FROM"]), _ep("GET /orders/{id}")])[0]
        == 1
    )
    assert (
        _link(
            [
                _net("http://svc/payments/5/refund", ["WRITES_TO"]),
                _ep("POST /payments/{id}/refund"),
            ]
        )[0]
        == 1
    )
    assert (
        _link(
            [
                _net("http://svc/items/7", ["READS_FROM", "WRITES_TO"]),
                _ep("GET /items/{id}"),
                _ep("PUT /items/{id}"),
            ]
        )[0]
        == 2
    )
    # Missing directions stay permissive for legacy graphs.
    assert _link([_net("http://svc/orders/9"), _ep("DELETE /orders/{id}")])[0] == 1


def test_host_aware_linking_and_legacy_hardening() -> None:
    c, ing = _link(
        [
            _net("http://payment-service:8000/health", ["READS_FROM"]),
            _ep("GET /health", "payment-service__99e"),
            _ep("GET /health", "user-service__2ad"),
        ]
    )
    assert c == 1
    assert "payment-service__99e" in ing.ensure_relationship_batch.call_args.args[2][2]

    # Underscore host matches dash project.
    assert (
        _link(
            [
                _net("http://cast_service:8000/api/v1/casts/5/", ["READS_FROM"]),
                _ep("GET /api/v1/casts/{id}/", "cast-service__1a2"),
            ]
        )[0]
        == 1
    )

    # Unmatched host fans out.
    assert (
        _link(
            [
                _net("http://localhost:8000/health", ["READS_FROM"]),
                _ep("GET /health", "payment-service__99e"),
                _ep("GET /health", "user-service__2ad"),
            ]
        )[0]
        == 2
    )

    # Host match excludes other projects' tail templates.
    c_tail, ing_tail = _link(
        [
            _net("http://user-service:8000/users/42", ["READS_FROM"]),
            _ep("GET /users/{user_id}", "user-service__2ad"),
            _ep("GET /**/users/{user_id}", "fst__be7"),
        ]
    )
    assert c_tail == 1
    assert (
        "user-service__2ad" in ing_tail.ensure_relationship_batch.call_args.args[2][2]
    )

    # Legacy project-less rows stay linkable alone and alongside a matched project.
    assert (
        _link(
            [
                _net("http://user-service:8000/health", ["READS_FROM"]),
                _ep("GET /health"),
            ]
        )[0]
        == 1
    )
    assert (
        _link(
            [
                _net("http://user-service:8000/users/42", ["READS_FROM"]),
                _ep("GET /users/{id}", "user-service__2ad"),
                _ep("GET /users/{id}"),
            ]
        )[0]
        == 2
    )

    # Double-underscore project stem keeps base name.
    c_du, ing_du = _link(
        [
            _net("http://order--worker:8000/jobs/5", ["READS_FROM"]),
            _ep("GET /jobs/{id}", "order__worker__2adc9027"),
            _ep("GET /jobs/{id}", "other__9f9f9f9f"),
        ]
    )
    assert c_du == 1
    assert (
        "order__worker__2adc9027"
        in ing_du.ensure_relationship_batch.call_args.args[2][2]
    )


def test_prefix_tolerant_suffix_linking() -> None:
    c, ing = _link(
        [
            _net("/y/some-service/review", ["WRITES_TO"]),
            _ep("POST /review", "some-service"),
        ]
    )
    assert c == 1
    assert ing.ensure_relationship_batch.call_args.kwargs.get("properties") == {
        "lead_prefix": "/y/some-service"
    }

    assert (
        _link([_net("/api/cases", ["READS_FROM"]), _ep("GET /cases", "backend")])[0]
        == 1
    )
    assert (
        _link(
            [
                _net("http://gateway/y/svc/review", ["WRITES_TO"]),
                _ep("POST /review", "svc"),
            ]
        )[0]
        == 1
    )
    # Ambiguous ties dropped; service name in lead breaks ties; bounded at 2 segments.
    assert (
        _link(
            [
                _net("/api/cases", ["READS_FROM"]),
                _ep("GET /cases", "service-a"),
                _ep("GET /cases", "service-b"),
            ]
        )[0]
        == 0
    )
    c_tie, ing_tie = _link(
        [
            _net("/y/service-b/cases", ["READS_FROM"]),
            _ep("GET /cases", "service-a"),
            _ep("GET /cases", "service-b"),
        ]
    )
    assert c_tie == 1
    assert (
        "resource::ENDPOINT::service-b::GET /cases"
        in ing_tie.ensure_relationship_batch.call_args.args[2]
    )
    assert (
        _link([_net("/a/b/c/users", ["READS_FROM"]), _ep("GET /users", "svc")])[0] == 0
    )

    # Exact match suppresses suffix candidates.
    c_ex, ing_ex = _link(
        [
            _net("http://svc/api/cases", ["READS_FROM"]),
            _ep("GET /api/cases", "svc"),
            _ep("GET /cases", "svc"),
        ]
    )
    assert c_ex == 1
    assert (
        "resource::ENDPOINT::svc::GET /api/cases"
        in ing_ex.ensure_relationship_batch.call_args.args[2]
    )
    assert not ing_ex.ensure_relationship_batch.call_args.kwargs


def test_mount_prefix_linking_and_precedence() -> None:
    c, ing = _link(
        [
            _net("/api/v1/otp/verify", ["WRITES_TO"]),
            _ep("POST /admin/api/v1/otp/verify", "gateway"),
        ]
    )
    assert c == 1
    assert ing.ensure_relationship_batch.call_args.kwargs.get("properties") == {
        "mount_prefix": "/admin"
    }

    assert (
        _link(
            [
                _net("http://gateway/api/v1/cases", ["READS_FROM"]),
                _ep("GET /admin/api/v1/cases", "gateway"),
            ]
        )[0]
        == 1
    )
    # Parameter mount, all-param tail, ambiguous mounts, and >2 segments are dropped.
    assert (
        _link([_net("/users", ["READS_FROM"]), _ep("GET /:tenant/users", "gateway")])[0]
        == 0
    )
    assert (
        _link([_net("/42", ["READS_FROM"]), _ep("GET /admin/:id", "gateway")])[0] == 0
    )
    assert (
        _link(
            [
                _net("/otp/verify", ["WRITES_TO"]),
                _ep("POST /admin/otp/verify", "service-a"),
                _ep("POST /auth/otp/verify", "service-b"),
            ]
        )[0]
        == 0
    )
    assert (
        _link([_net("/users", ["READS_FROM"]), _ep("GET /a/b/c/users", "gateway")])[0]
        == 0
    )

    # Exact match beats mount; URL suffix beats template mount.
    c_ex, ing_ex = _link(
        [
            _net("http://svc/api/users", ["READS_FROM"]),
            _ep("GET /api/users", "svc"),
            _ep("GET /admin/api/users", "svc"),
        ]
    )
    assert c_ex == 1
    assert (
        "resource::ENDPOINT::svc::GET /api/users"
        in ing_ex.ensure_relationship_batch.call_args.args[2]
    )
    assert not ing_ex.ensure_relationship_batch.call_args.kwargs

    c_suf, ing_suf = _link(
        [
            _net("/api/cases", ["READS_FROM"]),
            _ep("GET /cases", "svc"),
            _ep("GET /admin/api/cases", "svc"),
        ]
    )
    assert c_suf == 1
    assert (
        "resource::ENDPOINT::svc::GET /cases"
        in ing_suf.ensure_relationship_batch.call_args.args[2]
    )
    assert ing_suf.ensure_relationship_batch.call_args.kwargs.get("properties") == {
        "lead_prefix": "/api"
    }


def test_same_path_inferred_groups() -> None:
    c_m, ing_m = _link(
        [
            _net("/enterprises", ["READS_FROM", "WRITES_TO"]),
            _ep("GET /admin/enterprises", "gateway"),
            _ep("POST /admin/enterprises", "gateway"),
        ]
    )
    assert c_m == 2
    for call in ing_m.ensure_relationship_batch.call_args_list:
        assert call.kwargs.get("properties") == {"mount_prefix": "/admin"}

    assert (
        _link(
            [
                _net("/api/cases", ["READS_FROM", "WRITES_TO"]),
                _ep("GET /cases", "backend"),
                _ep("POST /cases", "backend"),
            ]
        )[0]
        == 2
    )

    c_dir, ing_dir = _link(
        [
            _net("/enterprises", ["READS_FROM"]),
            _ep("GET /admin/enterprises", "gateway"),
            _ep("POST /admin/enterprises", "gateway"),
        ]
    )
    assert c_dir == 1
    assert (
        "GET /admin/enterprises"
        in ing_dir.ensure_relationship_batch.call_args.args[2][2]
    )


def test_rootful_candidate_scoping() -> None:
    # Links only within caller_projects; unknown callers never fan out.
    c, ing = _link(
        [
            _net("/users/42", ["READS_FROM"], caller_projects=["frontend"]),
            _ep("GET /users/{id}", "frontend"),
            _ep("GET /users/{id}", "other"),
        ]
    )
    assert c == 1
    assert (
        "resource::ENDPOINT::frontend::GET /users/{id}"
        in ing.ensure_relationship_batch.call_args.args[2]
    )

    assert (
        _link(
            [
                _net("/users/42", ["READS_FROM"], caller_projects=[]),
                _ep("GET /users/{id}", "other"),
            ]
        )[0]
        == 0
    )
