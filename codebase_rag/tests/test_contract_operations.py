# Contract-file anchoring (issue #912, phase 2). In a contract-first repo the
# client stub and the server handler are both GENERATED, share no symbol, and
# often no URL literal either, so the only thing that names the operation both
# sides implement is the contract: an OpenAPI `operationId` or a protobuf
# `rpc`. Each becomes one CONTRACT resource, and the artefacts already in the
# graph resolve into it.
from __future__ import annotations

import importlib.util
import json
import os
from pathlib import Path

import pytest

from codebase_rag.parsers.contracts import (
    ContractOperation,
    discover_contract_operations,
)

_OPENAPI = {
    "openapi": "3.0.0",
    "info": {"title": "Things API", "version": "1.0.0"},
    "paths": {
        "/v2/things": {
            "post": {"operationId": "createThing", "responses": {}},
            "get": {"operationId": "listThings", "responses": {}},
        },
        "/v2/things/{thingId}": {
            "get": {"operationId": "getThing", "responses": {}},
            "parameters": [{"name": "thingId", "in": "path"}],
        },
    },
}

_PROTO = (
    'syntax = "proto3";\n\n'
    "package things.v1;\n\n"
    "// Interface exported by the server.\n"
    "service ThingService {\n"
    "    rpc CreateThing(CreateThingRequest) returns (CreateThingResponse) {}\n"
    "    rpc GetThing(GetThingRequest) returns (GetThingResponse) {}\n"
    "}\n\n"
    "message CreateThingRequest {\n    string name = 1;\n}\n"
)


def _write(tmp_path: Path, files: dict[str, str]) -> Path:
    for rel, content in files.items():
        p = tmp_path / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(content, encoding="utf-8")
    return tmp_path


def test_openapi_discovery_filtering_and_prefixes(tmp_path: Path) -> None:
    r1 = _write(tmp_path / "json", {"schemas/things.json": json.dumps(_OPENAPI)})
    spec = r1 / "schemas/things.json"
    assert set(discover_contract_operations(r1)) == {
        ContractOperation("schemas/things", "createThing", "POST", "/v2/things", spec),
        ContractOperation("schemas/things", "listThings", "GET", "/v2/things", spec),
        ContractOperation(
            "schemas/things", "getThing", "GET", "/v2/things/{thingId}", spec
        ),
    }

    if importlib.util.find_spec("yaml") is not None:
        ry = _write(
            tmp_path / "yaml",
            {
                "schemas/things.yaml": (
                    "openapi: 3.0.0\npaths:\n  /v2/things:\n    post:\n"
                    "      operationId: createThing\n"
                )
            },
        )
        assert discover_contract_operations(ry) == [
            ContractOperation(
                "schemas/things",
                "createThing",
                "POST",
                "/v2/things",
                ry / "schemas/things.yaml",
            )
        ]

    # Missing operationId, non-spec JSON, and ignored directories yield nothing.
    r_empty = _write(
        tmp_path / "empty",
        {
            "schemas/noid.json": json.dumps(
                {"openapi": "3.0.0", "paths": {"/v2/things": {"get": {"tags": ["x"]}}}}
            ),
            "package.json": json.dumps({"name": "x", "paths": {"/a": {"get": {}}}}),
            "tsconfig.json": json.dumps({"compilerOptions": {}}),
            "node_modules/pkg/openapi.json": json.dumps(_OPENAPI),
        },
    )
    assert discover_contract_operations(r_empty) == []

    # Colliding RPC and HTTP operation names sort without crashing.
    r_col = _write(
        tmp_path / "collide",
        {
            "Foo.proto": "service Foo {\n    rpc Bar(A) returns (B);\n}\n",
            "Foo.json": json.dumps(
                {
                    "openapi": "3.0.0",
                    "paths": {"/bar": {"get": {"operationId": "Bar"}}},
                }
            ),
        },
    )
    assert len(discover_contract_operations(r_col)) == 2

    # Same filename in two directories stays distinct.
    minimal = {
        "openapi": "3.0.0",
        "paths": {"/things": {"get": {"operationId": "listThings"}}},
    }
    r_ver = _write(
        tmp_path / "vers",
        {
            "v1/openapi.json": json.dumps(minimal),
            "v2/openapi.json": json.dumps(minimal),
        },
    )
    assert len({op.contract for op in discover_contract_operations(r_ver)}) == 2

    # basePath, agreeing server prefixes, and disagreeing servers.
    for name, fname, body, expected_path in (
        (
            "swagger",
            "swagger.json",
            {
                "swagger": "2.0",
                "basePath": "/api/v2",
                "paths": {"/things": {"get": {"operationId": "listThings"}}},
            },
            "/api/v2/things",
        ),
        (
            "agree",
            "openapi.json",
            {
                "openapi": "3.0.0",
                "servers": [
                    {"url": "https://a.example.com/api/v2"},
                    {"url": "https://b.example.com/api/v2"},
                ],
                "paths": {"/things": {"get": {"operationId": "listThings"}}},
            },
            "/api/v2/things",
        ),
        (
            "disagree",
            "openapi.json",
            {
                "openapi": "3.0.0",
                "servers": [
                    {"url": "https://a.example.com/api/v2"},
                    {"url": "https://b.example.com/"},
                ],
                "paths": {"/things": {"get": {"operationId": "listThings"}}},
            },
            "/things",
        ),
    ):
        root = _write(tmp_path / name, {fname: json.dumps(body)})
        assert [op.path for op in discover_contract_operations(root)] == [
            expected_path
        ], name


def test_proto_discovery_and_lexical_robustness(tmp_path: Path) -> None:
    r_basic = _write(
        tmp_path / "basic", {"schemas/proto/things/v1/things.proto": _PROTO}
    )
    proto = r_basic / "schemas/proto/things/v1/things.proto"
    assert set(discover_contract_operations(r_basic)) == {
        ContractOperation("things.v1.ThingService", "CreateThing", None, None, proto),
        ContractOperation("things.v1.ThingService", "GetThing", None, None, proto),
    }

    r_pkg = _write(
        tmp_path / "pkg",
        {
            "a.proto": (
                'syntax = "proto3";\npackage things.v1;\n'
                "service Health {\n    rpc Check(P) returns (P);\n}\n"
            ),
            "b.proto": (
                'syntax = "proto3";\npackage users.v1;\n'
                "service Health {\n    rpc Check(P) returns (P);\n}\n"
            ),
        },
    )
    assert {op.contract for op in discover_contract_operations(r_pkg)} == {
        "things.v1.Health",
        "users.v1.Health",
    }

    r_multi = _write(
        tmp_path / "multi",
        {
            "a.proto": (
                'syntax = "proto3";\n\n'
                "service A {\n    rpc Ping(P) returns (P) {}\n}\n\n"
                "service B {\n    rpc Ping(P) returns (P) {}\n}\n"
            )
        },
    )
    assert set(discover_contract_operations(r_multi)) == {
        ContractOperation("A", "Ping", None, None, r_multi / "a.proto"),
        ContractOperation("B", "Ping", None, None, r_multi / "a.proto"),
    }

    r_one = _write(
        tmp_path / "one", {"a.proto": "service S { rpc Do(D) returns (D); }\n"}
    )
    assert discover_contract_operations(r_one) == [
        ContractOperation("S", "Do", None, None, r_one / "a.proto")
    ]

    # Comments, strings, braces inside strings, and non-service rpc fields.
    for name, src, expected_ops in (
        (
            "commented",
            'syntax = "proto3";\n/* service Ghost { rpc Ghost(A) returns (B); } */\n',
            [],
        ),
        (
            "outside",
            'syntax = "proto3";\nmessage Fake { string rpc = 1; }\n// rpc No(X) returns (Y);\n',
            [],
        ),
        (
            "in_string",
            'service S {\n    option (foo) = "rpc Fake(X) returns (Y)";\n'
            "    rpc Real(A) returns (B);\n}\n",
            ["Real"],
        ),
        (
            "brace_in_string",
            'service S {\n    option (x) = "{";\n    rpc Inside(A) returns (B);\n}\n'
            "rpc Outside(A) returns (B);\n",
            ["Inside"],
        ),
    ):
        r = _write(tmp_path / name, {"a.proto": src})
        assert [
            op.operation for op in discover_contract_operations(r)
        ] == expected_ops, name


class TestNamesThatAreNotUtf8:
    # Issue #3722: the file walk skips a name that is not valid UTF-8, but
    # contract discovery lists the repository on its own. A spec under such a
    # name reached the graph's keys, which cannot encode it (Neo4j refuses it
    # outright), so discovery skips those files and folders as the walk does.
    @staticmethod
    def _write_bytes_path(root: Path, rel: bytes, text: str) -> None:
        path = os.fsencode(root) + b"/" + rel
        try:
            os.makedirs(os.path.dirname(path), exist_ok=True)
            with open(path, "w", encoding="utf-8") as handle:
                handle.write(text)
        except (OSError, UnicodeError):
            pytest.skip("this filesystem refuses names that are not UTF-8")

    def test_specs_under_such_names_are_not_read(self, tmp_path: Path) -> None:
        spec = json.dumps(_OPENAPI)
        _write(tmp_path, {"good/openapi.json": spec})
        self._write_bytes_path(tmp_path, b"bad\xff/openapi.json", spec)
        self._write_bytes_path(tmp_path, b"spec\xff.json", spec)

        operations = discover_contract_operations(tmp_path)

        sources = {op.source.as_posix() for op in operations}
        assert sources, "the well-named spec must still be read"
        for source in sources:
            source.encode("utf-8")
