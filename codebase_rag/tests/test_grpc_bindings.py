from pathlib import Path
from unittest.mock import MagicMock

import pytest

from codebase_rag import constants as cs
from codebase_rag.capture import resolve_capture
from codebase_rag.graph_updater import GraphUpdater
from codebase_rag.parser_loader import load_parsers

_FILES = {
    "greeter.proto": """syntax = "proto3"; package greet.v1;
service Greeter { rpc SayBye(Hello) returns (Hello); rpc SayHello(Hello) returns (Hello); }
message Hello {}
""",
    "go.mod": "module example.com/app\n\ngo 1.22\n",
    "gen/greeter_grpc.pb.go": """package gen
type GreeterServer interface { SayHello(); SayBye(); mustEmbedUnimplementedGreeterServer() }
type GreeterClient interface { SayHello(); SayBye() }
func RegisterGreeterServer(s any, impl GreeterServer) {}
func NewGreeterClient(c any) GreeterClient {return nil}
""",
    "server/server.go": """package server
import pb "example.com/app/gen"
type server struct{}
func (s *server) SayHello(){}
func (s *server) SayBye(){}
func (s *server) Helper(){}
func serve(s any) { pb.RegisterGreeterServer(s, &server{}) }
""",
    "client/client.go": """package client
import pb "example.com/app/gen"
func bye(conn any) { c := pb.NewGreeterClient(conn); c.SayBye() }
func hello(conn any) { pb.NewGreeterClient(conn).SayHello() }
""",
    "py/main.py": """import greeter_pb2_grpc as pb
from greeter_pb2_grpc import GreeterStub as Client
class Servicer(pb.GreeterServicer):
    def SayHello(self, request, context): return request
    def Helper(self): pass
class Other:
    def SayBye(self, request, context): return request
def serve(server): pb.add_GreeterServicer_to_server(Other(), server)
def hello(channel, req):
    c = pb.GreeterStub(channel)
    return c.SayHello(req)
def bye(channel, req): return Client(channel).SayBye(req)
""",
    "java/Example.java": """class Example extends GreeterGrpc.GreeterImplBase {
  @Override public void sayHello(Request req, Observer obs) {}
  public void helper() {}
  void hello(Channel channel) {
    var stub = GreeterGrpc.newBlockingStub(channel);
    stub.sayHello(req);
  }
  void bye(Channel channel) { GreeterGrpc.newFutureStub(channel).sayBye(req); }
}
""",
    "js/greeter.js": """const grpc = require('@grpc/grpc-js');
const pkg = grpc.loadPackageDefinition(definition).greet.v1;
function sayHello(call, callback) { callback(null, {}); }
function serve(server) { server.addService(pkg.Greeter.service, { sayHello }); }
function bye(addr) { const c = new pkg.Greeter(addr, grpc.credentials.createInsecure()); c.sayBye({}); }
""",
}


def _edges(
    root: Path, files: dict[str, str], io: bool = True
) -> set[tuple[str, str, str]]:
    for path, text in files.items():
        target = root / path
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(text, encoding="utf-8")
    parsers, queries = load_parsers()
    graph = MagicMock()
    GraphUpdater(
        ingestor=graph,
        repo_path=root,
        parsers=parsers,
        queries=queries,
        capture=resolve_capture([cs.CaptureGroup.IO.value] if io else []),
    ).run()
    return {
        (source[2], str(rel), target[2])
        for call in graph.ensure_relationship_batch.call_args_list
        for source, rel, target, *_ in [call.args]
        if target[2].startswith("resource::RPC::")
    }


@pytest.fixture
def rpc(tmp_path: Path) -> set[tuple[str, str, str]]:
    return _edges(tmp_path / "proj", _FILES)


def test_only_service_operations_are_exposed(rpc: set[tuple[str, str, str]]) -> None:
    assert {(src, dst) for src, rel, dst in rpc if rel == "EXPOSES"} == {
        ("proj.server.server.server.SayHello", "resource::RPC::Greeter.SayHello"),
        ("proj.server.server.server.SayBye", "resource::RPC::Greeter.SayBye"),
        ("proj.py.main.Servicer.SayHello", "resource::RPC::Greeter.SayHello"),
        ("proj.py.main.Other.SayBye", "resource::RPC::Greeter.SayBye"),
        (
            "proj.java.Example.Example.sayHello(Request,Observer)",
            "resource::RPC::Greeter.SayHello",
        ),
        ("proj.js.greeter.sayHello", "resource::RPC::Greeter.SayHello"),
    }


def test_direct_and_bound_clients_join_the_same_rpc(
    rpc: set[tuple[str, str, str]],
) -> None:
    expected = {
        (
            "proj." + module + "." + name + args,
            rel,
            "resource::RPC::Greeter.Say" + name.title(),
        )
        for module, args in (
            ("client.client", ""),
            ("py.main", ""),
            ("java.Example.Example", "(Channel)"),
            ("js.greeter", ""),
        )
        for name in ("hello", "bye")
        if name == "bye" or module != "js.greeter"
        for rel in ("READS_FROM", "WRITES_TO")
    }
    assert {edge for edge in rpc if edge[1] != "EXPOSES"} == expected


def test_unrelated_factories_and_shadowed_receivers_are_silent(tmp_path: Path) -> None:
    assert not _edges(
        tmp_path / "proj",
        {
            "go.mod": _FILES["go.mod"],
            "main.go": 'package main\nimport pb "example.com/app/fake"\nfunc main(){ pb.NewWebClient(c).Get() }\n',
            "fake/web.go": "package fake\nfunc NewWebClient(c any) *Web {return nil}\n",
            "client.py": "import greeter_pb2_grpc as pb\nimport fake\ndef request(c):\n    fake.GreeterStub(c).SayHello()\n    s = pb.GreeterStub(c)\n    s = other()\n    s.SayHello()\n",
            "lib.js": "const grpc = require('@grpc/grpc-js'); function foo(addr){new pkg.Database(addr).read();}",
            "Other.java": "class Other { void f() { Other.newStub(ch).read(); } }",
        },
    )


def test_io_is_opt_in(tmp_path: Path) -> None:
    assert not _edges(tmp_path / "proj", _FILES, io=False)


def test_no_proto_generated_go_interface_still_identifies_rpc(tmp_path: Path) -> None:
    files = {
        path: content
        for path, content in _FILES.items()
        if path.endswith((".go", ".mod"))
    }
    files["client/client.go"] += (
        "func shadow(pb any){ c := pb.NewGreeterClient(conn); c.SayHello() }\n"
    )
    edges = _edges(tmp_path / "proj", files)
    assert (
        "proj.server.server.server.SayBye",
        "EXPOSES",
        "resource::RPC::Greeter.SayBye",
    ) in edges
    assert (
        "proj.client.client.hello",
        "WRITES_TO",
        "resource::RPC::Greeter.SayHello",
    ) in edges
    assert not any(src.endswith(".shadow") for src, _, _ in edges)


def test_registered_handler_objects_and_aliases(tmp_path: Path) -> None:
    files = {
        "greeter.proto": _FILES["greeter.proto"],
        "node.js": """const grpc = require('@grpc/grpc-js');
const impl = {sayHello(req, cb){ cb(null, {}) }, sayBye: (req, cb) => cb(null, {})};
function start(server){ server.addService(pkg.Greeter.service, impl); }
""",
        "mod.py": """from greeter_pb2_grpc import GreeterStub as Client
def hello(channel):
    c = Client(channel)
    alias = c
    return alias.SayHello(request)
def fake(Client):
    return Client(channel).SayBye(request)
""",
    }
    edges = _edges(tmp_path / "proj", files)
    assert ("proj.mod.hello", "READS_FROM", "resource::RPC::Greeter.SayHello") in edges
    assert not any(src.endswith(".fake") for src, _, _ in edges)
    assert {src for src, rel, _ in edges if rel == "EXPOSES"} == {
        "proj.node.sayHello",
        "proj.node.sayBye",
    }


def test_grpc_js_credentials_without_a_local_schema(tmp_path: Path) -> None:
    edges = _edges(tmp_path / "proj", {"client.js": _FILES["js/greeter.js"]})
    assert ("proj.client.bye", "READS_FROM", "resource::RPC::Greeter.SayBye") in edges


def test_block_assignment_keeps_new_client_and_clears_overwritten_client(
    tmp_path: Path,
) -> None:
    # Greptile P1, PR #4109: ordinary assignments inside a block must persist
    # past the block and never falsely restore an overwritten client, while
    # inner block-local declarations still restore the outer binding.
    edges = _edges(
        tmp_path / "proj",
        {
            "greeter.proto": _FILES["greeter.proto"],
            "client.js": """const grpc = require('@grpc/grpc-js');
const pkg = grpc.loadPackageDefinition(definition).greet.v1;
function assignedInBlock(addr) {
  let c;
  { c = new pkg.Greeter(addr, grpc.credentials.createInsecure()); }
  c.sayHello({});
}
function overwrittenInBlock(addr, other) {
  let c = new pkg.Greeter(addr, grpc.credentials.createInsecure());
  { c = other; }
  c.sayBye({});
}
function shadowedInBlock(addr, other) {
  const c = new pkg.Greeter(addr, grpc.credentials.createInsecure());
  { const c = other; c.sayBye({}); }
  c.sayHello({});
}
""",
        },
    )
    assert (
        "proj.client.assignedInBlock",
        "READS_FROM",
        "resource::RPC::Greeter.SayHello",
    ) in edges
    assert (
        "proj.client.assignedInBlock",
        "WRITES_TO",
        "resource::RPC::Greeter.SayHello",
    ) in edges
    assert not any(src.endswith(".overwrittenInBlock") for src, _, _ in edges)
    assert (
        "proj.client.shadowedInBlock",
        "READS_FROM",
        "resource::RPC::Greeter.SayHello",
    ) in edges
    assert (
        "proj.client.shadowedInBlock",
        "READS_FROM",
        "resource::RPC::Greeter.SayBye",
    ) not in edges


def test_decorated_python_servicer_method_exposes_rpc(tmp_path: Path) -> None:
    # Greptile P1, PR #4109: decorated Python servicer methods have a
    # `decorated_definition` wrapper between `function_definition` and the
    # class body, and must still emit EXPOSES edges.
    edges = _edges(
        tmp_path / "proj",
        {
            "greeter.proto": _FILES["greeter.proto"],
            "svc.py": """import greeter_pb2_grpc as pb
def trace(fn):
    return fn
class DecoratedServicer(pb.GreeterServicer):
    @trace
    def SayHello(self, request, context):
        return request
""",
        },
    )
    assert (
        "proj.svc.DecoratedServicer.SayHello",
        "EXPOSES",
        "resource::RPC::Greeter.SayHello",
    ) in edges


def test_go_unaliased_import_with_distinct_package_clause_links_both_ends(
    tmp_path: Path,
) -> None:
    # Greptile P1, PR #4109: an unaliased Go import whose declared `package`
    # clause (`genpb`) differs from its directory (`gen`) must resolve both
    # `genpb.NewGreeterClient` and `genpb.RegisterGreeterServer`.
    edges = _edges(
        tmp_path / "proj",
        {
            "greeter.proto": _FILES["greeter.proto"],
            "go.mod": _FILES["go.mod"],
            "gen/greeter_grpc.pb.go": """package genpb
type GreeterServer interface { SayHello(); SayBye(); mustEmbedUnimplementedGreeterServer() }
type GreeterClient interface { SayHello(); SayBye() }
func RegisterGreeterServer(s any, impl GreeterServer) {}
func NewGreeterClient(c any) GreeterClient {return nil}
""",
            "server/server.go": """package server
import "example.com/app/gen"
type server struct{}
func (s *server) SayHello(){}
func serve(s any) { genpb.RegisterGreeterServer(s, &server{}) }
""",
            "client/client.go": """package client
import "example.com/app/gen"
func hello(conn any) { c := genpb.NewGreeterClient(conn); c.SayHello() }
""",
        },
    )
    assert (
        "proj.server.server.server.SayHello",
        "EXPOSES",
        "resource::RPC::Greeter.SayHello",
    ) in edges
    assert (
        "proj.client.client.hello",
        "READS_FROM",
        "resource::RPC::Greeter.SayHello",
    ) in edges
    assert (
        "proj.client.client.hello",
        "WRITES_TO",
        "resource::RPC::Greeter.SayHello",
    ) in edges


def test_destructuring_assignments_invalidate_rebound_clients(tmp_path: Path) -> None:
    # Codex P2, PR #4109: destructuring and multi-target assignments must
    # invalidate each rebound receiver rather than keying on the full LHS text.
    edges = _edges(
        tmp_path / "proj",
        {
            "greeter.proto": _FILES["greeter.proto"],
            "go.mod": _FILES["go.mod"],
            "gen/greeter_grpc.pb.go": _FILES["gen/greeter_grpc.pb.go"],
            "py/main.py": """import greeter_pb2_grpc as pb
def overwritten_tuple(channel, local_object, req):
    c = pb.GreeterStub(channel)
    c, other = (local_object, None)
    return c.SayHello(req)
def untouched_subscript(channel, items, req):
    c = pb.GreeterStub(channel)
    items[0], other = (local_object, None)
    return c.SayBye(req)
""",
            "js/client.js": """const grpc = require('@grpc/grpc-js');
const pkg = grpc.loadPackageDefinition(definition).greet.v1;
function overwrittenObject(addr, obj) {
  let c = new pkg.Greeter(addr, grpc.credentials.createInsecure());
  let a = new pkg.Greeter(addr, grpc.credentials.createInsecure());
  ({ a: c } = obj);
  c.sayHello({});
  a.sayBye({});
}
function overwrittenArray(addr, arr) {
  let c = new pkg.Greeter(addr, grpc.credentials.createInsecure());
  [c] = arr;
  c.sayHello({});
}
""",
            "client/client.go": """package client
import pb "example.com/app/gen"
func overwrittenMulti(conn any, local any) {
  c := pb.NewGreeterClient(conn)
  c, _ = local, nil
  c.SayHello()
}
""",
        },
    )
    assert not any(src.endswith(".overwritten_tuple") for src, _, _ in edges)
    assert (
        "proj.py.main.untouched_subscript",
        "READS_FROM",
        "resource::RPC::Greeter.SayBye",
    ) in edges
    assert (
        "proj.js.client.overwrittenObject",
        "READS_FROM",
        "resource::RPC::Greeter.SayHello",
    ) not in edges
    assert (
        "proj.js.client.overwrittenObject",
        "READS_FROM",
        "resource::RPC::Greeter.SayBye",
    ) in edges
    assert not any(src.endswith(".overwrittenArray") for src, _, _ in edges)
    assert not any(src.endswith(".overwrittenMulti") for src, _, _ in edges)


def test_js_shadowed_and_non_grpc_constructor_qualifiers_are_silent(
    tmp_path: Path,
) -> None:
    # Codex P2, PR #4109: JS client detection must verify constructor qualifier
    # provenance and respect parameter, local, and block-scoped shadowing.
    edges = _edges(
        tmp_path / "proj",
        {
            "greeter.proto": _FILES["greeter.proto"],
            "client.js": """const grpc = require('@grpc/grpc-js');
const pkg = grpc.loadPackageDefinition(definition).greet.v1;
const fakePkg = { Greeter: class {} };
function paramShadow(pkg) {
  new pkg.Greeter().sayHello({});
}
function destructuredParamShadow({ pkg }) {
  new pkg.Greeter().sayHello({});
}
function localShadow(other) {
  const pkg = other;
  new pkg.Greeter().sayHello({});
}
function fakeModulePkg() {
  new fakePkg.Greeter().sayHello({});
}
function unknownGlobal() {
  new stray.Greeter().sayHello({});
}
function blockShadowRestoresModule(addr, other) {
  { const pkg = other; new pkg.Greeter().sayBye({}); }
  new pkg.Greeter(addr, grpc.credentials.createInsecure()).sayHello({});
}
function localLoadedPkg(addr, creds) {
  const loaded = grpc.loadPackageDefinition(definition).greet.v1;
  new loaded.Greeter(addr, creds).sayBye({});
}
""",
        },
    )
    for silent in (
        ".paramShadow",
        ".destructuredParamShadow",
        ".localShadow",
        ".fakeModulePkg",
        ".unknownGlobal",
    ):
        assert not any(src.endswith(silent) for src, _, _ in edges)
    assert (
        "proj.client.blockShadowRestoresModule",
        "READS_FROM",
        "resource::RPC::Greeter.SayHello",
    ) in edges
    assert (
        "proj.client.blockShadowRestoresModule",
        "READS_FROM",
        "resource::RPC::Greeter.SayBye",
    ) not in edges
    assert (
        "proj.client.localLoadedPkg",
        "READS_FROM",
        "resource::RPC::Greeter.SayBye",
    ) in edges


def test_module_level_js_grpc_require_bindings_and_overwrites(tmp_path: Path) -> None:
    # Greptile P1, PR #4109: module-level `const grpc = require('@grpc/grpc-js')`
    # recorded in ctx.bindings must still count as the gRPC import rather than a
    # shadow, while a later overwrite of `grpc` or `pkg` must still silence calls.
    edges = _edges(
        tmp_path / "proj",
        {
            "greeter.proto": _FILES["greeter.proto"],
            "mod_client.js": """const grpc = require('@grpc/grpc-js');
const pkg = grpc.loadPackageDefinition(definition).greet.v1;
const c = new pkg.Greeter(addr, grpc.credentials.createInsecure());
c.sayHello(req);
""",
            "destructured_client.js": """const { loadPackageDefinition, credentials } = require('@grpc/grpc-js');
const pkg = loadPackageDefinition(definition).greet.v1;
const c = new pkg.Greeter(addr, credentials.createInsecure());
c.sayBye(req);
""",
            "overwritten_grpc.js": """let grpc = require('@grpc/grpc-js');
grpc = other;
const pkg = grpc.loadPackageDefinition(definition).greet.v1;
const c = new pkg.Greeter(addr, grpc.credentials.createInsecure());
c.sayHello(req);
""",
        },
    )
    assert (
        "proj.mod_client",
        "READS_FROM",
        "resource::RPC::Greeter.SayHello",
    ) in edges
    assert (
        "proj.mod_client",
        "WRITES_TO",
        "resource::RPC::Greeter.SayHello",
    ) in edges
    assert (
        "proj.destructured_client",
        "READS_FROM",
        "resource::RPC::Greeter.SayBye",
    ) in edges
    assert not any(src.endswith("overwritten_grpc") for src, _, _ in edges)

    no_proto_edges = _edges(
        tmp_path / "proj_noproto",
        {
            "mod_client.js": """const grpc = require('@grpc/grpc-js');
const pkg = grpc.loadPackageDefinition(definition).greet.v1;
const c = new pkg.Greeter(addr, grpc.credentials.createInsecure());
c.sayHello(req);
""",
        },
    )
    assert (
        "proj_noproto.mod_client",
        "READS_FROM",
        "resource::RPC::Greeter.SayHello",
    ) in no_proto_edges


def test_js_generated_client_and_service_exports(tmp_path: Path) -> None:
    edges = _edges(
        tmp_path / "proj",
        {
            "greeter.proto": _FILES["greeter.proto"],
            "services.js": "module.exports = {};\n",
            "static_grpc.js": """const grpc = require('@grpc/grpc-js');
const services = require('./services');
function sayHello(call, callback) { callback(null, {}); }
function serve(server) {
    server.addService(services.GreeterService, { sayHello });
}
function callGenerated(addr) {
    const client = new services.GreeterClient(addr, grpc.credentials.createInsecure());
    client.sayHello({});
}
function callFallback(addr) {
    const client = new unknownPkg.GreeterClient(addr, grpc.credentials.createInsecure());
    client.sayBye({});
}
""",
        },
    )
    assert (
        "proj.static_grpc.sayHello",
        "EXPOSES",
        "resource::RPC::Greeter.SayHello",
    ) in edges
    assert (
        "proj.static_grpc.callGenerated",
        "READS_FROM",
        "resource::RPC::Greeter.SayHello",
    ) in edges
    assert (
        "proj.static_grpc.callGenerated",
        "WRITES_TO",
        "resource::RPC::Greeter.SayHello",
    ) in edges
    assert (
        "proj.static_grpc.callFallback",
        "READS_FROM",
        "resource::RPC::Greeter.SayBye",
    ) in edges
    assert not any("GreeterClient" in dst for _, _, dst in edges)
    assert not any("GreeterService" in dst for _, _, dst in edges)


def test_enclosing_scope_clients_and_shadowing(tmp_path: Path) -> None:
    edges = _edges(
        tmp_path / "proj",
        {
            "greeter.proto": _FILES["greeter.proto"],
            "go.mod": _FILES["go.mod"],
            "gen/greeter_grpc.pb.go": _FILES["gen/greeter_grpc.pb.go"],
            "py_mod.py": """import greeter_pb2_grpc as pb
stub = pb.GreeterStub(channel)
def call_mod(req):
    return stub.SayHello(req)
def call_alias(req):
    local = stub
    return local.SayBye(req)
def shadowed_param(stub, req):
    return stub.SayHello(req)
def shadowed_local(req):
    stub = Other()
    return stub.SayHello(req)
""",
            "js_mod.js": """const grpc = require('@grpc/grpc-js');
const pkg = grpc.loadPackageDefinition(definition).greet.v1;
const client = new pkg.Greeter(addr, grpc.credentials.createInsecure());
function callMod(req) {
    client.sayHello(req);
}
function shadowedParam(client, req) {
    client.sayHello(req);
}
function shadowedLocal(req) {
    const client = other();
    client.sayHello(req);
}
""",
            "go_mod/client.go": """package go_mod
import pb "example.com/app/gen"
var client = pb.NewGreeterClient(conn)
func callPkg() { client.SayHello() }
func shadowedParam(client any) { client.SayHello() }
""",
        },
    )
    assert (
        "proj.py_mod.call_mod",
        "READS_FROM",
        "resource::RPC::Greeter.SayHello",
    ) in edges
    assert (
        "proj.py_mod.call_alias",
        "READS_FROM",
        "resource::RPC::Greeter.SayBye",
    ) in edges
    assert not any("shadowed_param" in src for src, _, _ in edges)
    assert not any("shadowed_local" in src for src, _, _ in edges)

    assert (
        "proj.js_mod.callMod",
        "READS_FROM",
        "resource::RPC::Greeter.SayHello",
    ) in edges
    assert not any("shadowedParam" in src for src, _, _ in edges)
    assert not any("shadowedLocal" in src for src, _, _ in edges)

    assert (
        "proj.go_mod.client.callPkg",
        "READS_FROM",
        "resource::RPC::Greeter.SayHello",
    ) in edges
    assert not any(src.endswith("shadowedParam") for src, _, _ in edges)


def test_go_qualified_impl_type_registration(tmp_path: Path) -> None:
    base_files = {
        "greeter.proto": _FILES["greeter.proto"],
        "go.mod": _FILES["go.mod"],
        "gen/greeter_grpc.pb.go": _FILES["gen/greeter_grpc.pb.go"],
        "impl/server.go": """package impl
type Server struct{}
func (s *Server) SayHello() {}
func (s *Server) SayBye() {}
""",
    }
    cases = {
        "inline": "func serve(s any) { pb.RegisterGreeterServer(s, &impl.Server{}) }",
        "local": "func serve(s any) { h := &impl.Server{}; pb.RegisterGreeterServer(s, h) }",
        "var": "func serve(s any) { var h *impl.Server; pb.RegisterGreeterServer(s, h) }",
        "param": "func serve(s any, h *impl.Server) { pb.RegisterGreeterServer(s, h) }",
    }
    for name, body in cases.items():
        edges = _edges(
            tmp_path / name,
            {
                **base_files,
                "main.go": f"""package main
import (
    pb "example.com/app/gen"
    "example.com/app/impl"
)
type Server struct{{}}
func (s *Server) SayHello() {{}}
func (s *Server) SayBye() {{}}
{body}
""",
            },
        )
        exposes = {(src, dst) for src, rel, dst in edges if rel == "EXPOSES"}
        assert (
            f"{name}.impl.server.Server.SayHello",
            "resource::RPC::Greeter.SayHello",
        ) in exposes, (name, exposes)
        assert (
            f"{name}.impl.server.Server.SayBye",
            "resource::RPC::Greeter.SayBye",
        ) in exposes, (name, exposes)
        assert not any(f"{name}.main.Server." in src for src, _ in exposes), (
            name,
            exposes,
        )


def test_js_generated_client_and_service_join_without_proto(tmp_path: Path) -> None:
    # Greptile P1, PR #4109: even without a local .proto file, generated
    # `GreeterClient` and `GreeterService` must join on `RPC::Greeter.SayHello`.
    edges = _edges(
        tmp_path / "proj_noproto",
        {
            "services.js": "module.exports = {};\n",
            "app.js": """const grpc = require('@grpc/grpc-js');
const services = require('./services');
function sayHello(call, callback) { callback(null, {}); }
function serve(server) {
    server.addService(services.GreeterService, { sayHello });
}
function callClient(addr) {
    const client = new services.GreeterClient(addr, grpc.credentials.createInsecure());
    client.sayHello({});
}
""",
        },
    )
    assert (
        "proj_noproto.app.sayHello",
        "EXPOSES",
        "resource::RPC::Greeter.SayHello",
    ) in edges
    assert (
        "proj_noproto.app.callClient",
        "READS_FROM",
        "resource::RPC::Greeter.SayHello",
    ) in edges
    assert not any("GreeterClient" in dst for _, _, dst in edges)


def test_reassigned_enclosing_binding_does_not_create_false_rpc_edges(
    tmp_path: Path,
) -> None:
    # Greptile P1, PR #4109: a later reassignment in an enclosing scope must
    # leave the binding unresolved rather than linking an earlier nested call.
    edges = _edges(
        tmp_path / "proj",
        {
            "greeter.proto": _FILES["greeter.proto"],
            "reassigned.js": """const grpc = require('@grpc/grpc-js');
const pkg = grpc.loadPackageDefinition(definition).greet.v1;
function outer(addr) {
    let c = other;
    function inner() {
        c.sayHello({});
    }
    inner();
    c = new pkg.Greeter(addr, grpc.credentials.createInsecure());
}
""",
            "reassigned.py": """import greeter_pb2_grpc as pb
stub = other
def call(req):
    return stub.SayHello(req)
call({})
stub = pb.GreeterStub(channel)
""",
        },
    )
    assert not any("inner" in src for src, _, _ in edges), edges
    assert not any("reassigned.call" in src for src, _, _ in edges), edges


def test_enclosing_client_alias_and_block_shadowing(tmp_path: Path) -> None:
    # Greptile P1s, PR #4109: module-level client aliases (`alias = stub`) and
    # block-local declarations shadowing an outer parameter must both resolve.
    edges = _edges(
        tmp_path / "proj",
        {
            "greeter.proto": _FILES["greeter.proto"],
            "aliased.py": """import greeter_pb2_grpc as pb
stub = pb.GreeterStub(channel)
alias = stub
def invoke(req):
    return alias.SayHello(req)
""",
            "shadowed_block.js": """const grpc = require('@grpc/grpc-js');
const pkg = grpc.loadPackageDefinition(definition).greet.v1;
function outer(c, addr) {
    {
        const c = new pkg.Greeter(addr, grpc.credentials.createInsecure());
        function inner(req) {
            c.sayHello(req);
        }
        inner({});
    }
}
""",
        },
    )
    assert (
        "proj.aliased.invoke",
        "READS_FROM",
        "resource::RPC::Greeter.SayHello",
    ) in edges
    assert (
        "proj.aliased.invoke",
        "WRITES_TO",
        "resource::RPC::Greeter.SayHello",
    ) in edges
    assert (
        "proj.shadowed_block.outer.inner",
        "READS_FROM",
        "resource::RPC::Greeter.SayHello",
    ) in edges
    assert (
        "proj.shadowed_block.outer.inner",
        "WRITES_TO",
        "resource::RPC::Greeter.SayHello",
    ) in edges


def test_single_root_cache_bounds_retained_trees_and_root_scans(tmp_path: Path) -> None:
    # Greptile Security P1/P2, PR #4109: GrpcBindings must retain at most one
    # active AST root at a time and scan root.text at most once per file.
    from unittest.mock import MagicMock

    from codebase_rag.parser_loader import load_parsers
    from codebase_rag.parsers.grpc_bindings import GrpcBindings

    parsers, _ = load_parsers()
    if cs.SupportedLanguage.GO not in parsers:
        pytest.skip("Go parser required")
    go_parser = parsers[cs.SupportedLanguage.GO]
    t1 = go_parser.parse(
        b'package a\nimport "fmt"\n// Client\nfunc f1() {}\nfunc f2() {}\n'
    )
    t2 = go_parser.parse(b'package b\nimport "fmt"\n// Client\nfunc g1() {}\n')
    imports = MagicMock()
    imports.import_mapping = {"m1": {"fmt": "fmt"}, "m2": {"fmt": "fmt"}}
    imports.repo_path = tmp_path
    imports.exclude_paths = frozenset()
    imports.unignore_paths = frozenset()
    bindings = GrpcBindings(imports, MagicMock(), lambda _m, _q: (None, []))

    f1 = [c for c in t1.root_node.named_children if c.type == "function_declaration"][0]
    f2 = [c for c in t1.root_node.named_children if c.type == "function_declaration"][1]
    g1 = [c for c in t2.root_node.named_children if c.type == "function_declaration"][0]

    list(
        bindings.edges(
            f1,
            (cs.NodeLabel.FUNCTION, cs.KEY_QUALIFIED_NAME, "m1.f1"),
            "m1",
            cs.SupportedLanguage.GO,
            lambda _: True,
        )
    )
    assert bindings._active_root == t1.root_node
    cached_tokens = bindings._root_tokens
    assert cached_tokens == (True, False)

    # Second caller in the same file reuses the cached root token flags and bindings.
    list(
        bindings.edges(
            f2,
            (cs.NodeLabel.FUNCTION, cs.KEY_QUALIFIED_NAME, "m1.f2"),
            "m1",
            cs.SupportedLanguage.GO,
            lambda _: True,
        )
    )
    assert bindings._active_root == t1.root_node
    assert bindings._root_tokens is cached_tokens

    # Moving to the next file evicts the previous root so old trees are not pinned.
    list(
        bindings.edges(
            g1,
            (cs.NodeLabel.FUNCTION, cs.KEY_QUALIFIED_NAME, "m2.g1"),
            "m2",
            cs.SupportedLanguage.GO,
            lambda _: True,
        )
    )
    assert bindings._active_root == t2.root_node
    bindings.reset()
    assert bindings._active_root is None
    assert bindings._module_bindings is None


def test_excluded_block_mutations_and_local_declaration_shadowing(
    tmp_path: Path,
) -> None:
    edges = _edges(
        tmp_path / "proj",
        {
            "greeter.proto": _FILES["greeter.proto"],
            "blocks.js": """const grpc = require('@grpc/grpc-js');
const pkg = grpc.loadPackageDefinition(definition).greet.v1;
let mutated = new pkg.Greeter(addr, grpc.credentials.createInsecure());
if (reset) {
    mutated = fake;
}
function afterMutated() {
    mutated.sayHello({});
}
const preserved = new pkg.Greeter(addr, grpc.credentials.createInsecure());
if (other) {
    const preserved = fake;
    preserved.sayHello({});
}
function afterConstShadow() {
    preserved.sayHello({});
}
function outerSibling(flag) {
    let localClient = new pkg.Greeter(addr, grpc.credentials.createInsecure());
    if (flag) {
        localClient = fake;
    }
    function nested() {
        localClient.sayHello({});
    }
    nested();
}
const shared = new pkg.Greeter(addr, grpc.credentials.createInsecure());
function shadowedByFn() {
    function shared() {}
    shared.sayHello({});
}
function shadowedByClass() {
    class shared {
        static sayHello() {}
    }
    shared.sayHello({});
}
function outerDeclShadow() {
    class shared {}
    function inner() {
        shared.sayHello({});
    }
    inner();
}
""",
            "decls.py": """import greeter_pb2_grpc as pb
stub = pb.GreeterStub(channel)

def shadowed_class(req):
    class stub:
        @staticmethod
        def SayHello(r):
            return r
    return stub.SayHello(req)

def shadowed_def(req):
    def stub():
        pass
    return stub.SayHello(req)

def outer_decl(req):
    def stub():
        pass
    def inner():
        return stub.SayHello(req)
    return inner()

def unshadowed(req):
    return stub.SayHello(req)
""",
        },
    )
    srcs = {src for src, _, _ in edges}
    assert "proj.blocks.afterConstShadow" in srcs
    assert "proj.decls.unshadowed" in srcs
    for blocked in (
        "proj.blocks.afterMutated",
        "proj.blocks.outerSibling.nested",
        "proj.blocks.shadowedByFn",
        "proj.blocks.shadowedByClass",
        "proj.blocks.outerDeclShadow.inner",
        "proj.decls.shadowed_class",
        "proj.decls.shadowed_def",
        "proj.decls.outer_decl.inner",
    ):
        assert blocked not in srcs, edges


def test_registration_callee_shadowing_and_reassigned_js_handlers(
    tmp_path: Path,
) -> None:
    edges = _edges(
        tmp_path / "proj",
        {
            "greeter.proto": _FILES["greeter.proto"],
            "py_reg.py": """import greeter_pb2_grpc as pb
from greeter_pb2_grpc import add_GreeterServicer_to_server as direct_add

class ValidImpl:
    def SayHello(self, req, ctx):
        return req

class ShadowedQualified:
    def SayHello(self, req, ctx):
        return req

class ShadowedDirect:
    def SayHello(self, req, ctx):
        return req

class ShadowedEnclosing:
    def SayHello(self, req, ctx):
        return req

def serve_ok(server):
    pb.add_GreeterServicer_to_server(ValidImpl(), server)

def serve_shadowed_qualified(pb, server):
    pb.add_GreeterServicer_to_server(ShadowedQualified(), server)

def serve_shadowed_direct(direct_add, server):
    direct_add(ShadowedDirect(), server)

def serve_enclosing(pb):
    def inner(server):
        pb.add_GreeterServicer_to_server(ShadowedEnclosing(), server)
    return inner
""",
            "js_reg.js": """const grpc = require('@grpc/grpc-js');
const pkg = grpc.loadPackageDefinition(definition).greet.v1;

function original(call, cb) { cb(null, {}); }
function replacement(call, cb) { cb(null, {}); }
function stable(call, cb) { cb(null, {}); }

let reassigned = { sayHello: original };
reassigned = { sayHello: replacement };
const unchanged = { sayHello: stable };

function registerAll(server) {
    server.addService(pkg.Greeter.service, reassigned);
    server.addService(pkg.Greeter.service, unchanged);
}
""",
        },
    )
    exposed = {src for src, kind, _ in edges if kind == "EXPOSES"}
    assert "proj.py_reg.ValidImpl.SayHello" in exposed
    assert "proj.py_reg.ShadowedQualified.SayHello" not in exposed
    assert "proj.py_reg.ShadowedDirect.SayHello" not in exposed
    assert "proj.py_reg.ShadowedEnclosing.SayHello" not in exposed
    assert "proj.js_reg.stable" in exposed
    assert "proj.js_reg.original" not in exposed
    assert "proj.js_reg.replacement" not in exposed
