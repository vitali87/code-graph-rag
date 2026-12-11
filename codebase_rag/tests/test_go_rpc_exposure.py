# Server-side connect-go exposure (issue #912 slice 2): a
# `New<Stem>Handler(impl)` wiring call marks the impl type's contract methods
# as EXPOSING the same unscoped `resource::RPC::<Stem>.<Method>` nodes that
# client sinks target, so caller and server join on one resource node.
from __future__ import annotations

from pathlib import Path
from unittest.mock import MagicMock

from codebase_rag import constants as cs
from codebase_rag.capture import resolve_capture
from codebase_rag.graph_updater import GraphUpdater
from codebase_rag.parser_loader import load_parsers

EXPOSES = cs.RelationshipType.EXPOSES.value
_CAPTURE_IO = resolve_capture([cs.CaptureGroup.IO.value])

_CONNECT_GEN = (
    "package userv1connect\n\n"
    "type UserServiceHandler interface {\n"
    "\tGetUser(id string) error\n"
    "\tPutUser(id string) error\n"
    "}\n\n"
    "func NewUserServiceHandler(svc UserServiceHandler) (string, int) {\n"
    '\treturn "", 0\n'
    "}\n"
)


def _run_exposes(tmp_path: Path, files: dict[str, str]) -> set[tuple[str, str]]:
    # Build the graph for `files` and return (source_qn, resource_qn) for
    # EXPOSES edges only.
    parsers, queries = load_parsers()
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
        (c.args[0][2], c.args[2][2])
        for c in mock.ensure_relationship_batch.call_args_list
        if str(c.args[1]) == EXPOSES
    }


def test_ctor_bound_impl_exposes_contract_methods(tmp_path: Path) -> None:
    # Constructor-bound impl (aliased generated pkg), multi-return ctor, inline
    # ctor arg, and clause-named package (`svc/` declaring `package server`).
    base_dir = tmp_path / "ctor"
    rels = _run_exposes(
        base_dir,
        {
            "go.mod": "module example.com/app\n\ngo 1.22\n",
            "gen/userv1connect/user.connect.go": _CONNECT_GEN,
            "svc/server.go": (
                "package server\n\n"
                "type Server struct{}\n\n"
                "func New() *Server {\n\treturn &Server{}\n}\n\n"
                "func (s *Server) GetUser(id string) error {\n\treturn nil\n}\n\n"
                "func (s *Server) PutUser(id string) error {\n\treturn nil\n}\n\n"
                "func (s *Server) Extra() {}\n"
            ),
            "main.go": (
                "package main\n\n"
                'import userv1 "example.com/app/gen/userv1connect"\n'
                'import "example.com/app/svc"\n\n'
                "func main() {\n"
                "\tuSrv := server.New()\n"
                "\tpath, handler := userv1.NewUserServiceHandler(uSrv)\n"
                "\t_ = path\n"
                "\t_ = handler\n"
                "}\n"
            ),
        },
    )
    impl = f"{base_dir.name}.svc.server.Server"
    assert (f"{impl}.GetUser", "resource::RPC::UserService.GetUser") in rels, rels
    assert (f"{impl}.PutUser", "resource::RPC::UserService.PutUser") in rels, rels
    assert not any(src == f"{impl}.Extra" for src, _r in rels), rels

    multi_dir = tmp_path / "multi"
    multi_rels = _run_exposes(
        multi_dir,
        {
            "go.mod": "module example.com/app\n\ngo 1.22\n",
            "gen/userv1connect/user.connect.go": _CONNECT_GEN,
            "grpc/grpc.go": (
                "package grpc\n\n"
                "type GRPCServer struct{}\n\n"
                "func New() (*GRPCServer, error) {\n\treturn &GRPCServer{}, nil\n}\n\n"
                "func (g *GRPCServer) GetUser(id string) error {\n\treturn nil\n}\n"
            ),
            "main.go": (
                "package main\n\n"
                'import "example.com/app/gen/userv1connect"\n'
                'import "example.com/app/grpc"\n\n'
                "func main() {\n"
                "\tgrpcSrv, err := grpc.New()\n"
                "\t_ = err\n"
                "\tpath, handler := userv1connect.NewUserServiceHandler(grpcSrv)\n"
                "\t_ = path\n"
                "\t_ = handler\n"
                "}\n"
            ),
        },
    )
    assert (
        f"{multi_dir.name}.grpc.grpc.GRPCServer.GetUser",
        "resource::RPC::UserService.GetUser",
    ) in multi_rels, multi_rels

    inline_dir = tmp_path / "inline_ctor"
    inline_rels = _run_exposes(
        inline_dir,
        {
            "go.mod": "module example.com/app\n\ngo 1.22\n",
            "gen/userv1connect/user.connect.go": _CONNECT_GEN,
            "svc/impl.go": (
                "package server\n\n"
                "type Server struct{}\n\n"
                "func New() *Server {\n\treturn &Server{}\n}\n\n"
                "func (s *Server) GetUser(id string) error {\n\treturn nil\n}\n"
            ),
            "main.go": (
                "package main\n\n"
                'import "example.com/app/gen/userv1connect"\n'
                'import "example.com/app/svc"\n\n'
                "func main() {\n"
                "\tpath, handler := userv1connect.NewUserServiceHandler(server.New())\n"
                "\t_ = path\n"
                "\t_ = handler\n"
                "}\n"
            ),
        },
    )
    assert (
        f"{inline_dir.name}.svc.impl.Server.GetUser",
        "resource::RPC::UserService.GetUser",
    ) in inline_rels, inline_rels


def test_composite_literal_impl_exposes(tmp_path: Path) -> None:
    # Local composite literal binding and inline composite literal argument.
    local_dir = tmp_path / "local_lit"
    rels = _run_exposes(
        local_dir,
        {
            "go.mod": "module example.com/app\n\ngo 1.22\n",
            "gen/userv1connect/user.connect.go": _CONNECT_GEN,
            "main.go": (
                "package main\n\n"
                'import "example.com/app/gen/userv1connect"\n\n'
                "type Impl struct{}\n\n"
                "func (i *Impl) GetUser(id string) error {\n\treturn nil\n}\n\n"
                "func main() {\n"
                "\timpl := &Impl{}\n"
                "\tpath, handler := userv1connect.NewUserServiceHandler(impl)\n"
                "\t_ = path\n"
                "\t_ = handler\n"
                "}\n"
            ),
        },
    )
    assert (
        f"{local_dir.name}.main.Impl.GetUser",
        "resource::RPC::UserService.GetUser",
    ) in rels, rels
    assert not any(res.endswith("PutUser") for _s, res in rels), rels

    inline_dir = tmp_path / "inline_lit"
    inline_rels = _run_exposes(
        inline_dir,
        {
            "go.mod": "module example.com/app\n\ngo 1.22\n",
            "gen/userv1connect/user.connect.go": _CONNECT_GEN,
            "main.go": (
                "package main\n\n"
                'import "example.com/app/gen/userv1connect"\n\n'
                "type Impl struct{}\n\n"
                "func (i *Impl) GetUser(id string) error {\n\treturn nil\n}\n\n"
                "func main() {\n"
                "\tpath, handler := userv1connect.NewUserServiceHandler(&Impl{})\n"
                "\t_ = path\n"
                "\t_ = handler\n"
                "}\n"
            ),
        },
    )
    assert (
        f"{inline_dir.name}.main.Impl.GetUser",
        "resource::RPC::UserService.GetUser",
    ) in inline_rels, inline_rels


def test_non_connect_handler_ctor_is_not_rpc(tmp_path: Path) -> None:
    # Non-connect-go handler constructor and ambiguous package-clause imports
    # must stay silent.
    non_connect = _run_exposes(
        tmp_path / "non_connect",
        {
            "go.mod": "module example.com/app\n\ngo 1.22\n",
            "web/handlers.go": (
                "package web\n\n"
                "type UserServiceHandler interface {\n\tGetUser(id string) error\n}\n\n"
                "func NewUserServiceHandler(svc UserServiceHandler) int {\n\treturn 0\n}\n"
            ),
            "main.go": (
                "package main\n\n"
                'import "example.com/app/web"\n\n'
                "type Impl struct{}\n\n"
                "func (i *Impl) GetUser(id string) error {\n\treturn nil\n}\n\n"
                "func main() {\n"
                "\timpl := &Impl{}\n"
                "\th := web.NewUserServiceHandler(impl)\n"
                "\t_ = h\n"
                "}\n"
            ),
        },
    )
    assert not any("resource::RPC::" in res for _s, res in non_connect), non_connect

    ambiguous = _run_exposes(
        tmp_path / "ambiguous",
        {
            "go.mod": "module example.com/app\n\ngo 1.22\n",
            "gen/userv1connect/user.connect.go": _CONNECT_GEN,
            "svca/impl.go": (
                "package server\n\n"
                "type Server struct{}\n\n"
                "func New() *Server {\n\treturn &Server{}\n}\n\n"
                "func (s *Server) GetUser(id string) error {\n\treturn nil\n}\n"
            ),
            "svcb/impl.go": (
                "package server\n\n"
                "type Server struct{}\n\n"
                "func New() *Server {\n\treturn &Server{}\n}\n\n"
                "func (s *Server) GetUser(id string) error {\n\treturn nil\n}\n"
            ),
            "main.go": (
                "package main\n\n"
                'import "example.com/app/gen/userv1connect"\n'
                'import "example.com/app/svca"\n'
                'import "example.com/app/svcb"\n\n'
                "func main() {\n"
                "\tuSrv := server.New()\n"
                "\tpath, handler := userv1connect.NewUserServiceHandler(uSrv)\n"
                "\t_ = path\n"
                "\t_ = handler\n"
                "}\n"
            ),
        },
    )
    assert not any("resource::RPC::" in res for _s, res in ambiguous), ambiguous


def test_promoted_method_from_embedded_base_exposes(tmp_path: Path) -> None:
    # Direct embed, many embedded siblings, deep promotion chain, diamond
    # embedding, and pointer-embedded cross-package base.
    direct_dir = tmp_path / "direct"
    direct_rels = _run_exposes(
        direct_dir,
        {
            "go.mod": "module example.com/app\n\ngo 1.22\n",
            "gen/userv1connect/user.connect.go": _CONNECT_GEN,
            "main.go": (
                "package main\n\n"
                'import "example.com/app/gen/userv1connect"\n\n'
                "type Base struct{}\n\n"
                "func (b *Base) GetUser(id string) error {\n\treturn nil\n}\n\n"
                "type Impl struct {\n\tBase\n}\n\n"
                "func (i *Impl) PutUser(id string) error {\n\treturn nil\n}\n\n"
                "func main() {\n"
                "\tpath, handler := userv1connect.NewUserServiceHandler(&Impl{})\n"
                "\t_ = path\n"
                "\t_ = handler\n"
                "}\n"
            ),
        },
    )
    assert (
        f"{direct_dir.name}.main.Impl.PutUser",
        "resource::RPC::UserService.PutUser",
    ) in direct_rels, direct_rels
    assert (
        f"{direct_dir.name}.main.Base.GetUser",
        "resource::RPC::UserService.GetUser",
    ) in direct_rels, direct_rels

    fillers = "".join(f"type Filler{i} struct{{}}\n\n" for i in range(9))
    embeds = "".join(f"\tFiller{i}\n" for i in range(9))
    siblings_dir = tmp_path / "siblings"
    sib_rels = _run_exposes(
        siblings_dir,
        {
            "go.mod": "module example.com/app\n\ngo 1.22\n",
            "gen/userv1connect/user.connect.go": _CONNECT_GEN,
            "main.go": (
                "package main\n\n"
                'import "example.com/app/gen/userv1connect"\n\n'
                + fillers
                + "type Base struct{}\n\n"
                "func (b *Base) GetUser(id string) error {\n\treturn nil\n}\n\n"
                "type Impl struct {\n" + embeds + "\tBase\n}\n\n"
                "func main() {\n"
                "\tpath, handler := userv1connect.NewUserServiceHandler(&Impl{})\n"
                "\t_ = path\n"
                "\t_ = handler\n"
                "}\n"
            ),
        },
    )
    assert (
        f"{siblings_dir.name}.main.Base.GetUser",
        "resource::RPC::UserService.GetUser",
    ) in sib_rels, sib_rels

    chain = "type A6 struct {\n\tBase\n}\n\n" + "".join(
        f"type A{i} struct {{\n\tA{i + 1}\n}}\n\n" for i in range(5, 0, -1)
    )
    deep_dir = tmp_path / "deep"
    deep_rels = _run_exposes(
        deep_dir,
        {
            "go.mod": "module example.com/app\n\ngo 1.22\n",
            "gen/userv1connect/user.connect.go": _CONNECT_GEN,
            "main.go": (
                "package main\n\n"
                'import "example.com/app/gen/userv1connect"\n\n'
                "type Base struct{}\n\n"
                "func (b *Base) GetUser(id string) error {\n\treturn nil\n}\n\n"
                + chain
                + "type Impl struct {\n\tA1\n}\n\n"
                "func main() {\n"
                "\tpath, handler := userv1connect.NewUserServiceHandler(&Impl{})\n"
                "\t_ = path\n"
                "\t_ = handler\n"
                "}\n"
            ),
        },
    )
    assert (
        f"{deep_dir.name}.main.Base.GetUser",
        "resource::RPC::UserService.GetUser",
    ) in deep_rels, deep_rels

    diamond_dir = tmp_path / "diamond"
    diamond_rels = _run_exposes(
        diamond_dir,
        {
            "go.mod": "module example.com/app\n\ngo 1.22\n",
            "gen/userv1connect/user.connect.go": _CONNECT_GEN,
            "main.go": (
                "package main\n\n"
                'import "example.com/app/gen/userv1connect"\n\n'
                "type Base struct{}\n\n"
                "func (b *Base) GetUser(id string) error {\n\treturn nil\n}\n\n"
                "type A4 struct {\n\tBase\n}\n\n"
                "type A3 struct {\n\tA4\n}\n\n"
                "type A2 struct {\n\tA3\n}\n\n"
                "type A1 struct {\n\tA2\n}\n\n"
                "type Impl struct {\n\tA1\n\tA4\n}\n\n"
                "func main() {\n"
                "\tpath, handler := userv1connect.NewUserServiceHandler(&Impl{})\n"
                "\t_ = path\n"
                "\t_ = handler\n"
                "}\n"
            ),
        },
    )
    assert (
        f"{diamond_dir.name}.main.Base.GetUser",
        "resource::RPC::UserService.GetUser",
    ) in diamond_rels, diamond_rels

    xpkg_dir = tmp_path / "xpkg"
    xpkg_rels = _run_exposes(
        xpkg_dir,
        {
            "go.mod": "module example.com/app\n\ngo 1.22\n",
            "gen/userv1connect/user.connect.go": _CONNECT_GEN,
            "base/base.go": (
                "package base\n\n"
                "type Base struct{}\n\n"
                "func (b *Base) GetUser(id string) error {\n\treturn nil\n}\n"
            ),
            "main.go": (
                "package main\n\n"
                'import "example.com/app/gen/userv1connect"\n'
                'import "example.com/app/base"\n\n'
                "type Impl struct {\n\t*base.Base\n}\n\n"
                "func (i *Impl) PutUser(id string) error {\n\treturn nil\n}\n\n"
                "func main() {\n"
                "\tpath, handler := userv1connect.NewUserServiceHandler(&Impl{})\n"
                "\t_ = path\n"
                "\t_ = handler\n"
                "}\n"
            ),
        },
    )
    assert (
        f"{xpkg_dir.name}.base.base.Base.GetUser",
        "resource::RPC::UserService.GetUser",
    ) in xpkg_rels, xpkg_rels


def test_unimplemented_embed_does_not_expose_stubs(tmp_path: Path) -> None:
    # connect-go servers embed the generated `Unimplemented<Stem>Handler` for
    # forward compatibility; its promoted stubs are NOT served RPCs.
    gen = _CONNECT_GEN + (
        "\ntype UnimplementedUserServiceHandler struct{}\n\n"
        "func (UnimplementedUserServiceHandler) GetUser(id string) error {\n"
        "\treturn nil\n"
        "}\n\n"
        "func (UnimplementedUserServiceHandler) PutUser(id string) error {\n"
        "\treturn nil\n"
        "}\n"
    )
    files = {
        "go.mod": "module example.com/app\n\ngo 1.22\n",
        "gen/userv1connect/user.connect.go": gen,
        "main.go": (
            "package main\n\n"
            'import "example.com/app/gen/userv1connect"\n\n'
            "type Impl struct {\n"
            "\tuserv1connect.UnimplementedUserServiceHandler\n"
            "}\n\n"
            "func (i *Impl) GetUser(id string) error {\n\treturn nil\n}\n\n"
            "func main() {\n"
            "\tpath, handler := userv1connect.NewUserServiceHandler(&Impl{})\n"
            "\t_ = path\n"
            "\t_ = handler\n"
            "}\n"
        ),
    }
    rels = _run_exposes(tmp_path, files)
    project = tmp_path.name
    assert (
        f"{project}.main.Impl.GetUser",
        "resource::RPC::UserService.GetUser",
    ) in rels, rels
    assert not any(res.endswith("PutUser") for _s, res in rels), rels


def test_shadowed_qualifier_is_not_a_wiring(tmp_path: Path) -> None:
    # Earlier nested decoy binding, shadow after wiring, shadow in closed block,
    # and active shadowed qualifier.
    decoy_dir = tmp_path / "decoy"
    decoy_rels = _run_exposes(
        decoy_dir,
        {
            "go.mod": "module example.com/app\n\ngo 1.22\n",
            "gen/userv1connect/user.connect.go": _CONNECT_GEN,
            "svc/server.go": (
                "package server\n\n"
                "type Server struct{}\n\n"
                "func New() *Server {\n\treturn &Server{}\n}\n\n"
                "func (s *Server) GetUser(id string) error {\n\treturn nil\n}\n"
            ),
            "decoy/decoy.go": (
                "package decoy\n\n"
                "type Decoy struct{}\n\n"
                "func New() *Decoy {\n\treturn &Decoy{}\n}\n\n"
                "func (d *Decoy) GetUser(id string) error {\n\treturn nil\n}\n"
            ),
            "main.go": (
                "package main\n\n"
                'import "example.com/app/gen/userv1connect"\n'
                'import "example.com/app/svc"\n'
                'import "example.com/app/decoy"\n\n'
                "func main() {\n"
                "\t{\n"
                "\t\tuSrv := decoy.New()\n"
                "\t\t_ = uSrv\n"
                "\t}\n"
                "\tuSrv := server.New()\n"
                "\tpath, handler := userv1connect.NewUserServiceHandler(uSrv)\n"
                "\t_ = path\n"
                "\t_ = handler\n"
                "}\n"
            ),
        },
    )
    assert (
        f"{decoy_dir.name}.svc.server.Server.GetUser",
        "resource::RPC::UserService.GetUser",
    ) in decoy_rels, decoy_rels
    assert not any("Decoy" in src for src, _r in decoy_rels), decoy_rels

    after_dir = tmp_path / "after"
    after_rels = _run_exposes(
        after_dir,
        {
            "go.mod": "module example.com/app\n\ngo 1.22\n",
            "gen/userv1connect/user.connect.go": _CONNECT_GEN,
            "main.go": (
                "package main\n\n"
                'import "example.com/app/gen/userv1connect"\n\n'
                "type Faker struct{}\n\n"
                "type Impl struct{}\n\n"
                "func (i *Impl) GetUser(id string) error {\n\treturn nil\n}\n\n"
                "func main() {\n"
                "\tpath, handler := userv1connect.NewUserServiceHandler(&Impl{})\n"
                "\t_ = path\n"
                "\t_ = handler\n"
                "\tuserv1connect := Faker{}\n"
                "\t_ = userv1connect\n"
                "}\n"
            ),
        },
    )
    assert (
        f"{after_dir.name}.main.Impl.GetUser",
        "resource::RPC::UserService.GetUser",
    ) in after_rels, after_rels

    closed_dir = tmp_path / "closed"
    closed_rels = _run_exposes(
        closed_dir,
        {
            "go.mod": "module example.com/app\n\ngo 1.22\n",
            "gen/userv1connect/user.connect.go": _CONNECT_GEN,
            "main.go": (
                "package main\n\n"
                'import "example.com/app/gen/userv1connect"\n\n'
                "type Faker struct{}\n\n"
                "type Impl struct{}\n\n"
                "func (i *Impl) GetUser(id string) error {\n\treturn nil\n}\n\n"
                "func main() {\n"
                "\t{\n"
                "\t\tuserv1connect := Faker{}\n"
                "\t\t_ = userv1connect\n"
                "\t}\n"
                "\tpath, handler := userv1connect.NewUserServiceHandler(&Impl{})\n"
                "\t_ = path\n"
                "\t_ = handler\n"
                "}\n"
            ),
        },
    )
    assert (
        f"{closed_dir.name}.main.Impl.GetUser",
        "resource::RPC::UserService.GetUser",
    ) in closed_rels, closed_rels

    active_rels = _run_exposes(
        tmp_path / "active",
        {
            "go.mod": "module example.com/app\n\ngo 1.22\n",
            "gen/userv1connect/user.connect.go": _CONNECT_GEN,
            "main.go": (
                "package main\n\n"
                'import "example.com/app/gen/userv1connect"\n\n'
                "type Faker struct{}\n\n"
                "func (f Faker) NewUserServiceHandler(v any) (string, int) {\n"
                '\treturn "", 0\n'
                "}\n\n"
                "type Impl struct{}\n\n"
                "func (i *Impl) GetUser(id string) error {\n\treturn nil\n}\n\n"
                "func main() {\n"
                "\timpl := &Impl{}\n"
                "\tuserv1connect := Faker{}\n"
                "\tpath, handler := userv1connect.NewUserServiceHandler(impl)\n"
                "\t_ = path\n"
                "\t_ = handler\n"
                "}\n"
            ),
        },
    )
    assert not any("resource::RPC::" in res for _s, res in active_rels), active_rels
