# Handle-aware I/O for the lean non-Python walk (issue #714): a call binding
# a resource handle (`os.OpenFile`, `fs.createWriteStream`, `new FileWriter`,
# `File::open`, `std::ifstream f("x")`) attributes later method calls on the
# bound variable to the constructor's resource, exactly as Python's handle
# walk does for `open()` / `sqlite3.connect()`.
from __future__ import annotations

from pathlib import Path
from unittest.mock import MagicMock

from codebase_rag import constants as cs
from codebase_rag.capture import resolve_capture
from codebase_rag.graph_updater import GraphUpdater
from codebase_rag.parser_loader import load_parsers
from codebase_rag.parsers.io_access.processor import IOAccessProcessor

READS_FROM = cs.RelationshipType.READS_FROM.value
WRITES_TO = cs.RelationshipType.WRITES_TO.value
_CAPTURE_IO = resolve_capture([cs.CaptureGroup.IO.value])
_RPC = "resource::RPC::UserService.GetUser"


def _run_io(tmp_path: Path, files: dict[str, str]) -> set[tuple[str, str, str]]:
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
        (c.args[0][2], str(c.args[1]), c.args[2][2])
        for c in mock.ensure_relationship_batch.call_args_list
        if str(c.args[1]) in (READS_FROM, WRITES_TO)
    }


def _has(rels: set[tuple[str, str, str]], caller: str, rel: str, resource: str) -> bool:
    return any(
        a.partition("(")[0].endswith(caller)
        and r == rel
        and b == resource.replace("{project}", a.split(".", 1)[0])
        for a, r, b in rels
    )


def test_go_handles_and_scoping(tmp_path: Path) -> None:
    files = {
        "main.go": (
            "package main\n\n"
            'import (\n\t"database/sql"\n\t"net"\n\t"os"\n)\n\n'
            'func save(s string) {\n\tf, _ := os.OpenFile("w.txt", os.O_WRONLY, 0644)\n\tf.WriteString(s)\n}\n'
            'func load(buf []byte) {\n\tf, _ := os.OpenFile("r.txt", os.O_RDONLY, 0)\n\tf.Read(buf)\n}\n'
            'func fetch() {\n\tdb, _ := sql.Open("postgres", "dsn")\n\tdb.Query("SELECT 1")\n}\n'
            'func store() {\n\tdb, _ := sql.Open("postgres", "dsn")\n\tdb.Exec("INSERT INTO t VALUES (1)")\n}\n'
            'func send(p []byte) {\n\tc, _ := net.Dial("tcp", "example.com:80")\n\tc.Write(p)\n}\n'
            'func aliased(s string) {\n\tf, _ := os.OpenFile("alias.txt", os.O_WRONLY, 0644)\n\tg := f\n\tg.WriteString(s)\n}\n'
            'func rebound(s string, other File) {\n\tw, _ := os.OpenFile("rebind.txt", os.O_WRONLY, 0644)\n\tw = other\n\tw.WriteString(s)\n}\n'
            'func scoped(f Reader, buf []byte) {\n\t{\n\t\tf, _ := os.OpenFile("scoped.txt", os.O_RDONLY, 0)\n\t\t_ = f\n\t}\n\tf.Read(buf)\n}\n'
            "func unbound(w Writer, s string) {\n\tw.WriteString(s)\n}\n"
        )
    }
    rels = _run_io(tmp_path, files)
    assert _has(rels, "main.save", WRITES_TO, "resource::FILE::w.txt")
    assert _has(rels, "main.load", READS_FROM, "resource::FILE::r.txt")
    assert _has(rels, "main.fetch", READS_FROM, "resource::DATABASE::dsn")
    assert _has(rels, "main.store", WRITES_TO, "resource::DATABASE::dsn")
    assert _has(rels, "main.send", WRITES_TO, "resource::SOCKET::example.com:80")
    assert _has(rels, "main.aliased", WRITES_TO, "resource::FILE::alias.txt")
    assert not _has(rels, "main.rebound", WRITES_TO, "resource::FILE::rebind.txt")
    assert not _has(rels, "main.scoped", READS_FROM, "resource::FILE::scoped.txt")
    assert not any(a.endswith("main.unbound") for a, _, _ in rels)


def test_js_stream_handles(tmp_path: Path) -> None:
    files = {
        "app.js": (
            "const fs = require('fs');\n"
            "function save(d) { const ws = fs.createWriteStream('out.txt'); ws.write(d); }\n"
            "function load() { const rs = fs.createReadStream('in.txt'); rs.read(); }\n"
            "function finish(d) { const ws = fs.createWriteStream('log.txt'); ws.end(d); }\n"
            "function unbound(ws, d) { ws.write(d); }\n"
        )
    }
    rels = _run_io(tmp_path, files)
    assert _has(rels, "app.save", WRITES_TO, "resource::FILE::out.txt")
    assert _has(rels, "app.load", READS_FROM, "resource::FILE::in.txt")
    assert _has(rels, "app.finish", WRITES_TO, "resource::FILE::log.txt")
    assert not any(a.endswith("app.unbound") for a, _, _ in rels)


def test_java_file_wrapper_and_sql_handles(tmp_path: Path) -> None:
    files = {
        "A.java": (
            "import java.io.*;\n"
            "import java.nio.file.*;\n"
            "import java.sql.*;\n"
            "import java.util.Scanner;\n"
            "class A {\n"
            '  void save(String s) throws Exception { FileWriter w = new FileWriter("out.txt"); w.write(s); }\n'
            '  void buf() throws Exception { BufferedReader br = new BufferedReader(new FileReader("in.txt")); br.readLine(); }\n'
            '  void pathOf() throws Exception { var r = Files.newBufferedReader(Path.of("cfg.txt")); r.readLine(); }\n'
            "  void db(String url) throws Exception {\n"
            "    Connection c = DriverManager.getConnection(url);\n"
            '    Statement st = c.createStatement(); st.executeQuery("SELECT 1");\n'
            "  }\n"
            '  void fqn(String s) throws Exception { java.io.FileWriter w = new java.io.FileWriter("fqn.txt"); w.write(s); }\n'
            '  void scan() throws Exception { Scanner sc = new Scanner(new File("data.csv")); sc.nextLine(); }\n'
            '  void pw(String s) throws Exception { PrintWriter pw = new PrintWriter("report.txt"); pw.println(s); }\n'
            "  void refine(String url) throws Exception {\n"
            "    Connection c = DriverManager.getConnection(url);\n"
            '    Statement st = c.createStatement(); st.execute("SELECT * FROM t");\n'
            "  }\n"
            '  void twr() throws Exception { try (BufferedReader br = new BufferedReader(new FileReader("twr.txt"))) { br.readLine(); } }\n'
            "}\n"
        ),
        "Shadow.java": (
            "import java.nio.file.Files;\n"
            "class Shadow {\n"
            "  static class Path { static java.nio.file.Path of(String p) { return null; } }\n"
            '  void load() throws Exception { var r = Files.newBufferedReader(Path.of("shad.txt")); r.readLine(); }\n'
            "}\n"
        ),
    }
    rels = _run_io(tmp_path, files)
    assert _has(rels, "A.save", WRITES_TO, "resource::FILE::out.txt")
    assert _has(rels, "A.buf", READS_FROM, "resource::FILE::in.txt")
    assert _has(rels, "A.pathOf", READS_FROM, "resource::FILE::cfg.txt")
    assert _has(rels, "Shadow.load", READS_FROM, "resource::FILE::shad.txt")
    assert _has(rels, "A.db", READS_FROM, "resource::DATABASE::<dynamic>")
    assert _has(rels, "A.fqn", WRITES_TO, "resource::FILE::fqn.txt")
    assert _has(rels, "A.scan", READS_FROM, "resource::FILE::data.csv")
    assert _has(rels, "A.pw", WRITES_TO, "resource::FILE::report.txt")
    assert _has(rels, "A.refine", READS_FROM, "resource::DATABASE::<dynamic>")
    assert not _has(rels, "A.refine", WRITES_TO, "resource::DATABASE::<dynamic>")
    assert _has(rels, "A.twr", READS_FROM, "resource::FILE::twr.txt")


def test_rust_cpp_and_python_cursor_handles(tmp_path: Path) -> None:
    files = {
        "rs_h.rs": (
            "use std::fs::File;\n"
            "use std::io::{BufRead, BufReader, Read, Write};\n"
            "fn load() -> std::io::Result<()> {\n"
            '    let mut f = File::open("in.txt")?;\n'
            "    let mut s = String::new(); f.read_to_string(&mut s)?; Ok(())\n"
            "}\n"
            "fn save(s: &str) {\n"
            '    let mut out = File::create("out.txt").unwrap();\n'
            "    out.write_all(s.as_bytes()).unwrap();\n"
            "}\n"
            "fn fqn() -> std::io::Result<()> {\n"
            '    let mut f = std::fs::File::open("cfg.toml")?;\n'
            "    let mut s = String::new(); f.read_to_string(&mut s)?; Ok(())\n"
            "}\n"
            "fn wrapped() -> std::io::Result<()> {\n"
            '    let f = File::open("wrap.txt")?;\n'
            "    let mut r = BufReader::new(f);\n"
            "    let mut line = String::new(); r.read_line(&mut line)?; Ok(())\n"
            "}\n"
        ),
        "cpp_h.cpp": (
            "#include <fstream>\n"
            'void save(const std::string& line) { std::ofstream out("out.txt"); out << line; }\n'
            'void load() { std::ifstream in("in.txt"); std::string w; in >> w; }\n'
            'void blob(const char* b, int n) { std::ofstream out("blob.bin"); out.write(b, n); }\n'
            "void dyn(const std::string& path) { std::ifstream d(path); std::string w; d >> w; }\n"
            "int shift(int x) { int y = x << 2; return y >> 1; }\n"
        ),
        "m.py": (
            "import sqlite3\n\n"
            "def fetch():\n    conn = sqlite3.connect('a.db')\n    cur = conn.cursor()\n    cur.fetchall()\n\n"
            "def query():\n    conn = sqlite3.connect('b.db')\n    cur = conn.cursor()\n    cur.execute('SELECT * FROM t')\n"
        ),
    }
    rels = _run_io(tmp_path, files)
    assert _has(rels, "rs_h.load", READS_FROM, "resource::FILE::in.txt")
    assert _has(rels, "rs_h.save", WRITES_TO, "resource::FILE::out.txt")
    assert _has(rels, "rs_h.fqn", READS_FROM, "resource::FILE::cfg.toml")
    assert _has(rels, "rs_h.wrapped", READS_FROM, "resource::FILE::wrap.txt")
    assert _has(rels, "cpp_h.save", WRITES_TO, "resource::FILE::out.txt")
    assert _has(rels, "cpp_h.load", READS_FROM, "resource::FILE::in.txt")
    assert _has(rels, "cpp_h.blob", WRITES_TO, "resource::FILE::blob.bin")
    assert _has(rels, "cpp_h.dyn", READS_FROM, "resource::FILE::<dynamic>")
    assert not any(a.endswith("cpp_h.shift") for a, _, _ in rels)
    assert _has(rels, "m.fetch", READS_FROM, "resource::DATABASE::a.db")
    assert _has(rels, "m.query", READS_FROM, "resource::DATABASE::b.db")


def test_go_sprintf_urls(tmp_path: Path) -> None:
    files = {
        "a/main.go": (
            'package a\n\nimport (\n\t"fmt"\n\t"net/http"\n\t"strings"\n)\n\n'
            'func fetchProduct(id int) { http.Get(fmt.Sprintf("http://svc:8000/products/%d", id)) }\n'
            'func fetchSale(id int) { http.Get(fmt.Sprintf("http://svc:8000/sale100%%/%v", id)) }\n'
            "func fetchAny(tpl string, id int) { http.Get(fmt.Sprintf(tpl, id)) }\n"
            "func fetchTrim(raw string) { http.Get(strings.TrimSpace(raw)) }\n"
            'func fetchReview(id int, s string) { http.Get(fmt.Sprintf("http://svc:8000/products/%[1]d/reviews/%[2]s", id, s)) }\n'
            'func fetchScore(w, p int, v float64) { http.Get(fmt.Sprintf("http://svc:8000/scores/%[3]*.[2]*[1]f", v, p, w)) }\n'
            "func fetchRaw(id int) { http.Get(fmt.Sprintf(`http://svc:8000/raw/%d`, id)) }\n"
        ),
        "b/dot.go": (
            'package b\n\nimport (\n\t. "fmt"\n\t"net/http"\n)\n\n'
            'func fetchDot(id int) { http.Get(Sprintf("http://svc:8000/dot/%d", id)) }\n'
        ),
    }
    rels = _run_io(tmp_path, files)
    assert _has(
        rels,
        "fetchProduct",
        READS_FROM,
        "resource::NETWORK::http://svc:8000/products/{*}",
    )
    assert _has(
        rels, "fetchSale", READS_FROM, "resource::NETWORK::http://svc:8000/sale100%/{*}"
    )
    assert _has(rels, "fetchAny", READS_FROM, "resource::NETWORK::<dynamic>")
    assert _has(rels, "fetchTrim", READS_FROM, "resource::NETWORK::<dynamic>")
    assert _has(
        rels,
        "fetchReview",
        READS_FROM,
        "resource::NETWORK::http://svc:8000/products/{*}/reviews/{*}",
    )
    assert _has(
        rels, "fetchScore", READS_FROM, "resource::NETWORK::http://svc:8000/scores/{*}"
    )
    assert _has(
        rels, "fetchRaw", READS_FROM, "resource::NETWORK::http://svc:8000/raw/{*}"
    )
    assert _has(
        rels, "fetchDot", READS_FROM, "resource::NETWORK::http://svc:8000/dot/{*}"
    )


def test_go_rpc_client_constructor_sinks(tmp_path: Path) -> None:
    files = {
        "pos/main.go": (
            "package pos\n\n"
            'import "example.com/gen/user/v1/userv1connect"\n\n'
            "func direct(base string) {\n\tc := userv1connect.NewUserServiceClient(nil, base)\n\tc.GetUser(nil, nil)\n}\n"
            "func alias(base string) {\n\tc := userv1connect.NewUserServiceClient(nil, base)\n\tg := c\n\tg.GetUser(nil, nil)\n}\n"
            "func unexp(base string) {\n\tc := userv1connect.NewUserServiceClient(nil, base)\n\tc.close()\n}\n"
            'func shadowed(userv1connect FakeFactory) {\n\tc := userv1connect.NewUserServiceClient(nil, "")\n\tc.GetUser(nil, nil)\n}\n'
        ),
        "ali/main.go": (
            "package ali\n\n"
            'import userv1 "example.com/gen/user/v1/userv1connect"\n\n'
            "func aliased(base string) {\n\tc := userv1.NewUserServiceClient(nil, base)\n\tc.GetUser(nil, nil)\n}\n"
        ),
        "neg/main.go": (
            "package neg\n\n"
            'import "example.com/api"\n\n'
            "func nonConnect(base string) {\n\tc := api.NewHTTPClient(base)\n\tc.Get(nil)\n}\n"
            "func bare() {\n\tc := NewFooClient()\n\tc.Call(nil)\n}\n"
            "func unimported() {\n\tc := fooconnect.NewBarClient()\n\tc.Do(nil)\n}\n"
        ),
    }
    rels = _run_io(tmp_path, files)
    assert _has(rels, "direct", READS_FROM, _RPC)
    assert _has(rels, "direct", WRITES_TO, _RPC)
    assert _has(rels, "alias", READS_FROM, _RPC)
    assert _has(rels, "aliased", READS_FROM, _RPC)
    for neg in ("unexp", "shadowed", "nonConnect", "bare", "unimported"):
        assert not any(
            a.endswith(f".{neg}") and "resource::RPC::" in b for a, _, b in rels
        ), neg


def test_go_rpc_typed_client_field_and_param_evidence(tmp_path: Path) -> None:
    files = {
        "ok/auth.go": (
            "package ok\n\n"
            'import "example.com/gen/user/v1/userv1connect"\n\n'
            "type Auth struct { userClient userv1connect.UserServiceClient }\n"
            "type Admin struct { userClient userv1connect.UserServiceClient }\n"
            "type Ptr struct { ptrClient *userv1connect.UserServiceClient }\n"
            "func (a *Auth) Lookup() { a.userClient.GetUser(nil, nil) }\n"
            "func (p *Ptr) LookupPtr() { p.ptrClient.GetUser(nil, nil) }\n"
            "func Fetch(cl userv1connect.UserServiceClient) { cl.GetUser(nil, nil) }\n"
        ),
        "nonconn/auth.go": (
            'package nonconn\n\nimport "example.com/api"\n\n'
            "type Auth struct { userClient api.HTTPClient }\n"
            "func (a *Auth) Lookup() { a.userClient.GetUser(nil) }\n"
        ),
        "collide/auth.go": (
            "package collide\n\n"
            'import "example.com/gen/user/v1/userv1connect"\n'
            'import "example.com/gen/billing/v1/billingv1connect"\n\n'
            "type Auth struct { userClient userv1connect.UserServiceClient }\n"
            "type Billing struct { userClient billingv1connect.BillingServiceClient }\n"
            "func (a *Auth) Lookup() { a.userClient.GetUser(nil, nil) }\n"
        ),
    }
    rels = _run_io(tmp_path, files)
    assert _has(rels, "ok.auth.Auth.Lookup", READS_FROM, _RPC)
    assert _has(rels, "ok.auth.Auth.Lookup", WRITES_TO, _RPC)
    assert _has(rels, "ok.auth.Ptr.LookupPtr", READS_FROM, _RPC)
    assert _has(rels, "ok.auth.Fetch", READS_FROM, _RPC)
    assert not any("nonconn" in a and "resource::RPC::" in b for a, _, b in rels)
    assert not any("collide" in a and "resource::RPC::" in b for a, _, b in rels)


def test_go_rpc_cross_file_package_and_test_isolation(tmp_path: Path) -> None:
    # Sibling file binds, receiver collision across packages stays in own package,
    # external `_test.go` neither blocks production nor consumes production fields,
    # and `.ts`/`.go` stem collision preserves directory-level package grouping.
    files = {
        "aaa/server.go": "package aaa\n\ntype Server struct{}\nfunc (s *Server) Unrelated() {}\n",
        "svc/service.ts": "export const unrelated = 1\n",
        "svc/service.go": (
            "package svc\n\n"
            'import "example.com/gen/user/v1/userv1connect"\n\n'
            "type Server struct { userClient userv1connect.UserServiceClient }\n"
        ),
        "svc/create.go": (
            "package svc\n\nfunc (s *Server) Create() { s.userClient.GetUser(nil, nil) }\n"
        ),
        "svc/helpers_test.go": (
            "package svc_test\n\n"
            "type Server struct{}\nfunc (s *Server) Create() {}\n"
            "type harness struct { userClient fakeClient }\n"
            "func (h *harness) run() { h.userClient.GetUser(nil, nil) }\n"
        ),
        "other/create.go": (
            "package other\n\nfunc (s *Server) Create() { s.userClient.GetUser(nil, nil) }\n"
        ),
        "testonly/service_test.go": (
            "package testonly\n\n"
            'import "example.com/gen/user/v1/userv1connect"\n\n'
            "type fakeServer struct { userClient userv1connect.UserServiceClient }\n"
            "func (s *fakeServer) run() { s.userClient.GetUser(nil, nil) }\n"
        ),
        "testonly/create.go": (
            "package testonly\n\nfunc (s *Server) Create() { s.userClient.GetUser(nil, nil) }\n"
        ),
    }
    rels = _run_io(tmp_path, files)
    rpc_reads = [a for a, r, b in rels if b == _RPC and r == READS_FROM]
    assert rpc_reads, rels
    assert all(
        ".svc.service" in a and a.endswith(".Server.Create") for a in rpc_reads
    ), rpc_reads
    assert not any(
        ("other." in a or "testonly." in a or "harness" in a) and "resource::RPC::" in b
        for a, _, b in rels
    )


def test_go_rpc_processor_refresh_and_disambiguated_module(tmp_path: Path) -> None:
    parsers, _ = load_parsers()
    caller_src = (
        "package svc\n\nfunc (s *Server) Create() {\n"
        "\ts.userClient.GetUser(nil, nil)\n}\n"
    )
    decl_v1 = "package svc\n\ntype Server struct{}\n"
    decl_v2 = (
        "package svc\n\n"
        'import "example.com/gen/user/v1/userv1connect"\n\n'
        "type Server struct { userClient userv1connect.UserServiceClient }\n"
    )
    caller_tree = parsers["go"].parse(caller_src.encode())
    caller_fn = next(
        c
        for c in caller_tree.root_node.named_children
        if c.type == "method_declaration"
    )
    decl_path = tmp_path / "svc" / "service.go"

    class _FakeCache:
        def __init__(self, src: str) -> None:
            self.entry = (
                parsers["go"].parse(src.encode()).root_node,
                cs.SupportedLanguage.GO,
            )

        def load(self, key: Path) -> tuple[object, cs.SupportedLanguage]:
            return self.entry

    # 1. Sibling re-parse invalidates package aggregate cache.
    cache = _FakeCache(decl_v1)
    imp = MagicMock()
    imp.import_mapping = {
        "proj.svc.service": {"userv1connect": "example.com/gen/user/v1/userv1connect"},
        "proj.svc.create": {},
    }
    proc = IOAccessProcessor(
        MagicMock(),
        imp,
        selection=resolve_capture([cs.CaptureGroup.IO.value]),
        module_paths={"proj.svc.service": decl_path},
        ast_cache=cache,  # type: ignore[arg-type]
    )
    assert proc._go_rpc_fields(caller_fn, "proj.svc.create", {}) == {}
    cache.entry = (
        parsers["go"].parse(decl_v2.encode()).root_node,
        cs.SupportedLanguage.GO,
    )
    assert proc._go_rpc_fields(caller_fn, "proj.svc.create", {}) == {
        "userClient": "UserService"
    }

    # 2. Extension-disambiguated declaring module qn still groups by directory.
    imp2 = MagicMock()
    imp2.import_mapping = {
        "proj.svc.service.go": {
            "userv1connect": "example.com/gen/user/v1/userv1connect"
        },
        "proj.svc.create": {},
    }
    proc2 = IOAccessProcessor(
        MagicMock(),
        imp2,
        selection=resolve_capture([cs.CaptureGroup.IO.value]),
        module_paths={
            "proj.svc.service.go": decl_path,
            "proj.svc.create": tmp_path / "svc" / "create.go",
        },
        ast_cache=_FakeCache(decl_v2),  # type: ignore[arg-type]
    )
    assert proc2._go_rpc_fields(caller_fn, "proj.svc.create", {}) == {
        "userClient": "UserService"
    }


def test_ts_generated_client_sinks(tmp_path: Path) -> None:
    files = {
        "sdk.ts": (
            "export class AuthClient {\n"
            "  client: any;\n"
            "  cache: any;\n"
            "  getUser(o?: any) { return (o?.client ?? this.client).get({ url: '/auth/users/requesting', ...o }); }\n"
            "  createUser(o?: any) { return (o?.client ?? this.client).post({ url: '/auth/users', ...o }); }\n"
            "  del() { return this.client.delete({ url: '/auth/users/1' }); }\n"
            "  quoted() { return this.client.get({ \"url\": '/q' }); }\n"
            "  tmpl(id: string) { return this.client.get({ url: `/users/${id}` }); }\n"
            "  noUrl() { return this.client.get({ path: '/auth/users' }); }\n"
            "  emptyUrl() { return this.client.get({ url: '' }); }\n"
            "  nested() { return this.client.cache.get({ url: '/entry' }); }\n"
            "  mixed(flag: boolean) { return (flag ? this.client : this.cache).get({ url: '/entry' }); }\n"
            "}\n"
            "export function lookup(map: Map<any, any>) { return map.get({ url: '/not-a-request' }); }\n"
        ),
    }
    rels = _run_io(tmp_path, files)
    assert _has(
        rels,
        "sdk.AuthClient.getUser",
        READS_FROM,
        "resource::NETWORK::{project}::/auth/users/requesting",
    )
    assert _has(
        rels,
        "sdk.AuthClient.createUser",
        WRITES_TO,
        "resource::NETWORK::{project}::/auth/users",
    )
    assert _has(
        rels,
        "sdk.AuthClient.del",
        WRITES_TO,
        "resource::NETWORK::{project}::/auth/users/1",
    )
    assert _has(
        rels, "sdk.AuthClient.quoted", READS_FROM, "resource::NETWORK::{project}::/q"
    )
    assert _has(
        rels,
        "sdk.AuthClient.tmpl",
        READS_FROM,
        "resource::NETWORK::{project}::/users/{id}",
    )
    assert not any(
        a.endswith(".emptyUrl") and b == "resource::NETWORK::" for a, _, b in rels
    ), rels
    for neg in ("noUrl", "nested", "mixed", "lookup"):
        assert not any(
            a.endswith(f".{neg}") and "resource::NETWORK::" in b for a, _, b in rels
        ), neg
