# Threat model

This is the scanner's summary of
[docs/architecture/security.md](../docs/architecture/security.md), which is the
project's full security model. Where the two differ, that page wins.

## What this project does and where untrusted input enters

code-graph-rag (`cgr`, `code-graph-rag` on PyPI) parses a codebase into a
knowledge graph (an embedded SQLite graph by default, or Memgraph, Neo4j or
ArcadeDB), optionally embeds it for semantic search, answers deterministic
queries about it and edits its code. It holds no LLM and runs no shell
commands on a client's behalf: the built-in chat agent and its shell and web
search tools are gone. Users reach it in two ways:

- the CLI (`cgr start --update-graph`, `cgr graph`, `cgr rename` and the other
  commands) and the Python SDK, which the user drives
- the MCP server (`cgr mcp-server`), which serves the graph and the file, edit
  and indexing tools to a coding agent such as Claude Code, over stdio by
  default or over streamable HTTP on `127.0.0.1:8080`

The person running `cgr` is trusted, as are their host, their account, the
environment and flags they start it with, the toolchains on their PATH and the
embedding provider they configure. Everything below is not:

- **The repository being indexed.** Every file in it is attacker-controlled:
  source in every supported language, build and config files
  (`compile_commands.json`, `go.mod`, `pom.xml`, `.csproj`, `pyproject.toml`,
  `package.json`), `.gitignore` and `.cgrignore`, symlinks, file names, and a
  `.git` directory if it arrives with one. `cgr` is normally started from
  inside that repository (`--repo-path` defaults to the current directory), so
  anything it reads from the working directory is repository content too,
  including a `.env` the repository ships.
- **MCP tool calls.** The client's model reads repository content, so it must be
  assumed prompt-injected. Every argument it passes to a tool (paths, Cypher,
  edit blocks, file contents, regular expressions, AST patterns) is untrusted.
- **Requests to the HTTP transport** without the bearer token, and any web page
  in the user's browser that can send requests to `127.0.0.1`.
- **Graph and vector store contents**, when the store is a shared or networked
  Memgraph, Neo4j, ArcadeDB or Qdrant that someone else can write to.

## Components that matter most / least

These matter most.

- Path confinement for the file tools: `ProjectFiles` in
  `codebase_rag/secure_files.py` (and `_win_secure_files.py`), which opens every
  path relative to a pinned project root without following links,
  `validate_project_path` in `codebase_rag/decorators.py`, and the tools in
  `codebase_rag/tools/` that read or write files (`file_reader.py`,
  `file_writer.py`, `file_editor.py`, `directory_lister.py`, `repo_search.py`,
  `ast_grep_service.py`, `code_retrieval.py`), plus the edit transactions in
  `codebase_rag/editing/` and the MCP handlers in `codebase_rag/mcp/tools.py`.
  Reads and writes must stay inside the project root, symlinks and races
  included.
- Files a tool must refuse even inside the root: `codebase_rag/sensitive_paths.py`
  keeps MCP reads and writes off credential files (unless
  `CGR_ALLOW_SENSITIVE_READS` or `CGR_ALLOW_SENSITIVE_WRITES` is exported) and
  every write out of git directories, whose config and hooks name programs that
  git runs.
- Programs cgr starts on an analysed repository. `codebase_rag/project_git.py`
  runs git so that nothing the repository's own config names is executed, and a
  `.env` in the working directory must not choose a program, redirect source or
  credentials to another machine, or open cgr to the network
  (`codebase_rag/config.py`).
- Indexing an untrusted repository must parse it, not run it. That covers the
  tree-sitter parsers in `codebase_rag/parsers/`, the repository walk and
  ignore handling, `parser_loader.py`, and every subprocess or import that
  indexing triggers with default settings: the Go frontend
  (`parsers/go_frontend/`, on by default when `go` is installed), the libclang
  layer of the C/C++ frontend (`parsers/cpp_frontend/`, on by default with the
  `cpp` extra and a compilation database), the TypeScript and Dart frontends
  (`parsers/ts_frontend/` and `parsers/dart_frontend/`, on by default when their
  toolchains are installed), Lombok preprocessing
  (`parsers/java_lombok.py`, which runs delombok in the default Java mode
  whenever a Lombok JAR is configured or found in `~/.m2` and the repository's
  build files mention Lombok), and `parsers/stdlib_extractor.py`. The javac
  frontend (`JAVA_FRONTEND=javac`) is opt-in but passes `-proc:none`, so it
  must not run repository code either.
- The read-only guarantee for the MCP `run_cypher` tool:
  `codebase_rag/services/cypher_guard.py`, the `fetch_read_only` path in the
  graph service, and project scoping in `codebase_rag/tools/codebase_query.py`.
  A client's query must not write, delete or call a procedure off the
  allowlist, and must not return another project's rows.
- The embedded graph engine, `codebase_rag/embedded_graph/`, which compiles
  Cypher to SQLite SQL (literal quoting in `sql.py`, bound parameters, `=~`
  regex with a deadline, the query timeout and memory cap), and its Rust half,
  `rust/cgr_graph_rs/` (lexer, parser, ingest and decoding, built with PyO3).
  The same crate reads untrusted repositories: it walks them, parses their XML,
  TOML and JSON files, and indexes Go and, step by step, other languages
  (`src/engine`, `src/formats`, `src/grammars`).
- The MCP server, `codebase_rag/mcp/server.py`: the loopback default, the
  refusal to bind elsewhere without `MCP_HTTP_AUTH_TOKEN`, the bearer check, the
  `Host` and `Origin` check when there is no token, the refusal to serve a home
  directory or disk root by accident, and `--read-only`, which must neither list
  nor run a tool that writes.
- The release and CI supply chain in `.github/workflows/`, `Dockerfile`,
  `build_binary.py` and `scripts/release.sh`, which publish to PyPI and GHCR.

These matter less but are still in scope.

- The vector stores (`vector_store.py`, `sqlite_vectors.py`, `qdrant_points.py`)
  and the Memgraph, Neo4j and ArcadeDB adapters, including filters built from
  project names.
- `cgr daemon` and the Compose stack it renders (`codebase_rag/stack/`,
  `codebase_rag/docker-compose.yaml`), which must bind loopback by default.
- Watch mode, workspaces (`codebase_rag/workspaces/`), exports and the
  remaining CLI commands.

The least important are `docs/`, `benchmarks/`, `evals/`, `examples/`,
`scripts/` other than the release path, `fuzz/`, and `codebase_rag/tests/`.

## How to exercise it

The repository is at `/src` and installed in editable mode in `/src/.venv`,
which is on PATH, with every extra except `semantic` and `milvus` (so no torch
and no local embedding model) and the dev group. The Rust crate is built from
`rust/cgr_graph_rs`. Go, a JDK and ripgrep are installed, and the go/types
helper's modules are in the module cache. Nothing needs the network. Node and
Dart are not installed, so those frontends fall back to tree-sitter here.

- Index a hostile repository with
  `cd /tmp && cgr start --repo-path /tmp/target --update-graph`, which parses
  it, runs the default frontends (the Go helper included), syncs the embedded
  graph at `~/.cgr/graph.sqlite` and exits. It needs no database server. Run it
  with the working directory inside the repository as well, since that is how
  users run it. `cgr index --repo-path /tmp/target -o /tmp/out` writes the same
  index as protobuf files instead.
- The MCP tools: `cgr mcp-server` over stdio, with `TARGET_REPO_PATH` naming an
  indexed repository, or `MCPToolsRegistry` in `codebase_rag/mcp/tools.py`
  directly, as `test_mcp_input_bounds.py` and `test_mcp_tool_annotations.py` do.
- Path confinement: `test_secure_files.py`, `test_file_tool_containment.py`,
  `test_file_reader.py`, `test_file_writer.py`, `test_file_editor.py`,
  `test_directory_lister.py`, `test_symlink_policy.py`, `test_mcp_read_file.py`,
  `test_mcp_write_file.py`.
- Credential files, git directories, git's config and `.env`:
  `test_sensitive_reads.py`, `test_sensitive_writes.py`,
  `test_git_internal_writes.py`, `test_project_git.py`, `test_dotenv_servers.py`.
- Cypher: `test_cypher_guard.py`, `test_cypher_validation.py`,
  `test_mcp_project_scoping.py`, `test_embedded_graph_engine.py`,
  `test_embedded_graph_rust*.py`. The crate's own tests run with
  `cargo test --manifest-path rust/cgr_graph_rs/Cargo.toml`.
- MCP over HTTP: `cgr mcp-server --transport http` serves `/mcp` on
  `127.0.0.1:8080`; set `MCP_HTTP_AUTH_TOKEN` to require a bearer token. See
  `test_mcp_http_auth.py`, `test_mcp_http_defaults.py`,
  `test_mcp_input_bounds.py`.
- Frontends and indexing subprocesses: `test_go_frontend.py`,
  `test_java_frontend.py`, `test_delombok_overlay.py`,
  `test_stdlib_extractor.py`, `test_safe_xml.py`.
- The atheris harnesses in `fuzz/` cover parsing, dependency manifests, the
  Cypher guard and incremental updates, and the cargo-fuzz targets in
  `rust/cgr_graph_rs/fuzz/` cover the crate.
- Run the unit suite with `pytest -n 4 -m "not integration"`; it is large, so
  pass the files you need. Tests marked `integration` need Docker and cannot
  run here.

## How you rate severity

The worst case is an attacker who controls a repository's contents reaching the
developer's machine through `cgr`.

- **Critical:** code execution or a file write outside the project root
  triggered just by indexing an untrusted repository, or by opening it in the
  MCP server, with default settings. Also unauthenticated use of the MCP tools
  from another host or from a web page, and a change an outside contributor can
  make to what the release workflows publish.
- **High:** a file tool or MCP tool reading or writing outside the project root
  (traversal, symlinks, a race), writing into a git directory, or reading or
  changing a credential file without the exported setting; a `run_cypher` query
  that writes, deletes or calls a disallowed procedure; a `--read-only` server
  running a tool that writes; a repository's `.env` sending source or
  credentials to another machine; and secrets from the environment or
  configuration written to the graph, logs or exports.
- **Medium:** a scoped query returning another project's data; SQL injection in
  the embedded engine that stays read-only; and a crash, hang or unbounded
  memory or CPU use while indexing a crafted repository or running a crafted
  query (parser recursion, a regex or query timeout that does not hold, a Rust
  panic across the FFI boundary).
- **Low:** local information disclosure such as absolute paths, missing
  hardening, and defects that only a setting the operator must change on
  purpose can reach.

Every report should say which entry point it uses (CLI, MCP stdio, MCP HTTP,
indexing), which settings it needs, and what the user has to do.

## Reports and patches

Give the version from `pyproject.toml` and the commit, then a self-contained
reproducer: a script that builds the hostile repository or the exact tool
call, and what happens on the host. Patches should follow `CONTRIBUTING.md`:
no new string literals in code files (constants go in
`codebase_rag/constants/`, log text in `codebase_rag/logs.py`, tool error
text in `codebase_rag/tool_errors.py`), and a regression test under
`codebase_rag/tests/` that fails before the fix.

## Anything to leave alone

- Prompt injection that only changes what a client's model says or proposes, and
  changes inside the project root or to the graph by an MCP tool that is meant
  to make them. cgr asks for no approval itself: the client does, going by each
  tool's `readOnlyHint` and `destructiveHint`, or the operator starts the server
  with `--read-only`. A wrong hint is in scope.
- The C# Roslyn modes (`CSHARP_FRONTEND=auto|hybrid|roslyn`), which the
  operator has to select and which security.md documents as running
  `dotnet restore`, MSBuild and source generators with the user's privileges.
  The tree-sitter default is in scope.
- The Rust compiler modes (`RUST_FRONTEND=auto|scip`), likewise selected by the
  operator and documented as running Cargo build scripts and procedural macros.
- Network use that security.md documents: the embedding provider, `cgr trace
  pull` from a URL the operator gives, tiktoken's encoding download, and
  toolchains and frontends fetching dependencies.
- The bundled Memgraph and Qdrant containers being unauthenticated when bound
  to loopback, and stale compose files from before the loopback default.
  Local users and processes on the same host are not a boundary.
- The shared MCP bearer token giving every holder the same access; there is no
  per-user authorisation.
- Defects in dependencies (tree-sitter grammars, libclang, the MCP SDK,
  SQLite) that no code-graph-rag code path reaches.
- `docs/`, `benchmarks/`, `evals/`, `examples/` and `codebase_rag/tests/`.
