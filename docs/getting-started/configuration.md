---
description: "Configure Code-Graph-RAG with graph backend, embedding, frontend, and security settings."
---

# Configuration

Configuration is managed through environment variables or a `.env` file.

A value cgr cannot use (a port that is not a number, `MEMGRAPH_BATCH_SIZE=0`) stops every command before it runs, with one line per variable naming the value and whether it came from `./.env` or the environment, and exit status 2. `cgr --version`, `cgr --help` and `cgr help <command>` still work, so you can find the fix. A variable set to an empty value (`MEMGRAPH_HOST=`) counts as unset and takes its default. A `./.env` value the operating system will not hold in a variable (one with a NUL byte, or longer than the 32,767 characters Windows allows) is reported the same way, naming the variable but not the value, and the rest of the file still loads.

The `.env` file is the one in the directory cgr runs in, which is usually the analysed repository's own, so it can change cgr's settings but cannot choose programs for cgr to run or send your code to another machine. Export these instead: `CSHARP_FRONTEND`, `RUST_FRONTEND`, `LOMBOK_JAR`, `CGR_DIFF_COMMAND`, `CGR_ALLOW_SENSITIVE_READS` and `CGR_ALLOW_SENSITIVE_WRITES`. A command that finds one in `./.env` ignores it and says so. A server on another machine must be exported too: `MEMGRAPH_HOST`, `NEO4J_URI`, `ARCADEDB_URI`, `QDRANT_URL`, `MILVUS_URI` and `OPENAI_EMBEDDING_BASE_URL` in `./.env` may name this machine only (`localhost`, `127.0.0.1` or `[::1]`), and `CGR_EMBEDDING_PROVIDER=openai` there needs a local endpoint. If one names another machine while its backend or provider is in use, every command run in that directory stops, names the setting and exits with status 2. cgr takes only the variables it reads itself from the file: anything else in it, such as `HTTPS_PROXY`, `DOCKER_HOST` or `GOFLAGS`, does not reach cgr or the tools it starts. See [the `.env` file](../architecture/security.md#the-env-file).

## System Settings

| Variable | Default | Description |
|----------|---------|-------------|
| `GRAPH_BACKEND` | `sqlite` | Choose `sqlite` for a local file, `memgraph` for the bundled stack, or `neo4j` or `arcadedb` for a server you run. Install the `memgraph` extra for Memgraph and the `neo4j` extra for either Neo4j or ArcadeDB. See [Graph Backends](../architecture/embedded-graph.md). |
| `SQLITE_GRAPH_PATH` | `$CGR_HOME/graph.sqlite` | The embedded graph's file, shared by every indexed project as one Memgraph instance is |
| `CGR_VECTOR_STORE_BACKEND` | `sqlite` | Where semantic search keeps its vectors: `sqlite`, a file needing no server (sqlite-vec, in the `semantic` extra), `qdrant` or `milvus` (the `milvus` extra). See [Semantic Search](../sdk/semantic-search.md). |
| `SQLITE_VECTOR_PATH` | `$CGR_HOME/vectors.sqlite` | The `sqlite` vector store's file, beside the embedded graph's |
| `MEMGRAPH_HOST` | `localhost` | Memgraph hostname |
| `MEMGRAPH_PORT` | `7687` | Memgraph port |
| `MEMGRAPH_HTTP_PORT` | `7444` | Memgraph HTTP port |
| `LAB_PORT` | `3000` | Memgraph Lab port |
| `MEMGRAPH_BATCH_SIZE` | `1000` | Batch size for Memgraph operations; at least 1, as for `--batch-size` |
| `NEO4J_URI` | `bolt://localhost:7687` | Neo4j connection URI. The scheme selects routing (`neo4j://` for a cluster, `bolt://` for a single instance) and TLS (`+s`/`+ssc`). |
| `NEO4J_USERNAME` | _(unset)_ | Neo4j username; leave unset for an unauthenticated server |
| `NEO4J_PASSWORD` | _(unset)_ | Neo4j password |
| `NEO4J_DATABASE` | `neo4j` | Neo4j database name |
| `ARCADEDB_URI` | `bolt://localhost:7687` | [ArcadeDB Bolt endpoint](../architecture/embedded-graph.md#run-arcadedb-locally) without credentials. Use `bolt+s://` for TLS with a trusted certificate. |
| `ARCADEDB_USERNAME` | _(unset)_ | Database user required for ArcadeDB |
| `ARCADEDB_PASSWORD` | _(unset)_ | Password for the ArcadeDB user |
| `ARCADEDB_DATABASE` | `cgr` | Existing ArcadeDB database name |
| `TARGET_REPO_PATH` | `.` | Default repository path |
| `CGR_HOME` | `~/.cgr` | cgr's own directory: the bundled stack, workspaces, and each checkout's sync and edit state under `state/` (hash cache, exclusion stamp, parser fingerprint, edit history), which is kept out of the indexed repository. When `.env` sets it, the helper programs cgr builds and the bundled stack stay in `~/.cgr`; export it to move those as well. See [cgr's own state](../advanced/ignore-patterns.md#cgrs-own-state). |
| `CPP_FRONTEND` | `hybrid` | C/C++ frontend mode: `treesitter`, `libclang`, or `hybrid`. The libclang-backed modes require the [`cpp` extra and a compilation database](../guide/cpp-semantic-mode.md). |
| `CSHARP_FRONTEND` | `treesitter` | C# frontend mode: `treesitter`, `auto`, `hybrid`, or `roslyn`. With `dotnet` on `PATH`, `auto` resolves to `hybrid`, and `hybrid`/`roslyn` run the Roslyn path: `dotnet restore` evaluates the analysed repository's MSBuild files, and its source generators execute. Without `dotnet`, all three fall back to `treesitter` (`auto` logs an info message; an explicit `hybrid` or `roslyn` logs a warning). Select a Roslyn-backed mode only for repositories you trust. Read only from the environment cgr starts with, never from `.env`. See the [graph schema documentation](../architecture/graph-schema.md). |
| `GO_FRONTEND` | `auto` | Go frontend mode: `auto`, `treesitter`, or `gotypes`. With Go 1.27.2 or newer on `PATH`, `auto` and `gotypes` add `go/types` call and `IMPLEMENTS` facts on top of Tree-sitter. An older Go logs one warning naming the version it found and falls back to `treesitter`; a helper that failed to build is not rebuilt on every sync, only an hour later or as soon as Go, a `GO*` environment variable the build reads or the helper changes. The helper is built with `GOWORK=off` and no `GOFLAGS` flag but `-modcacherw`, set in the environment or by `go env -w`, since the others are meant for your module. |
| `TS_FRONTEND` | `auto` | [TypeScript and JavaScript checker](../architecture/language-frontends.md#typescript-and-javascript) using Node. Use `typescript` to include unconfigured JS or `treesitter` to disable npm setup and checking. |
| `DART_FRONTEND` | `auto` | Use the [Dart analyzer](../architecture/language-frontends.md#dart) with a pubspec and Dart SDK 3.11+. Choose `analyzer` for standalone files or `treesitter` to disable it. |
| `LUA_FRONTEND` | `heuristic` | Use `luals` for [annotated Lua calls](../architecture/language-frontends.md#lua) with `lua-language-server` on `PATH`. |
| `SCALA_SEMANTICDB_ROOT` | unset | Read [Scala SemanticDB](../architecture/language-frontends.md#scala) files from this directory. Relative paths start at the indexed repository. |
| `RUST_FRONTEND` | `treesitter` | [Rust compiler analysis](../architecture/language-frontends.md#rust) with `scip` or `auto`. Enable only for trusted Cargo projects. Read only from the environment cgr starts with, never from `.env`. |
| `PHP_FRONTEND` | `treesitter` | [PHP namespace lookup](../architecture/language-frontends.md#php) with optional `php-parser` or `phpstan` analysis |
| `CGR_CAPTURE` | _(unset)_ | What an index writes to the graph, as capture group tokens separated by commas, semicolons or spaces: a group or relationship type adds (`io`, `+HAS_PARAMETER`), `-NAME` drops (`-calls`), and `all` or `none` replaces the selection (`none,structure`). Unset, an index holds only the default groups. Read by every indexing run; `--capture` on `cgr start` and `cgr index` applies after it. The groups, their defaults and what each adds: [Capture Groups](../architecture/graph-schema.md#capture-groups). |
| `CGR_INDEX_ENGINE` | `auto` | Which engine indexes each language, as tokens separated by commas, semicolons or spaces: an engine on its own (`auto`, `python` or `rust`) sets every language, and `LANGUAGE=ENGINE` sets one (`python,java=rust`), the language being one of `python`, `javascript`, `typescript`, `tsx`, `rust`, `go`, `scala`, `java`, `c`, `cpp`, `php`, `lua`, `c_sharp`, `dart`, `sql`, `julia` or `lean`. `auto` is the engine this release runs each language on. `javascript`, `typescript` and `tsx` take one engine together, as do `c` and `cpp`. This release indexes Go, `javascript`, `typescript` and `tsx` on Rust and every other language on Python. It can index `python` on Rust too, where a value asks for it (`python=rust`, or `rust` alone). Go and the three others have no other engine: a value that asks for one of them on Python (`go=python`, or `python` alone) indexes it on Rust, with a warning when the value names it. A language asked for on Rust that this release cannot index there indexes on Python, again with a warning when the value names it. A change of engine for any language re-parses the repository once, on its next sync. An invalid value is refused at start-up, like any invalid setting. |
| `CGR_CAPTURE_LOCAL_DEFINITIONS` | `true` | Capture methods of classes defined inside function bodies (function-local definitions). On by default for exhaustive structure capture; set to `false` to keep the graph free of throwaway helpers and test mocks. |
| `CGR_SPONSOR_PLEDGE` | `true` | After a command finishes in a terminal, print one dimmed line on stderr pointing to the project's [GitHub Sponsors](https://github.com/sponsors/vitali87) page. It never appears when stderr is not a terminal, after `cgr help` or `cgr mcp-server`, or under `--quiet`; set to `false` to drop it while keeping the rest of the output. |
| `CGR_ALLOW_SENSITIVE_READS` | `false` | Let MCP `read_file` serve files that look like credentials (`.env`, private keys, `.git/config`, Terraform state). Read only from the environment cgr starts with, never from `.env`. See [Credential files](../architecture/security.md#credential-files). |
| `CGR_ALLOW_SENSITIVE_WRITES` | `false` | Let MCP `write_file` and `surgical_replace_code` change files that look like credentials (the same list `CGR_ALLOW_SENSITIVE_READS` uses). Files inside `.git` are never written, whatever this says. Read only from the environment cgr starts with, never from `.env`. See [Credential files](../architecture/security.md#credential-files). |
| `MCP_READ_ONLY` | `false` | Serve only the MCP tools that read, the same as `cgr mcp-server --read-only`. |

cgr looks for the compilers and language servers these settings use (`go`, `node`, `dotnet`, `java`, `php`, `dart` and others) only in the absolute folders of `PATH`. A relative entry such as `./tools/bin` is skipped, and so is the current directory, which Windows would search first. Write such an entry as an absolute path.
