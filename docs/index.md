---
description: "Code knowledge graph, deterministic queries, semantic search, and AST-safe refactoring over CLI, Python SDK, and MCP."
---

# Code-Graph-RAG

**The code knowledge graph for your monorepo.** Index, query, and safely refactor multi-language codebases over the CLI, Python SDK, and MCP.

<p align="center">
  <b>1. Index:</b> <code>cgr start --update-graph</code> parses a repository into a knowledge graph (sped up)
</p>
<p align="center">
  <img src="assets/demo-indexing.gif" alt="cgr parsing the code-graph-rag repository into a Memgraph knowledge graph, then printing node and relationship counts">
</p>

## What is Code-Graph-RAG?

Code-Graph-RAG analyses multi-language codebases using Tree-sitter, sharpened by compiler-grade frontends and runtime traces where available, builds a knowledge graph in an embedded SQLite file (or Memgraph/Neo4j), and exposes deterministic graph queries, semantic search, and graph-verified refactoring over the CLI, Python SDK, and MCP server.

## Key Features

- **Multi-Language Support** for Python, TypeScript, JavaScript, Rust, Java, C++, Go, Lua, and more
- **Tree-sitter Parsing** for robust, language-agnostic AST analysis, with optional compiler-grade frontends (libclang, `go/types`, Roslyn, `javac`, Jedi) and [dynamic tracing](guide/dynamic-tracing.md) layered on top
- **Embedded Knowledge Graph Storage** in a local SQLite file by default, with optional Memgraph and Neo4j backends
- **Deterministic Graph Queries** via `cgr graph`, `cgr context`, and MCP tools (`resolve`, `callers`, `callees`, `implementors`, `overrides`, `importers`, `tests_reaching`, `find_path`, read-only `run_cypher`)
- **Code Snippet Retrieval** with actual source code for found functions and methods
- **Graph-Verified Refactoring & Editing** (`rename`, `change_signature`, `move`, `extract`, `inline`, symbol CRUD, surgical patching, and ast-grep structural search/replace)
- **Dead Code & Duplicate Detection** to find functions unreachable from any entry point and structural code clones
- **Dependency Analysis** from `pyproject.toml`
- **Semantic Code Search** using UniXcoder embeddings to find functions by intent
- **MCP Server Integration** for seamless use with Claude Code and other MCP clients
- **Real-Time Graph Updates** via file watcher for active development

## Quick Start

```bash
pip install 'code-graph-rag[treesitter-full]'
cgr start --repo-path ./my-project --update-graph
cgr graph resolve main --repo-path ./my-project
cgr mcp-server
```

See the [Installation](getting-started/installation.md) guide for full setup instructions.

## Enterprise Services

Code-Graph-RAG is open source and free to use. For organisations that need more, we offer **fully managed cloud-hosted solutions** and **on-premise deployments**.

[View plans & pricing at code-graph-rag.com](https://code-graph-rag.com/enterprise){ .md-button }
