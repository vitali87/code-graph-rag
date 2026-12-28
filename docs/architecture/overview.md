---
description: "Architecture overview of Code-Graph-RAG's two-component system for codebase analysis."
---

# Architecture Overview

Code-Graph-RAG consists of two main components that work together to analyse and query codebases.

## Components

### 1. Multi-Language Parser

A Tree-sitter based parsing system that analyses codebases and ingests data into Memgraph.

- Uses Tree-sitter for robust, language-agnostic AST parsing
- Extracts functions, classes, methods, modules, and their relationships
- Supports 13 programming languages with a unified graph schema (plus Scala in development)
- Handles complex patterns like nested functions, class hierarchies, and cross-module calls

### 2. Query, Refactoring, and MCP Layer (`codebase_rag/`)

Deterministic graph queries, semantic search, and graph-verified code edits exposed over the CLI, Python SDK, and MCP.

- Runs deterministic graph queries (resolve, definition, callers, callees, implementors, overrides, importers, tests-reaching, shortest path, read-only Cypher)
- Retrieves source code snippets and token-budgeted context slices
- Supports graph-verified refactoring (rename, change-signature, move, extract, inline, symbol CRUD) and AST-based surgical editing
- Exposes all tools over an MCP server for Claude Code and other external AI assistants

## Data Flow

```
Source Code → Tree-sitter Parser → AST Analysis → Knowledge Graph
                                                         ↓
CLI / SDK / MCP Client → Graph & Refactoring Tools → Results / Safe Edits
```

![cgr start --update-graph running the parser passes over pallets/jinja into Memgraph, then cgr stats counting the stored nodes and relationships](../assets/demos/overview-data-flow.gif)

## Key Dependencies

| Dependency | Purpose |
|-----------|---------|
| `tree-sitter` | Language-agnostic AST parsing |
| `cgr-graph-rs` | Native acceleration and embedded SQLite graph engine |
| `pymgclient` | Optional Memgraph database adapter (`memgraph` extra) |
| `pydantic-settings` | Settings management |
| `mcp` | Model Context Protocol SDK |
| `typer` | CLI framework |
| `rich` | Terminal rendering |
| `diff-match-patch` | Code patching |
| `watchdog` | Filesystem events monitoring |
| `huggingface-hub` | UniXcoder model download (`semantic` extra) |
