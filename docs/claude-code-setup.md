# Claude Code Setup for Code-Graph-RAG MCP Server

Connect Code-Graph-RAG to Claude Code for powerful codebase analysis and editing.

## Quick Setup

Configure the MCP server from your project directory:

```bash
# Navigate to your project first
cd /path/to/your/project

# Add MCP server with project path
claude mcp add --transport stdio code-graph-rag \
  --env TARGET_REPO_PATH="$(pwd)" \
  -- uv run --directory /absolute/path/to/code-graph-rag code-graph-rag mcp-server
```

![claude mcp add run from the pallets/itsdangerous checkout with TARGET_REPO_PATH="$(pwd)", then claude mcp list reporting the server Connected](assets/demos/claude-code-setup.gif)

**Replace**:
- `/absolute/path/to/code-graph-rag` - Where you cloned this repo

The `"$(pwd)"` automatically uses your current directory as the target repository.

## Alternative: Explicit Path

Specify the repository path explicitly:

```bash
claude mcp add --transport stdio code-graph-rag \
  --env TARGET_REPO_PATH=/absolute/path/to/your/project \
  -- uv run --directory /absolute/path/to/code-graph-rag code-graph-rag mcp-server
```

**Replace**:
- `/absolute/path/to/your/project` - Your codebase to analyse
- `/absolute/path/to/code-graph-rag` - Where you cloned this repo

## Prerequisites

```bash
# 1. Install code-graph-rag
git clone https://github.com/vitali87/code-graph-rag.git
cd code-graph-rag
uv sync --extra treesitter-full

# 2. Optional: start Memgraph if using GRAPH_BACKEND=memgraph (embedded SQLite needs no server)
uv run cgr daemon up
```

## Usage

```
> Index this repository
> What functions call UserService.create_user?
> Show me how authentication works
> Update the login function to add rate limiting
```

The graph is shared: indexing this repository adds (or rebuilds) its own project and leaves any other indexed project alone, so you can register one server per repository against the same graph (see [Multi-Repository Setup](guide/mcp-server.md#multi-repository-setup)).

## Available Tools

- **index_repository** - Rebuild this repository's project in the graph from scratch
- **update_repository** - Incrementally refresh the graph for changed files
- **list_projects / delete_project / wipe_database** - Manage indexed projects
- **resolve / definition / callers / callees / implementors / overrides / importers / tests_reaching / find_path / run_cypher** - Deterministic graph queries (no LLM required)
- **get_code_snippet / get_function_source / context** - Retrieve code and token-budgeted context slices
- **surgical_replace_code / rename / change_signature / move / extract / inline / add_symbol / replace_symbol / delete_symbol** - Graph-verified refactoring and surgical edits
- **structural_search / structural_replace** - AST-pattern search and rewrite (registered when ast-grep support is available)
- **semantic_search** - Embedding-based search (registered when the `semantic` extra and a vector store are available)
- **read_file / write_file / delete_file / move_file / find_files / search_text** - File operations
- **list_directory** - Browse directories

## Multi-Repository Setup

Add separate named instances for different projects:

```bash
claude mcp add --transport stdio code-graph-rag-backend \
  --env TARGET_REPO_PATH=/path/to/backend \
  -- uv run --directory /path/to/code-graph-rag code-graph-rag mcp-server

claude mcp add --transport stdio code-graph-rag-frontend \
  --env TARGET_REPO_PATH=/path/to/frontend \
  -- uv run --directory /path/to/code-graph-rag code-graph-rag mcp-server
```

## Troubleshooting

**Can't find uv/code-graph-rag**: Use absolute paths from `which uv`

**Wrong repository analysed**:
- Without `TARGET_REPO_PATH`: MCP uses the directory where Claude Code is opened
- With `TARGET_REPO_PATH`: MCP always uses that specific path (must be absolute)

**Memgraph connection failed**: Ensure `docker ps` shows Memgraph running

**Tools not showing**: Run `claude mcp list` to verify installation

## Remove

```bash
claude mcp remove code-graph-rag
```

![claude mcp remove code-graph-rag, then claude mcp list showing no servers configured](assets/demos/claude-code-setup-remove.gif)
