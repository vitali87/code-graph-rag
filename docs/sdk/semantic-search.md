---
description: "Semantic code search with UniXcoder embeddings in Code-Graph-RAG."
---

# Semantic Search

Code-Graph-RAG supports intent-based code search using UniXcoder embeddings. Find functions by describing what they do rather than by exact names.

## Installation

Semantic search requires the `semantic` extra:

```bash
pip install 'code-graph-rag[semantic]'
```

The default vector store is a SQLite file, as the embedded graph keeps the
graph (`CGR_VECTOR_STORE_BACKEND=sqlite`, through sqlite-vec, which the
`semantic` extra installs). The vectors go to `$CGR_HOME/vectors.sqlite`
(default `~/.cgr/vectors.sqlite`, beside the graph's `graph.sqlite`); set
`SQLITE_VECTOR_PATH` to move the file. No server and no Docker are involved,
the embedding cache sits beside the file, and several cgr processes (an MCP
server and an indexing run, say) can share it. It needs a Python whose
`sqlite3` module can load extensions, which uv-managed Pythons can; on one that
cannot, semantic search is off and the log says why. A vector of all zeros has
no direction for cosine similarity, so this store keeps it but never returns it
from a search.

| Variable | Default | Purpose |
|----------|---------|---------|
| `SQLITE_VECTOR_PATH` | `$CGR_HOME/vectors.sqlite` | The vectors' file |
| `SQLITE_VECTOR_DIM` | `768` | Vector size, fixed when the file's table is made |
| `SQLITE_VECTOR_TOP_K` | `5` | Hits returned when a search names no count |

When the selected backend changes, each project's next sync embeds the
project again into the newly selected store, even with nothing in the checkout changed; the
vectors the other store holds are left where they are and no longer searched.
An install upgraded from when Qdrant was the default does this once, and one
that sets `QDRANT_URL` or `QDRANT_DB_PATH` without `CGR_VECTOR_STORE_BACKEND`
logs a notice saying so.

Qdrant was the default vector store before the SQLite file. To use it, set
`CGR_VECTOR_STORE_BACKEND=qdrant`. Where its vectors go is then decided in this
order:

1. `QDRANT_URL` set: that Qdrant server.
2. `QDRANT_DB_PATH` set: an embedded, file-based Qdrant in that folder. Set
   means named in the environment, `.env` or code, even with the default
   value `./.qdrant_code_embeddings`.
3. Neither set, and the stack `cgr daemon up` starts is running: its Qdrant,
   on the address and port `docker compose config` resolves for it (default
   `127.0.0.1:6333`; `CGR_STACK_BIND_HOST`, `QDRANT_HTTP_PORT`, the `.env`
   beside the compose file, `COMPOSE_ENV_FILES` and edits to the compose file
   all count). It is used only while `docker compose ps` reports the stack's
   own Qdrant container running and that address answers as Qdrant, so a
   stopped stack never hands the embeddings to another process on its port.
   It also holds the vectors of the stack's own Memgraph only, so it is used
   only with `GRAPH_BACKEND=memgraph` and `MEMGRAPH_HOST`/`MEMGRAPH_PORT`
   reaching the stack's Memgraph: the embedded graph, Neo4j or another
   Memgraph would mix their vectors into its collection, and their `--clean`
   would drop it. Set `QDRANT_URL` to share it on purpose.
   No API key is sent to it; a stack Qdrant that requires one is left alone
   with a warning.
4. Otherwise: an embedded Qdrant in `./.qdrant_code_embeddings`, relative to
   the directory cgr runs in. The log says why the stack's Qdrant was not
   used.

The embedding cache (`.embedding_cache.json`) sits in the embedded store's
folder, and moves to the stack's folder (`CGR_HOME`, default `~/.cgr`) along
with the vectors in case 3, so nothing is written into the indexed repository.
Its keys carry the embedding model, so one cache serves every project.

For a server that requires an API key
(Qdrant Cloud, or a self-hosted server started with `QDRANT__SERVICE__API_KEY`),
also set `QDRANT_API_KEY`, over an `https://` URL:

```bash
export QDRANT_URL="https://your-cluster.cloud.qdrant.io:6333"
export QDRANT_API_KEY="your-qdrant-api-key"
```

The key is refused over a plain `http://` URL, where it would travel
unencrypted. If that connection is protected another way, for example it never
leaves the machine, set `QDRANT_ALLOW_INSECURE_API_KEY=true`.

To use Milvus Lite for semantic vectors,
install the `milvus` extra and set:

```bash
pip install 'code-graph-rag[semantic,milvus]'
export CGR_VECTOR_STORE_BACKEND=milvus
export MILVUS_URI="./.milvus_code_embeddings.db"
```

You can also point `MILVUS_URI` at a self-hosted open-source Milvus endpoint,
such as `http://localhost:19530`.

## OpenAI-Compatible Embedding Providers

By default embeddings are computed locally with UniXcoder (requires the
`semantic` extra's torch/transformers). Alternatively, any OpenAI-compatible
embeddings endpoint (OpenAI, Ollama, vLLM, LM Studio, and others) can compute
them server-side, so torch and transformers are not needed locally; only the
vector store dependency (the `sqlite-vec` extra for the default store,
`qdrant-client` or the `milvus` extra) is required:

```bash
pip install 'code-graph-rag[sqlite-vec]'
export CGR_EMBEDDING_PROVIDER=openai
export OPENAI_EMBEDDING_BASE_URL="http://localhost:11434/v1"  # default: https://api.openai.com/v1
export OPENAI_EMBEDDING_MODEL="nomic-embed-text"              # default: text-embedding-3-small
export OPENAI_EMBEDDING_API_KEY="sk-..."                      # optional; falls back to OPENAI_API_KEY
```

Additional settings:

| Variable | Default | Purpose |
|----------|---------|---------|
| `OPENAI_EMBEDDING_DIMENSIONS` | unset | Forwarded as the `dimensions` request parameter for models that support truncated output |
| `OPENAI_EMBEDDING_BATCH_SIZE` | `128` | Snippets per HTTP request |
| `OPENAI_EMBEDDING_TIMEOUT` | `60` | Request timeout in seconds |

The vector store dimension must match the embedding model's output. UniXcoder
produces 768-dimensional vectors (the default), while `text-embedding-3-small`
produces 1536; set `QDRANT_VECTOR_DIM` (or `MILVUS_VECTOR_DIM`,
`SQLITE_VECTOR_DIM`) accordingly, or
use `OPENAI_EMBEDDING_DIMENSIONS` to request 768-dimensional output. Cached
embeddings are keyed per provider and model, so switching models never replays
vectors from another embedding space.

## Usage

### Generate Code Embeddings

```python
from cgr import embed_code

embedding = embed_code("def authenticate(user, password): ...")
print(f"Embedding dimension: {len(embedding)}")
```

![The embed_code snippet run on CPU, loading UniXcoder and printing a 768-dimensional embedding](../assets/demos/semantic-search-embed.gif)

### Search by Description

Through the MCP `semantic_search` tool (or `cgr context` with a free-text query), you can search semantically:

- "error handling functions"
- "authentication code"
- "database connection setup"

The system returns potential matches with similarity scores.

![The three queries above sent to the MCP semantic_search tool for pallets/itsdangerous, each returning three matches with similarity scores](../assets/demos/semantic-search-query.gif)

*Recorded through the MCP `semantic_search` tool (UniXcoder and Qdrant, no LLM) after indexing pallets/itsdangerous with embeddings.*

## How It Works

UniXcoder is a unified cross-modal pre-trained model that supports both code understanding and generation. Code-Graph-RAG uses it to create embeddings that capture the semantic meaning of code, enabling searches based on what code does rather than what it's named.
