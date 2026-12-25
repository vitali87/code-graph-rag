---
description: "Python SDK overview for Code-Graph-RAG programmatic access."
---

# Python SDK Overview

The `cgr` package provides short imports for programmatic use of Code-Graph-RAG.

## Installation

```bash
pip install code-graph-rag
```

With semantic code search:

```bash
pip install 'code-graph-rag[semantic]'
```

## Quick Example

```python
from cgr import load_graph

graph = load_graph("graph.json")
print(graph.summary())

functions = graph.find_nodes_by_label("Function")
for fn in functions[:5]:
    rels = graph.get_relationships_for_node(fn.node_id)
    print(f"{fn.properties['name']}: {len(rels)} relationships")
```

![The Quick Example saved as quick_example.py and run against a graph.json exported with cgr export](../assets/demos/sdk-overview.gif)

## Available Modules

| Import | Purpose |
|--------|---------|
| `from cgr import load_graph` | Load and query exported graph data |
| `from cgr import MemgraphIngestor` | Query the graph backend with Cypher directly |
| `from cgr import embed_code` | Semantic code search with UniXcoder |
| `from cgr import settings` | Configure graph backends, embeddings, and limits programmatically |

See individual pages for detailed API usage:

- [Graph Loader](graph-loader.md)
- [Semantic Search](semantic-search.md)
