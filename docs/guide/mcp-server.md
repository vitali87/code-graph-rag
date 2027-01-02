---
description: "Integrate Code-Graph-RAG with Claude Code as an MCP server for natural language codebase analysis."
---

# MCP Server (Claude Code Integration)

Code-Graph-RAG can run as an MCP (Model Context Protocol) server, enabling seamless integration with Claude Code and other MCP clients.

## Quick Setup

**If installed via pip** (and `code-graph-rag` is on your PATH):

```bash
claude mcp add --transport stdio code-graph-rag \
  --env TARGET_REPO_PATH=/absolute/path/to/your/project \
  --env CGR_CAPTURE=io \
  -- code-graph-rag mcp-server
```

![claude mcp add registering code-graph-rag for pallets/itsdangerous, then claude mcp list reporting it Connected](../assets/demos/mcp-server-setup.gif)

**If installed from source:**

```bash
claude mcp add --transport stdio code-graph-rag \
  --env TARGET_REPO_PATH=/absolute/path/to/your/project \
  --env CGR_CAPTURE=io \
  -- uv run --directory /path/to/code-graph-rag code-graph-rag mcp-server
```

### Using Current Directory

```bash
cd /path/to/your/project

claude mcp add --transport stdio code-graph-rag \
  --env TARGET_REPO_PATH="$(pwd)" \
  --env CGR_CAPTURE=io \
  -- uv run --directory /absolute/path/to/code-graph-rag code-graph-rag mcp-server
```

### Data-flow capture

`CGR_CAPTURE=io` enables the `FLOWS_TO` coverage used by `flow_verdict`,
`explain_traceback`, and `rank_root_causes`. Without it, `flow_verdict` can
return `UNKNOWN` with uncovered files, `explain_traceback` has no `FLOWS_TO`
sources, and `rank_root_causes` falls back to call-graph ranking with
`flow_used: false`.

The capture group is selected by the MCP server environment;
`index_repository` and `update_repository` do not accept a capture argument.
After adding or changing `CGR_CAPTURE`, restart the server and run
`index_repository` again to rebuild the project with I/O flow coverage.

## Prerequisites

```bash
git clone https://github.com/vitali87/code-graph-rag.git
cd code-graph-rag
uv sync --extra treesitter-full

cgr daemon up
```

## Available Tools

<!-- SECTION:mcp_tools -->
| Tool | Description |
|----|-----------|
| `list_projects` | List all indexed projects in the knowledge graph database. Returns a list of project names that have been indexed. A server scoped to a workspace lists the workspace's indexed projects, and names the ones the graph does not hold in `not_indexed`, with a `hint` saying how to index them. |
| `delete_project` | Delete a specific project from the knowledge graph database. This removes all nodes associated with the project while preserving other projects. Use list_projects first to see available projects. |
| `wipe_database` | WARNING: Completely wipe the entire database, removing ALL indexed projects. This cannot be undone. Use delete_project for removing individual projects. |
| `index_repository` | WARNING: Clears all data for the current project including its embeddings. Parse and ingest the repository into the knowledge graph. Use update_repository for incremental updates. Only use when explicitly requested. |
| `update_repository` | Update the repository in the knowledge graph without clearing existing data. Use this for incremental updates. |
| `indexing_status` | Return the current or most recent repository indexing/update status (state, operation, project, phase, elapsed seconds, files processed and total where known, and cumulative nodes and relationships created). Non-blocking: can be called while index_repository or update_repository is still running in the background or when the client does not display MCP progress notifications. Unknown totals are reported explicitly as null with `files_total_known: false` and `overall_progress_known: false`. |
| `reingest` | Re-ingest specific files into the knowledge graph after editing them. Re-parses only the given files and the files that depend on them, and re-resolves calls in that set only; an edit that leaves a file's interface unchanged (a comment, or a function body no other file's resolution reads) re-parses no dependents at all. An edit lands in the graph in the time it takes to parse the affected dependents (hundreds of milliseconds for a typical file, seconds for a hub imported by dozens) instead of a full update_repository pass. Paths are relative to the project root; files that no longer exist are removed from the graph; paths the project's ignore rules exclude are skipped and reported rather than indexed. Repository-wide passes are not re-run: code-quality findings (smells, vulnerabilities, patterns) and URL-to-endpoint links are rebuilt only by update_repository. Returns the files re-parsed, the dependents re-parsed with them, the files removed, the paths skipped, and the elapsed milliseconds. |
| `resolve` | Resolve a name or a location to qualified names in the graph. `target` is a qualified name, a bare name like `helper` or `Store.get`, or `path:line` (the file's path relative to the repository root or absolute inside it, a 1-based line, optionally `:col`) for the definitions spanning that line, innermost first; a file the project does not hold is refused with an error. Exact matches come first, then dotted-suffix matches, then same-name matches. Deterministic: fixed graph queries, no LLM, same graph gives the same JSON.  |
| `definition` | File, line span, decorators, docstring and source of one definition by qualified name or unique source name (bare or dotted suffix; ambiguous names are refused). `found` is false when the graph has no such node. `start_line` and `source` open at the first decorator; `name_line` is the line of its name (the `def`/`class` line). Deterministic: fixed graph queries, no LLM, same graph gives the same JSON.  |
| `callers` | Call sites that invoke a qualified name or unique source name (bare or dotted suffix; ambiguous names are refused), one row per site with the caller, file, line, column, argument count and keyword names taken from the CALLS edges; `depth` > 1 follows the callers' callers (`through` names the callee each site invokes, `callee_path` its file). Name-based heuristic sites include `candidates` and `heuristic_kind` (`unique_name` or `ranked`). Other guesses have no count. `col` and `end_col` are 0-based UTF-8 byte offsets into the line; `col_char` and `end_col_char` are the same positions in characters (Unicode code points, what string indexing counts), absent when the file cannot be read from this server's checkout of the project or is a Java source of a Lombok build, which may have been parsed from its delombok expansion. Deterministic: fixed graph queries, no LLM, same graph gives the same JSON.  |
| `callees` | Call sites inside a qualified name, one row per site with the callee and the location of the call: `path` is the file holding the site's `line` and `col` (the caller's, named by `through`) and `callee_path` the file defining the callee; `depth` > 1 follows the callees' callees. Name-based heuristic sites include `candidates` and `heuristic_kind` (`unique_name` or `ranked`). Other guesses have no count. `col` and `end_col` are 0-based UTF-8 byte offsets into the line; `col_char` and `end_col_char` are the same positions in characters (Unicode code points, what string indexing counts), absent when the file cannot be read from this server's checkout of the project or is a Java source of a Lombok build, which may have been parsed from its delombok expansion. Deterministic: fixed graph queries, no LLM, same graph gives the same JSON.  |
| `implementors` | Types that inherit from or implement a class, interface or trait (INHERITS / IMPLEMENTS edges). Direct subtypes only by default; `depth` > 1 also follows their own subtypes (every class implementing an interface through an abstract base), each row then carrying its `depth` and the type it was reached `through`. Deterministic: fixed graph queries, no LLM, same graph gives the same JSON.  |
| `overrides` | Methods overriding a method, and the method it overrides (OVERRIDES edges in both directions). Direct only by default; `depth` > 1 follows each direction on its own (the overriders' overriders, and what the overridden method overrides in turn), each row then carrying its `depth` and the method it was reached `through`. Deterministic: fixed graph queries, no LLM, same graph gives the same JSON.  |
| `importers` | Modules that import a module, with each import statement's line, column, bound alias and imported symbol. Direct importers only, unless `through_reexports` is true: then also the modules that reach it through a re-export (a package `__init__.py`, a Rust `pub use`, an `index.ts` barrel), each row with `via`, the import statements it came through, consumer side first (empty for a direct importer). `col` and `end_col` are 0-based UTF-8 byte offsets into the line; `col_char` and `end_col_char` are the same positions in characters (Unicode code points, what string indexing counts), absent when the file cannot be read from this server's checkout of the project or is a Java source of a Lombok build, which may have been parsed from its delombok expansion. Deterministic: fixed graph queries, no LLM, same graph gives the same JSON.  |
| `tests_reaching` | Test functions and methods from which a qualified name is reachable through CALLS / REFERENCES / INSTANTIATES, with the distance and the symbol each test reaches it through: what to run after editing it. Deterministic: fixed graph queries, no LLM, same graph gives the same JSON.  |
| `services` | List deployment services, their hosts, ports and indexed projects. |
| `config_readers` | List callers that read this key, including aliases and exposed HTTP handlers. |
| `config_definitions` | Find definitions and service injections of a key without returning values. |
| `unresolved_config` | Find environment reads without a definition in the selected deployment. |
| `topics` | List the project's message destinations, counts of publish and consume sites by project and unmatched sides. Requires +io. |
| `topic_consumers` | List handlers and registration sites consuming a topic, including bound queues in other indexed projects. Requires +io. |
| `topic_publishers` | List publish sites for a topic or bound subscription in the project's messaging graph. Requires +io. |
| `topology` | Compare deployed network paths with resolved requests for this project or service. |
| `tables` | List current database tables with source files and origins. Uses the selected project's schema capture only. Index with --capture +schema. |
| `columns` | List a table's current columns with types, nullability, keys and read/write counts. A qualified name can be a flow_verdict sink. With io and schema enabled a matched SQL bind can carry a resource value to a terminating_column. Uses the selected project's schema capture only. Index with --capture +schema. |
| `column_readers` | Find SQL and ORM readers of a column, including known upstream HTTP handlers. Uses the selected project's schema capture only. Index with --capture +schema. |
| `column_writers` | Find SQL and ORM writers of a column, including known upstream HTTP handlers. Uses the selected project's schema capture only. Index with --capture +schema. |
| `table_for_model` | Find tables mapped by the given ORM class and its declared field names and types. Uses the selected project's schema capture only. Index with --capture +schema. |
| `migration_impact` | Find code affected by dropped, renamed or retyped columns in a migration or range. Uses the selected project's schema capture only. Index with --capture +schema. |
| `endpoints` | The endpoints a project exposes (routes, RPC methods, dispatch keys), one row per endpoint with its identity (`GET /users/{id}`), kind, handler, file and how many call sites in the whole graph reach it through RESOLVES_TO or a direct access. Zero callers on a graph holding only this project means none are indexed, not that the endpoint is dead; index the calling services with `--capture io` first. Deterministic: fixed graph queries, no LLM, same graph gives the same JSON.  |
| `endpoint_callers` | Call sites, in any indexed project, that reach one endpoint: `target` is the handler's qualified name or the endpoint identity (`GET /users/{id}`), whichever parameter syntax the route declares (`:id`, `<id>`); a concrete request (`GET /users/42`) matches the routes it is served by. A target that names no endpoint the project exposes is refused with the close identities and handlers, so an empty list means nothing reaches it. Each row names the caller, its file, the URL it accesses and the direction (READS_FROM or WRITES_TO); an RPC or dispatch caller reaches the endpoint directly, so its `url` is the endpoint identity. Literal URLs resolve; dynamic ones do not and are absent here. Deterministic: fixed graph queries, no LLM, same graph gives the same JSON.  |
| `remote_dependencies` | Network requests and topic publishes (via async), one row per site and destination (a publish: one per function that takes its message), with the endpoint, handler and project it resolves to when one is indexed; a row with no endpoint is a dependency the graph cannot place (a dynamic URL, or a service not indexed). Deterministic: fixed graph queries, no LLM, same graph gives the same JSON.  |
| `annotate` | Attach a durable note (a Gloss) to one definition in the graph, never to the source file. `target` names the definition the way `resolve` does, optionally with `#getter`, `#setter` or `#deleter` after it to name one member of a property (a `#` opening a name, as in a JS private member, is part of the name); a name matching several definitions is refused with the candidates, so pass a qualified name to disambiguate. `kind` types the claim (invariant, mirrors, platform-conditional, safety-precondition); `mentions` lists other definitions the note refers to, each becoming a MENTIONS edge. Write the WHY that is not in the code ("safe because validate() runs first"), not a restatement of what the code does. Returns the stored gloss, or an error and nothing written. |
| `glosses` | Notes (Glosses) about one definition: `annotating` are filed on it, `mentioning` are filed on other definitions and refer to it. `target` is resolved as `annotate` resolves it. Each note's `anchor_state` is graded after each sync of its project: EXACT when its definition's content hash still equals the one recorded at writing, STALE when it differs (EXACT again on revert), MOVED when the name is gone and exactly one definition in the project carries the recorded hash (the note follows it; `moved_from` keeps the old name), AMBIGUOUS when several do (`candidate_qns` lists them). When no definition carries the hash (a rename changes it), the note's text-quote anchor is tried: a digest of the definition's own text with its name masked, so exactly one definition in the project whose body still matches is followed as MOVED (then graded STALE, since the signature changed), several with the same body are told apart by the lines around them or listed as AMBIGUOUS, and none is LOST. The quote is recorded only when the note was written against this server's own checkout. A note on a module, or one written before hashes were recorded, is not graded while attached (there is no hash to compare) and is LOST if its name disappears (a module has no span to quote); a class, interface, enum, type or union carries a hash like a function and is graded and repaired the same way. A note's `mentions` are anchored the same way: a mentioned definition that is renamed or moved is followed by its hash or quote, one that cannot be placed is listed in `mentions_lost` with no edge (still, once another mention has taken its name), and a new definition that reuses its name does not inherit it. A target that no longer resolves returns the error plus `orphaned`: the unattached notes written against that name. Deterministic: fixed graph queries, no LLM, same graph gives the same JSON.  |
| `delete_gloss` | Delete one agent-authored Gloss note from the graph by its `qualified_name` (as returned by `annotate` or `glosses`), scoped to the selected project. Never modifies source files. |
| `dead_code` | Report functions, methods, and optionally classes that appear unreachable from entry points, tests, decorated handlers, runtime hooks, and (when `public_roots` is true) public/exported symbols. Set `public_roots` to false in an application or service to surface unused public code. Deterministic: fixed graph queries, no LLM, same graph gives the same JSON.  |
| `check` | Compare the working tree with a git ref (`base`, default `HEAD`). Report added, removed and renamed symbols, dangling callers and importers, HTTP endpoint changes and affected remote callers, call-site arity findings, new duplicates, new import cycles and tests that reach edited symbols. This tool writes to the shared store to re-index changed files. With `isolated=true` (the default), it restores the graph and hash cache afterward so repeated checks use the same baseline. |
| `graph_stats` | Return node label counts, relationship type counts, and (when unscoped across multiple projects) per-project totals for the indexed graph. Deterministic: fixed graph queries, no LLM, same graph gives the same JSON.  |
| `find_path` | Find the shortest deterministic directed path between two symbols in the graph across CALLS, REFERENCES, INSTANTIATES, IMPORTS, INHERITS, IMPLEMENTS, and FLOWS_TO edges (or a caller-selected subset via `rel_types`), up to `max_depth` hops (1 to 10; default 6). Each endpoint accepts a qualified name, bare name, dotted suffix, or `path:line`. Deterministic: fixed graph queries, no LLM, same graph gives the same JSON.  |
| `run_cypher` | Execute a read-only, project-scoped Cypher query directly against the graph with no LLM required. Enforces read-only keyword/procedure validation, rejects unbounded variable-length paths (`[*]`), checks the engine EXPLAIN plan before executing, requires project-attributable projections (or project-restricted aggregates) and filters returned rows to the active `project`, runs read-only on SQLite, and caps returned rows at `limit` (1 to 1000; default 200). Disabled under `--workspace`. |
| `find_files` | Recursively find files matching a glob pattern inside the repository, sorted deterministically. Respects `.gitignore` and `.cgrignore` unless `include_ignored` is true, always skips `.git`, never follows symlinks, and hides sensitive paths unless `ALLOW_SENSITIVE_READS` is enabled. |
| `search_text` | Search repository text files deterministically for a literal substring or regular expression (`regex=true`). Respects `.gitignore` and `.cgrignore`, skips `.git`, symlinks, binary files, huge files, and sensitive paths, and returns sorted `{path, line, col, text}` matches. |
| `rename` | Rename a function, method, class or other definition everywhere the graph knows it is referenced: the definition, every call, reference and instantiation site, import statements (aliases kept), overrides in both directions, and Python `__all__` entries. Refuses when any site was resolved heuristically, by overload fan-out, or only by a trace, unless `allow_heuristic` is true. It also refuses when the source names the symbol where the graph has no site (a call the index missed), listing those occurrences as `unplanned`; `allow_heuristic` rewrites them as guessed sites. A class referenced by an inheritance or type annotation edge that carries no rewrite location refuses regardless of `allow_heuristic`. A method that overrides or implements something outside the project (a library base, an `@Override`/`override` no project base alone accounts for, a Python `__dunder__` method) refuses unless `allow_external_override` is true. Every rewritten file must still parse; otherwise nothing is written. Set `dry_run` to see the plan and diff without touching the tree. Applied edits are recorded for `cgr edits undo`, and Markdown mentions of the old name are listed for a human to review. Large apply replies return counts, a verification verdict, and short samples instead of the diff and graph delta. See `edits_show` with `include_diff=true` for a recorded edit's diff. |
| `change_signature` | Change a function's or method's parameter list and rewrite every call site the graph knows, on the definition and on every override in both directions. Supports Python, JavaScript, TypeScript/TSX, Go, Rust, Java, C#, C, and C++. `new_params` lists the new parameters in order using the language's parameter syntax (`n: int`, `limit: int = 10` in Python/TS; `n`, `limit = 10` in JavaScript, which takes no type annotations; `n int` in Go; `n: i32` in Rust; `int n` in Java/C/C#/C++, with `= default` in C#/C++; or a bare old name to carry it over unchanged). Parameter renaming is currently supported for Python only (other languages refuse renames), and constructors, getters, setters, destructors and operator overloads are refused. `mapping` says where each new parameter's value comes from at a call site: an old parameter's name, its 0-based index, or `=literal` to insert that text at every site; a new parameter absent from the mapping takes the old parameter of the same name. For Python, put a bare `*` in new_params before keyword-only parameters. For a body change as part of the same transaction, pass body_replacements: an object mapping a unique exact snippet in the definition's body to its replacement. Use one apply call with include_details=false for a short receipt, or dry_run=true for a preview. A site the mapping cannot complete (a missing required value, a splat, a surplus argument, an undeclared keyword) or that the graph resolved heuristically is left as written and listed as `unmapped`; keyword-only or body edits with unmapped sites refuse to apply. Do not opt in to heuristic edits unless the intended bindings were verified. Every rewritten file must still parse, and with an indexed project the change is undone when its postcondition fails. Set `dry_run` to see the plan and diff without touching the tree. Applied edits are recorded for `cgr edits undo`. |
| `move` | Move a module-level function or class to another module. The definition (decorators, docstring, adjacent comments) is cut and pasted into `target_module` (a dotted module name or a repo-relative path; created when missing) with the imports it needs, every importer is rewritten, uses through a module import (`pkg.util.helper`) follow, and the old module keeps an import of the name when it still uses it. `keep_alias` leaves a re-export at the old location so the old import path keeps working. Refused before any file is touched when the move would create an import cycle, naming the cycle. One transaction, held to the postcondition contract; set `dry_run` to see the plan. |
| `extract` | Extract a run of whole statements (lines `start_line` to `end_line`, inclusive) inside a function or method into a new function named `new_name`, placed right after it. Names the span reads from the enclosing scope become parameters; names it binds that the rest of the function still reads are returned; the span becomes a call. A span that leaves the function early (return, break, continue, yield), cuts through a statement, awaits, or (in JS/TS) uses `arguments` or a `this` a standalone helper would lose is refused. One transaction, held to the postcondition contract; set `dry_run` to see the plan. |
| `inline` | Inline a single-return function or method at the call sites the graph knows, binding arguments to parameters. A site whose rewrite would change evaluation (an argument evaluated other than once or out of order, a non-literal default, a splat, a free name the caller could shadow) keeps its call. The definition and the imports that bound its name are deleted only when every site was rewritten and no value reference or live import remains. Refused for async functions, generators, and when any caller was resolved by guesswork or only by a trace. One transaction, held to the postcondition contract; set `dry_run` to see the plan. |
| `add_symbol` | Create a new function, method, or class inside an existing class, interface, enum, module, or file (creating the file when absent). `target` is a module or class qualified name (or unique short name) or a repo-relative source file path. Checks for name collisions in the target scope, matches container indentation automatically, inserts any missing `imports` at the top of the file, validates that the result parses, commits in one undoable transaction, and verifies the postcondition contract (no unexpected renames, dangling callers, new import cycles, or new duplicates unless `allow_duplicates` is true). Set `dry_run` to preview the diff without writing. |
| `replace_symbol` | Replace an existing function, method, class, interface, enum, type, or union definition by `qualified_name` in one undoable transaction. Automatically preserves surrounding indentation, inserts any missing `imports`, enforces the parse gate before writing, and re-ingests to attach the structural delta and verdict. By default the verdict is advisory; set `strict` to true to roll back automatically if the replacement breaks callers or introduces import cycles or duplicates. Set `dry_run` to preview the diff without writing. |
| `delete_symbol` | Safely delete a function, method, class, interface, enum, type, or union definition by `qualified_name` in one undoable transaction. Inspects live CALLS, REFERENCES, INSTANTIATES, INHERITS, IMPLEMENTS, ACCEPTS, RETURNS, and OVERRIDES usages across the symbol and its descendants and refuses with the full usage list unless `force` is true. Cleans unused imports across importers, updates Python `__all__`, leaves `pass` when removing the sole member of a Python class, enforces the parse gate, and verifies the postcondition contract. Set `dry_run` to preview. |
| `context` | A graph-ranked minimal context slice for a task, within a token budget. `target` is a qualified name, a bare name, `path:line`, or free text (matched by embedding similarity when the semantic extra is installed). Returns the target's source, its direct callers' call lines, its direct callees' signatures, the types it accepts and returns, the tests that reach it, and the documentation sections whose file links to it, ranked by graph distance (trace hotness and similarity break ties) and trimmed to `budget_tokens`. Every piece says why it is included. Use this before reading whole files. |
| `get_code_snippet` | Retrieve source code for a function, class, or method by its qualified name. Returns the source code, file path, line numbers, and docstring. |
| `surgical_replace_code` | Surgically replace an exact code block in a file using diff-match-patch. Only modifies the exact target block, leaving the rest unchanged. After a successful write on an indexed project, the touched files are re-ingested and a structural delta is appended to the result as JSON: symbols added, removed and renamed, callers left dangling, call sites passing too many arguments, signature changes with a verdict per call site, new duplicates of existing functions, new import cycles, and the tests reaching the edited symbols. A project that is not indexed appends nothing, and a failed analysis appends an error note instead of a delta. Read it before the next edit. A write that leaves the file unparsable leads its result with the parse error, and the delta lists it in parse_errors. |
| `read_file` | Read the contents of a file from the project. Supports pagination for large files. |
| `author_markdown` | Review live Markdown in the server root, select an existing document, and find repeated goals across files. Requires treesitter-full. Preview an append, sync or consolidation. Show the diff and get explicit approval before repeating the same call with apply_preview set to its preview_id. One transaction covers all affected files. |
| `write_file` | Write content to a file, creating it if it doesn't exist. Recorded in edit history so it can be reversed with `edits_undo`. After a successful write on an indexed project, the touched files are re-ingested and a structural delta is appended to the result as JSON: symbols added, removed and renamed, callers left dangling, call sites passing too many arguments, signature changes with a verdict per call site, new duplicates of existing functions, new import cycles, and the tests reaching the edited symbols. A project that is not indexed appends nothing, and a failed analysis appends an error note instead of a delta. Read it before the next edit. A write that leaves the file unparsable leads its result with the parse error, and the delta lists it in parse_errors. |
| `delete_file` | Safely delete a file in the repository inside one undoable transaction. When the project is indexed, inspects live IMPORTS and CALLS edges into the file and refuses with the structured `usages` list unless `force` is true. Refuses paths outside the repository root, under `.git`, or matching sensitive-path rules. Re-ingests the deletion into the graph and returns the structural delta alongside `transaction_id`. Set `dry_run` to preview without deleting. |
| `move_file` | Atomically move or rename a file inside the repository in one undoable transaction. Creates destination parent directories as needed, refuses to overwrite an existing destination unless `overwrite` is true, optionally retargets Python and JS/TS imports referencing the moved module (default `rewrite_imports=true`) behind a parse gate, re-ingests the moved and rewritten files into the graph, and returns the structural delta alongside `transaction_id`. Set `dry_run` to preview. |
| `edits_show` | List the most recent recorded edit transactions for this repository, newest first, with transaction IDs, timestamps, touched files, and verification status. Set `include_diff` to true to include each transaction's unified diff. |
| `edits_undo` | Reverse the last `count` recorded edit transactions for this repository, newest first, stopping at the first file that changed on disk since it was edited. Re-ingests every restored or removed file into the graph so subsequent graph queries immediately see the reverted state. |
| `list_directory` | List contents of a directory in the project. |
| `intelligent_code_search` | Follow an ordered graph and semantic retrieval plan in one project. Returns per-hop results, merged provenance, final hits and any partial failure. Without a plan, try exact symbol lookup then semantic search. |
| `semantic_search` | Performs a semantic search for functions based on a natural language query describing their purpose, returning a list of potential matches with similarity scores. Requires the 'semantic' extra to be installed. Pass `project` to restrict results to one indexed project; use list_projects for the available names. Omit it to search them all. |
| `structural_search` | Search code structurally by AST pattern using ast-grep syntax (not text/regex). Returns file paths, line and column numbers, and the matched code. Requires the 'ast-grep' extra to be installed. |
| `structural_replace` | Rewrite code structurally by AST pattern using ast-grep syntax. Metavariables captured by the pattern are substituted into the rewrite. Defaults to dry_run (returns a diff); set dry_run=false to write changes. Requires the 'ast-grep' extra to be installed. After a successful write on an indexed project, the touched files are re-ingested and a structural delta is appended to the result as JSON: symbols added, removed and renamed, callers left dangling, call sites passing too many arguments, signature changes with a verdict per call site, new duplicates of existing functions, new import cycles, and the tests reaching the edited symbols. A project that is not indexed appends nothing, and a failed analysis appends an error note instead of a delta. Read it before the next edit. |
| `find_duplicate_code` | Finds structurally duplicated functions and methods (copy-pastes, including renamed and lightly edited copies) by comparing AST fingerprints stored in the graph. Returns clone groups with file:line locations, largest first: 'exact' groups are certain copies, 'similar' pairs carry a branch-overlap score. Use it to answer DRY questions ('where is this logic repeated?') and before writing a new helper to check whether an implementation already exists. Tune with 'threshold' (0-1 similarity, default 0.8) and 'min_size' (skeleton nodes, filters trivial getters). |
| `get_function_source` | Retrieves the source code for a specific function, method, or class using either its qualified_name (returned by resolve, definition, callers, find_duplicate_code, or semantic_search) or its internal graph node_id (returned by run_cypher or semantic_search). |
| `flow_verdict` | Answer a source-to-sink data-flow reachability question with one of three verdicts: FOUND (a FLOWS_TO path exists, returned as qualified names), NO_FLOW (no path and no gaps: every module of the project was inside flow-analysis coverage, and the walk followed the value throughout), or UNKNOWN (no path found, but one cannot be ruled out; `gaps` names the files outside coverage and the functions past which the walk cannot follow the value). An absent path must never be read as a verified absence when gaps exist. Either end may be a resource (`resource::ENV::K`, `resource::STDOUT::<dynamic>`). A resource reaches the resources its value was written to and the handler of an endpoint it was sent to, and stops there: a resource source is answered for resource sinks and those handlers only, and any other function sink is UNKNOWN. A function reaches the resources its own body wrote. No edge records which value a write carries, so a walk to a resource sink takes no other function's writes: a handler it entered, or a function it reached whose writes can go on to the sink, is named in `gaps`. A walk between two functions does go on through what every function it reaches writes. The path may cross a service boundary: a NETWORK resource that resolves to another project's endpoint continues into that handler, `remote_hops` lists the (from, to) pairs where it does, and the coverage of every project entered counts towards the verdict. A source or sink that is not in the graph, or a source of another project, is refused with an error rather than answered. FLOWS_TO coverage requires indexing with the `io` capture group. For an MCP server, set `CGR_CAPTURE=io` in the server environment before running index_repository or update_repository, then reindex after changing it. |
| `explain_traceback` | Correlate a Python traceback with the code graph: each frame is resolved to its Function/Method/Module node and returned with its graph neighbourhood (callers, callees, and FLOWS_TO sources feeding it). FLOWS_TO sources require indexing with the `io` capture group. For an MCP server, set `CGR_CAPTURE=io` in the server environment before running index_repository or update_repository, then reindex after changing it. Frames outside the repository or unknown to the graph carry an unresolved reason instead. A traceback from another checkout (a CI runner, a container, a teammate's machine, Windows) is matched by the checkout root its frames share, reported as inferred_checkout_root; pass path_prefix_map when that root cannot be inferred. When nothing resolves, note says why. For a chain, the frames field describes the final exception. Earlier sections appear in causes in printed order, with relation set to cause or context according to the link to the next exception. For an ExceptionGroup, frames is the stack that raised the group, and members holds each sub-exception (nested groups included) with its own frames; omitted_members counts those the traceback itself left out. Use this to ground a failure report in the indexed code before deciding where to look. |
| `rank_root_causes` | Rank the sites that can explain a Python traceback's failure, best first. The anchor (failing) is the innermost frame the graph resolves; anchor_is_crash_site is false when the actual crash line sits deeper (a library frame, or a frame the graph cannot match), so the ranking reads as relative to the deepest resolvable frame. Candidates score by three additive signals: being a FLOWS_TO source into the failing frame (a possible producer of the failing value), sitting on the crashing stack itself, and reaching the failing frame through CALLS edges (closer callers score higher). Each candidate carries its file, definition line, reasons, and the call path to the failure. When the project has no FLOWS_TO edges the ranking degrades to a CALLS-only walk and flow_used is false; flow_gaps always names the files outside flow-analysis coverage. FLOWS_TO coverage requires indexing with the `io` capture group. For an MCP server, set `CGR_CAPTURE=io` in the server environment before running index_repository or update_repository, then reindex after changing it. Frames from another checkout resolve as in explain_traceback, and resolution plus note say why a ranking is empty. For a chain, the causes list gives earlier rankings in printed order. The main ranking follows explicit causes back to the original failure, keeping wrapper frames as candidates. A context link stops that walk. For an ExceptionGroup, the ranking anchors where the group was raised, and members ranks each sub-exception against its own failing frame. |
<!-- /SECTION:mcp_tools -->

The graph tools refuse, rather than answer empty, a question the graph cannot
answer: an unknown `project`, a server root that was never indexed when
`project` is omitted, and, for `callers`, `callees`, `implementors`,
`overrides`, `importers` and `tests_reaching`, a qualified name the graph does
not hold. A refusal is a result with `isError: true` and the JSON
`{"error": "..."}`, naming close matches when there are any, so `[]` always
means the name is in the graph and nothing matches it. `definition` still
answers `found: false` for a qualified name it does not find.

The graph holds line numbers, not source text. When a file has changed since
the last sync, those lines may hold other code, so the tools leave its source
out and name the file: `definition` answers with `source: null` and a
`warning`, `context` leaves out the pieces from that file and sets `warning`,
and `get_code_snippet` and `get_function_source` refuse. `reingest` with the
file's path brings the source back.

### Scope reads by service

The [deployment guide](deployment.md) shows how to capture services and
their configuration. Start with `services(project="infra")` to see their
qualified names, hosts and project mappings. In tools whose input schema
includes `service`, choose either `project` or `service`. A short service name
must be unique. The full name, for example `service::infra::api`, also works.

`endpoints(service="api")` reads the project built by the service.
`config_definitions(key="TOKEN", service="api")` follows injections,
`config_readers(key="TOKEN", service="api")` returns code locations,
and `unresolved_config(project="infra", environment="compose:default")`
shows which services lack definitions. `topology(service="api")` includes
the service's incoming and outgoing paths. A workspace must include the
manifest owner and the built project. A service with no project mapping is
listed, but cannot select a code project for tools such as `callers`.

### Message destinations

Use `topics(project="billing")` to list the project's destinations and
counts by project. `topic_consumers(topic="kafka::orders", project="billing")`
lists the handlers and registration sites. `topic_publishers` accepts the
same arguments and follows subscriptions back to the publishing sites.
These read-only tools require `+io`. See [Messaging](messaging.md) for
the scope of a lookup and the meaning of `async_hops` in `flow_verdict`.

### Filtering guesses

The `callers`, `callees`, `tests_reaching` and `dead_code` tools accept
`"min_resolution": "unique_name"`. At each hop this keeps heuristic edges
with one eligible name match, overloads, exact matches and confirmed calls.
Omit the filter to follow every edge. Reindex older graphs to record
`candidates` and `heuristic_kind` on new guesses.

For `rename`, pass `"allow_heuristic": "unique_name"` to accept only those
single-match guesses. The default still refuses guesses. Passing `true`
also accepts ranked guesses and unplanned occurrences. Use `"dry_run": true`
to review the sites first.

### Read-only mode and tool annotations

Each tool tells the client whether it writes: `readOnlyHint` on the tools that
only read, and `destructiveHint` on `wipe_database`, `delete_project`,
`index_repository`, `rename`, `change_signature`, `move`, `extract`,
`inline`, `surgical_replace_code`, `write_file`, `author_markdown` and `structural_replace`. All of them carry `openWorldHint: false`: none reaches
past this server's graph and files. A client with its own approval rules can
key them on these.

To give a client queries and nothing else, start the server read-only:

```bash
cgr mcp-server --read-only    # or MCP_READ_ONLY=true
```

`write_file`, the edit tools, indexing, `annotate`, `delete_project` and
`wipe_database` are then neither listed nor run: a call by name returns an
error with `isError: true`. In either mode `read_file` refuses files that look
like credentials (`.env`, private keys, `.git/config`, ...); export
`CGR_ALLOW_SENSITIVE_READS=true` in the server's environment to serve them (a
`.env` in its working directory cannot set it). `write_file` and
`surgical_replace_code` refuse to change the same files unless
`CGR_ALLOW_SENSITIVE_WRITES=true`, and never write inside `.git`.

![A Python MCP client over stdio listing the server's tools and calling list_projects, resolve, callers, get_code_snippet and find_duplicate_code on pallets/itsdangerous](../assets/demos/mcp-server-tools.gif)

*`call_tools.py` is a small client built on the `mcp` Python SDK; none of these tools calls an LLM.*

## Authoring Markdown

Call `author_markdown` before creating a new plan. It scans live `.md` and
`.markdown` files under the server root, respects repository ignores and
skips sensitive paths and symlinks. It requires the `treesitter-full` extra.
The read-only server omits this tool because it can also apply edits.

```json
{"action": "review", "purpose": "planning", "scope": "service-api", "topic": "payments"}
```

The response recommends an existing `target`, lists `related_plans` and
shows shared goals with file and line numbers. Review the suggestions
before editing. Declared `purpose` and `scope` come from YAML front matter.
Without a declared purpose, the tool checks the filename, first heading and
task markers for evidence of a plan, summary, TODO or specification. Topic
matches in paths and titles rank above matches in entries. Files are related
when their declared scopes match, or when neither has a scope and they share
a directory. The tool never creates a new file.

To check off the same task in a plan and a TODO, preview a sync.

```json
{
  "action": "sync",
  "target": "docs/plan.md",
  "previous": "- [ ] Ship cards",
  "content": "- [x] Ship cards"
}
```

- `append` takes a single goal or unordered list item in `content`. It reports
  existing copies instead of proposing a duplicate. Matching ignores case,
  spacing, bullet style and checkbox state.
- `sync` matches `previous` in the target and related files. It refuses
  ambiguous copies, conflicting checkbox states and duplicate replacement goals.
- `consolidate` takes an explicit list of other plan `paths`. It moves plain
  list items into the target, folds shared tasks together and leaves a link
  behind. Prose, nested tasks, examples and items with Markdown links stay
  in the original file.

**Show the full diff and get approval.** To apply, repeat the same request
with `apply_preview` set to the returned `preview_id`. A changed edit requires
a fresh preview. One `edits_undo` reverses the whole transaction, also when
the server was stopped part way through writing it. As with `write_file`,
the applied edit refreshes the graph: `graph_synced` says whether it did, and
`graph_error` why it could not.

Use `directory` to narrow the search. Reviews cover up to 1,000 UTF-8 files
(1 MiB each, 16 MiB total) and list up to 20 suggestions per category.
Edits cover up to 24 files and a 128 KiB diff. Use the regular editor for
multi-line content or entries over 2,048 characters.

## Example Usage

```
> Index this repository
> What functions call UserService.create_user?
> Update the login function to add rate limiting
```

### Follow a search across several steps

Use `intelligent_code_search` to mix graph lookups and semantic ranking in
one indexed project. This request finds callers of `pay`, follows them back
to their tests, then ranks functions in those test files. It also works in
read-only mode. Semantic steps require the `semantic` extra and an index
built with embeddings.

```json
{
  "project": "shop",
  "natural_language_query": "Which tests cover payment at checkout?",
  "plan": [
    {"step": 1, "type": "graph", "query": "resolve pay"},
    {"step": 2, "type": "graph", "query": "callers"},
    {"step": 3, "type": "graph", "query": "tests_reaching", "extract": "file_paths"},
    {"step": 4, "type": "semantic", "query": "test charging a card at checkout"}
  ]
}
```

Read `final` for the last useful hits on each branch, `merged` for unique
symbols with their step numbers and direct graph predecessors (`via`), and
`hops` for individual results, scores, extracted values and failures.

- Number 1–12 steps in order. Each depends on the previous one by default.
  Use `"depends_on": []` to start an independent branch or `[1, 2]` to join
  two branches. The server runs them in order under one graph read lock.
- Start with a symbol, `resolve NAME`, `endpoints TEXT` (requires IO capture),
  or a semantic description. Use `callers`, `callees`, `implementors`,
  `overrides` or `tests_reaching` to traverse from previous hits. For a
  first step, supply the symbol directly as in `callers pay`. Graph steps
  accept these operations, never arbitrary Cypher.
- For a following semantic step, `extract` defaults to `symbols` and appends
  qualified names to its query. Use `file_paths` or `entity_ids` to keep
  only matching candidates from a window of 100. Set `top_k` from 1 to 20
  (default 5) to limit each step and the final list.
- Optional `stop_conditions` include `"enough_results"` for a full step or
  `"confidence>0.85"` for a semantic score above that threshold. The
  planner's optional `confidence` (0–1) is reported separately.

A failed or empty step blocks its dependents. Independent branches can
still finish, and a partial result keeps earlier evidence. With no plan or
no hits across the plan, the server tries the original question as a symbol
lookup and then as a semantic search. Invalid plans sent directly are rejected.

#### Connect a planner

An MCP host can supply these steps itself or call
`codebase_rag.mcp.client.planned_search` with two connected MCP sessions.

```python
from codebase_rag.mcp.client import planned_search

reply = await planned_search(
    server,
    planner,
    "plan_retrieval",
    "Which tests cover payment at checkout?",
    project="shop",
)
```

Choose a planner tool (here `plan_retrieval`) that accepts `{"query": "..."}`
and returns a JSON object containing `plan` and optionally `confidence`,
`stop_conditions` and `notes`, as structured content or a single text block.
Only the question goes to that tool. The host supplies the project and limit.
A Sequential Thinking server that returns thoughts alone needs an adapter
to produce this format. On timeout, an error or an invalid reply, the
client asks the search server to use its local fallback. This helper starts
no services and needs no new environment variables.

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

![Two named instances, code-graph-rag-backend and code-graph-rag-frontend, added with claude mcp add and both reported Connected by claude mcp list](../assets/demos/mcp-server-multi-repo.gif)

!!! note
    Each MCP instance indexes and updates the project for its own `TARGET_REPO_PATH`. `index_repository` rebuilds that project from scratch (its nodes and embeddings), and `update_repository` syncs it incrementally. Other projects in the shared graph are not touched, so several instances, one per repository, can share one Memgraph, and cross-service links between their projects keep working (see [multi-project](multi-project.md)). Only `wipe_database` removes every project.

### Serving a workspace

One server can serve every repository of a [workspace](multi-project.md) instead of a single root. Pass `--workspace NAME`, or set `MCP_WORKSPACE=NAME` in the launch config's environment (an MCP client's config has an environment and no flags):

```bash
claude mcp add --transport stdio code-graph-rag-workspace \
  --env MCP_WORKSPACE=my-workspace \
  --env TARGET_REPO_PATH=/path/to/one/of/its/repos \
  -- uv run --directory /path/to/code-graph-rag code-graph-rag mcp-server
```

![A workspace server for the backend workspace added and connected, then list_projects showing only the workspace's two projects and resolve refusing a project outside it](../assets/demos/mcp-server-workspace.gif)

A workspace server lists the workspace's indexed projects, refuses a `project` argument outside the workspace (naming the projects it serves), defaults a request without `project` to the repo rooted at `TARGET_REPO_PATH` or to the only repo, and reads source for each repo from its own root. The workspace narrows the choice only: a workspace repo that is not indexed is still refused as unknown, exactly as without a workspace, but the refusal's close matches and its list of indexed projects come from the workspace's own projects, never from others in the shared graph.

`list_projects` names a workspace repo the graph does not hold under its project name in `not_indexed`, with a `hint` giving the command that indexes each one as its own project: `cgr start --repo-path PATH --project-name PROJECT --update-graph`. When the repo's code is in the graph under another project, the hint names it: a project indexed from the directory holding the repos (one project for all of them) or from the repo under another name.

## Troubleshooting

| Issue | Solution |
|-------|----------|
| Can't find uv/code-graph-rag | Use absolute paths from `which uv` |
| Wrong repository analysed | Set `TARGET_REPO_PATH` to an absolute path |
| `Configuration Error: The MCP server was started in ...` | The client started the server in your home directory or `/` and `TARGET_REPO_PATH` is not set. Set it to the project's directory |
| Memgraph connection failed | Ensure `docker ps` shows Memgraph running |
| Tools not showing | Run `claude mcp list` to verify installation |

## Remove

```bash
claude mcp remove code-graph-rag
```

![claude mcp remove code-graph-rag, then claude mcp list showing no servers configured](../assets/demos/mcp-server-remove.gif)
