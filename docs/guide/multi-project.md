---
description: "Index several repositories into one knowledge graph and query across them, including microservice architectures."
---

# Multi-Project Graphs

One Memgraph instance can hold the graphs of several repositories at once.
Each indexed repository becomes a `Project` node, every qualified name is
prefixed with that project's name, and retrieval tools read source files
through each node's recorded absolute path, so answers stay correct no
matter which directory you launch from.

## Indexing several repositories

Index each repository separately; every run adds (or refreshes) one project
in the shared graph:

```bash
cgr start --repo-path ~/services/user-service --update-graph
cgr start --repo-path ~/services/order-service --update-graph
```

![cgr start --update-graph indexing user-service and then order-service into the same graph](../assets/demos/multi-project-index.gif)

Project names are derived from the directory name plus a short hash of the
full path (for example `user-service__a1b2c3d4`), so two checkouts with the
same folder name never overwrite each other. Pass `--project-name` to choose
a name yourself. A chosen name cannot contain `.`: it separates the parts of
a qualified name, so a project `acme.web` would share nodes with the `web`
package of a project `acme`.

Each `Project` node records the repository root it was indexed from
(`root_path`), and every code node stores the absolute path of its source
file, which is what allows cross-project retrieval from any working
directory.

## Querying across projects

`cgr start` scopes queries to the selected repository by default. To query
several projects in one session:

```bash
# Explicit list of project names
cgr start --repo-path ~/services/user-service --projects "user-service__a1b2c3d4,order-service__e5f6a7b8"

# Or a saved workspace
cgr workspace create backend
cgr workspace add-repo backend ~/services/user-service
cgr workspace add-repo backend ~/services/order-service
cgr start --workspace backend
```

![cgr workspace create, add-repo and show for the backend workspace, cgr export --workspace backend, and cgr stats --workspace backend counting both projects](../assets/demos/multi-project-workspace.gif)

*`cgr start --workspace backend` opens the LLM chat and is not part of the recording.*

`--projects` overrides `--project-name`; `--workspace` expands to every
repository saved in the workspace. See `cgr help workspace` for the full
workspace command set.

`cgr start --workspace backend --update-graph` syncs each of the workspace's
repositories under its own project name, then opens the assistant scoped to
the workspace, which `-a`, `--output-format` and `--projects` reach as they
do without `--update-graph`; `--no-sync` is refused. `--repo-path` and the
current directory play no part in it.
`--clean`, `-o` and `--interactive-setup` apply to one repository, so they are
refused with `--workspace --update-graph`. A sync of your home directory or
the filesystem root is refused unless you pass `--yes`. A workspace with no
repositories is refused too, since it has nothing to sync and no project to
scope the assistant to; without `--update-graph`, `--projects` can still name
the projects to chat about.

A workspace is saved as `~/.cgr/workspaces/<name>.toml`, so its name is an
identifier, not a path: it starts with a letter or digit, uses only
letters, digits, `.`, `_` and `-`, and is at most 250 characters long. Any other
name (empty, `a/b`, `../x`, or over 250 characters) is refused with exit 1 before
a file is touched.

## Semantic search within one project

When several projects share the graph, semantic search can be confined to a
single project: the agent's `semantic_search` tool accepts an optional
project name and then only returns matches whose qualified names belong to
that project. Without it, results are ranked across every indexed project.

## Tracing calls between services

With the `io` capture group enabled, a route handler such as
`@app.get("/users/{id}")` becomes an endpoint resource
(`resource::ENDPOINT::GET /users/{id}`) connected to its handler by an
`EXPOSES` edge, and a client call like
`requests.get("http://user-service:8000/users/42")` becomes a network
resource connected to its caller by `READS_FROM`/`WRITES_TO`. After each
indexing run, known client URLs are matched against the endpoint path
templates in the graph (`{id}` matches one path segment) and linked with
`RESOLVES_TO`, so a request in one service traces to the handler in
another:

```bash
cgr start --repo-path ~/services/user-service --update-graph --capture io
cgr start --repo-path ~/services/order-service --update-graph --capture io
```

```cypher
MATCH (caller)-[r:READS_FROM|WRITES_TO]->(:Resource {kind: 'NETWORK'})
      -[:RESOLVES_TO]->(route:Resource {kind: 'ENDPOINT'})<-[:EXPOSES]-(handler)
WITH caller, r, handler, head(split(route.name, ' ')) AS verb
WHERE verb = 'ANY' OR verb = r.method
   OR (r.method IS NULL AND type(r) = CASE
       WHEN verb IN ['DELETE', 'PATCH', 'POST', 'PUT'] THEN 'WRITES_TO'
       ELSE 'READS_FROM' END)
RETURN DISTINCT caller.qualified_name, handler.qualified_name
```

![Both services indexed with --capture io, then the query in mgconsole linking order-service's fetch_user to user-service's get_user handler](../assets/demos/multi-project-tracing.gif)

Calls to the same URL share a resource. The access edge records the HTTP
method when the indexer can read it. A GET and a DELETE on `/users/1` each
reach their own handler and leave the PUT handler with zero callers.
An `ANY` route accepts both. For an unknown method or an older graph,
the query uses the direction of that individual access. Reindex clients
with `--capture io` to capture their methods.

### Cross-service edges

What the route extractors recognise, and what the links can and cannot say:

| Language | Routes recognised |
|----------|-------------------|
| Python | FastAPI and Flask style decorators (`@app.get`, `@router.post`, `@app.route`), with `include_router` mount prefixes resolved |
| JavaScript / TypeScript | Express and `express.Router` handlers (`app.get(...)`, `router.post(...)`), including handlers registered as options. The handler is the last argument after the path (earlier ones are middleware); an inline function or arrow is its own handler node |
| Java / Kotlin | Spring `@RestController` or `@Controller` with class and method `@RequestMapping` or method shortcuts such as `@GetMapping` |
| C# | ASP.NET Core `[Route]` and `[HttpGet]` etc. on controllers and actions. For example, `api/[controller]` on `ProductsController` and `{id:int}` on its GET action expose `GET /api/products/{id}`. |
| TypeScript | NestJS `@Controller('users')` and `@Get(':id')` expose `GET /users/:id`. A pathless `@Post()` exposes `POST /users`. |
| Go | `http.HandleFunc` / `Handle`, and the `echo`, `gin`, `chi` and `mux` router factories |

Within a module, the indexer follows literal prefixes through gin and echo
`Group`, chi `Route` and `Mount`, Express `use` and Fastify `register`. For
example, mounting the same Express router at `/v1` and `/v2` gives its
`GET /users` handler two templates, `GET /v1/users` and `GET /v2/users`.
A computed mount prefix contributes no template.

For file-based JavaScript and TypeScript routes, cgr looks for a framework
config or package dependency in the app directory. With `--capture io`,
Next.js `app/(shop)/products/[id]/route.ts` exporting `GET` exposes
`GET /products/{id}`. A literal `basePath` in the Next config prefixes
the route. Private folders and parallel slots are skipped. A default
handler in `pages/api/hello.ts` exposes `ANY /api/hello`.

SvelteKit `+server` and Astro endpoints use named HTTP exports. Nuxt
`server/api` uses the filename verb or `ANY`. A Remix `loader` handles
GET and an `action` handles POST, PUT, PATCH and DELETE. The module owns
factory-generated handlers. A final `{...slug}` matches one or more
segments and `{...slug?}` also accepts an empty tail. The indexer reads
source files and never runs framework configuration.

A client URL links to an endpoint when its path matches the endpoint's
template. With `--capture io`, Python and JS/TS clients can use a string
constant defined once in the same file or imported by name from a
first-party module. For example, if `settings.py` defines
`API = "http://users:8000"`, then `from settings import API` followed by
`requests.get(f"{API}/users/{uid}")` records
`http://users:8000/users/{uid}`. A template substitution or unknown part
of a concatenation can stand for a path segment. The `constants` capture
group is optional.

The index also reads Go string constants, Java `static final` fields in
`new URL(...)` and C# `const` fields in HTTP client calls. It combines an
HTTPX `base_url` or Axios `baseURL` with a relative path. In Go, a
`NewRequest` URL counts when a recognised HTTP client sends the request
with `Do`. An environment variable's default cannot establish a host.
Shadowed or reassigned names can leave a placeholder or `<dynamic>`.

RPC and dispatch resources join
their callers directly (`READS_FROM`/`WRITES_TO` on the resource itself)
and need no `RESOLVES_TO`.

Three deterministic MCP tools read these edges, all project-scoped like the
other graph tools: `endpoints` lists what a project exposes with how many
call sites in the whole graph reach each one; `endpoint_callers` lists the
call sites in any project that reach one endpoint, by handler name or by
identity (`GET /users/{id}`, in any parameter syntax: `:id` and `<id>` name
the same route; a concrete `GET /users/42` names the routes serving it), and
refuses a target that names no endpoint, suggesting the close ones;
`remote_dependencies` lists every network
access a project makes with the handler it resolves to, keeping the
unresolved ones. These edges exist only where the `io` group was
captured, and each sync records its capture on the Project node: on a
project whose last sync left out an `io` relationship the tool needs
(`endpoint_callers` needs `EXPOSES`, `READS_FROM`, `WRITES_TO` and
`RESOLVES_TO`), an empty answer comes back as an error naming the group,
the missing relationships and the re-index command rather than as `[]` (a
graph synced before the record existed answers as before).
`cgr dead-code --no-endpoint-roots` stops rooting a decorator-routed
handler (FastAPI, Flask) by its decorator alone: such a handler whose
endpoint no indexed call site reaches is reported. A handler
registered by a call (Go `HandleFunc`, Express `app.get(path, handler)`)
stays live through that registration, whatever the switch. Endpoints are
recorded only by the `io` capture group, so the switch needs the project
indexed with `--capture io`: on a project that has route handlers but no
recorded endpoint, the command refuses and says so rather than report
nothing unreachable. On a graph holding one project the report reads as
"no callers indexed", which the command says; index the calling services
first.

Two analyses follow the link across the boundary. `flow_verdict` continues
a `FLOWS_TO` walk from a client's network resource into the handler it
resolves to (and from an RPC or dispatch resource into its handler), loads
that handler's project's own flow edges once the walk reaches the hop, and
reports the pairs where the path crossed into another project as
`remote_hops` (a service calling itself over HTTP is not a boundary). A
`NO_FLOW` verdict needs full coverage of every project the walk entered,
not only the asked one. For Python clients and FastAPI routes a matching
[request body flow](../architecture/data-flow-edges.md#following-an-http-request-body)
can continue to a sink inside the handler. When the walk cannot prove
where a request goes, the handler appears among the gaps of an `UNKNOWN`
verdict for a resource sink.

The structural delta after a write lists, on a
signature change, the `remote_callers`: call sites in other projects
reaching the changed handler's endpoint, which no `CALLS` edge would ever
name.

## Housekeeping

```bash
# Remove one project without touching the others
cgr delete-project --project user-service__a1b2c3d4
```

![cgr delete-project removing user-service from the graph and its vectors, while order-service's fetch_user still resolves](../assets/demos/multi-project-delete.gif)

Deleting a project also removes its embeddings from the vector store and
its notes (glosses written with the MCP `annotate` tool), the same as the
MCP `delete_project` tool, so indexing the checkout again starts with no
notes. Definitions an interrupted sync left with no link to their module
go too, found by the project's name. So does the marker of a sync that
was interrupted on this machine and whose process has since exited, which
would otherwise keep the deleted project in `cgr status` as interrupted.

A checkout that was moved, renamed or deleted leaves its project behind with a
`root_path` that no longer exists; `cgr status` marks those `(missing)`. Sweep
them in one pass:

```bash
# List the projects whose root is gone, removing nothing
cgr prune --dry-run

# Remove them, asking first
cgr prune
```

A project is pruned only when its root is provably absent -- an unreadable
directory (a permissions error, an unavailable mount) is treated as live --
the checkout `cgr` itself runs from is never pruned, every purge is
verified against a fresh read of the graph before it is reported, and the
purge itself is conditional on the project still naming the root that was
checked, so a concurrent sync repointing the project is skipped, not
destroyed. A pruned project loses what `delete-project` takes: its graph,
its embeddings and its notes.

Prune also leaves a project alone while a sync of the same name may be
writing it, from any checkout or machine: every sync marks the project in
the graph before its first write, and prune checks for that mark before
and during the purge. A mark left by a sync whose process has exited on
this machine is cleared first. One from a sync on another machine stays,
and the project is skipped until that sync has finished.

Prune judges `root_path`s on the machine it runs on: a shared graph whose
projects were indexed inside containers or on other hosts reads those roots
as missing from here. Prune only a graph whose checkouts live on the machine
asking.
