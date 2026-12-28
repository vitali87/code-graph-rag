---
description: "Knowledge graph schema with node types, relationships, and language-specific AST mappings."
---

# Graph Schema

The knowledge graph uses a unified schema across all supported languages.

## Node Types

A label marked opt-in belongs to a [capture group](#capture-groups) that a default index leaves out, so it appears only once that group is enabled.

<!-- SECTION:node_schemas -->
| Label | Properties |
|-----|----------|
| Project | `{name: string, root_path: string?, captured_relationships: list[string]?, last_synced_at: string?, python_frontend: string?, call_pass_failures: list[string]?}` |
| Package | `{qualified_name: string, name: string, path: string, absolute_path: string}` |
| Folder | `{path: string, name: string, absolute_path: string}` |
| File | `{path: string, name: string, extension: string?, absolute_path: string}` |
| Module | `{qualified_name: string, name: string, path: string, absolute_path: string, docstring: string?, flow_covered: boolean?, generated: boolean?, generator: string?, go_package: string?, start_line: int?, end_line: int?, decorators: list[string]?, rust_cfg_test_mods: list[string]?, rust_ungated_mods: list[string]?, front_matter: list[string]?, broken_links: list[string]?, unresolved_specifiers: list[string]?, unresolved_references: list[string]?, interface_fingerprint: string?, php_namespace: string?, python_runtime_reexports: list[string]?}` |
| Class | `{qualified_name: string, name: string, modifiers: list[string], decorators: list[string], path: string, absolute_path: string, start_col: int?, start_line: int?, decorated_start_line: int?, end_line: int?, docstring: string?, is_exported: boolean?, generated: boolean?, generator: string?, anchor_hash: string?, namespace: string?, generic_arity: int?, non_method_members: list[string]?, callable_fields: list[string]?, type_checking_only: boolean?, kind: string?, type_parameters: list[string]?, type_constraints: list[string]?, generic_bases: list[string]?, value_type: boolean?, base_types: list[string]?, indexer_types: list[string]?, field_types: list[string]?}` |
| Function | `{qualified_name: string, name: string, modifiers: list[string], decorators: list[string], path: string, absolute_path: string, start_col: int?, name_start_line: int?, name_start_col: int?, start_line: int?, decorated_start_line: int?, end_line: int?, docstring: string?, is_exported: boolean?, generated: boolean?, generator: string?, rust_visibility: string?, is_macro: boolean?, namespace: string?, is_object_member: boolean?, object_binding: string?, is_body_scoped_name: boolean?, is_program_main: boolean?, positional_params: list[string]?, return_type: string?, param_types: list[string]?, first_return_type: string?, chain_return_type: string?, ast_fingerprint: string?, ast_fingerprint_nodes: int?, ast_branch_fingerprints: list[string]?, anchor_hash: string?}` |
| Method | `{qualified_name: string, name: string, modifiers: list[string], decorators: list[string], path: string, absolute_path: string, start_col: int?, name_start_line: int?, name_start_col: int?, start_line: int?, decorated_start_line: int?, end_line: int?, docstring: string?, is_exported: boolean?, is_property: boolean?, member_aliases: list[string]?, overrides_external: boolean?, is_program_main: boolean?, positional_params: list[string]?, return_type: string?, param_types: list[string]?, chain_return_type: string?, signature: string?, declared_in_class: boolean?, generated: boolean?, generator: string?, extension_receiver: string?, extension_namespace: string?, extension_receiver_arity: int?, type_parameters: list[string]?, type_constraints: list[string]?, implicit_conversion: list[string]?, parameter_modes: list[string]?, ast_fingerprint: string?, ast_fingerprint_nodes: int?, ast_branch_fingerprints: list[string]?, anchor_hash: string?}` |
| Interface | `{qualified_name: string, name: string, path: string, absolute_path: string, modifiers: list[string]?, decorators: list[string]?, start_col: int?, start_line: int?, decorated_start_line: int?, end_line: int?, docstring: string?, is_exported: boolean?, generated: boolean?, generator: string?, anchor_hash: string?, namespace: string?, generic_arity: int?, type_parameters: list[string]?, type_constraints: list[string]?, type_parameter_variances: list[string]?, generic_bases: list[string]?, base_types: list[string]?, indexer_types: list[string]?, field_types: list[string]?, embeds: list[string]?, implementers_unknown: string?}` |
| Enum | `{qualified_name: string, name: string, path: string, absolute_path: string, modifiers: list[string]?, decorators: list[string]?, start_col: int?, start_line: int?, decorated_start_line: int?, end_line: int?, docstring: string?, is_exported: boolean?, generated: boolean?, generator: string?, anchor_hash: string?, namespace: string?}` |
| Type | `{qualified_name: string, name: string, path: string?, absolute_path: string?, modifiers: list[string]?, decorators: list[string]?, start_col: int?, start_line: int?, decorated_start_line: int?, end_line: int?, docstring: string?, is_exported: boolean?, anchor_hash: string?}` |
| Union | `{qualified_name: string, name: string, path: string?, absolute_path: string?, modifiers: list[string]?, decorators: list[string]?, start_col: int?, start_line: int?, decorated_start_line: int?, end_line: int?, docstring: string?, is_exported: boolean?, anchor_hash: string?, callable_fields: list[string]?, field_types: list[string]?}` |
| ModuleInterface | `{qualified_name: string, name: string, path: string, absolute_path: string, module_type: string}` |
| ModuleImplementation | `{qualified_name: string, name: string, path: string, absolute_path: string, implements_module: string, module_type: string}` |
| ExternalPackage | `{name: string}` |
| ExternalModule | `{qualified_name: string, name: string, path: string}` |
| Resource (opt-in: [`io`](#capture-groups)) | `{qualified_name: string, name: string, kind: string, project: string?}` |
| Table (opt-in: [`schema`](#capture-groups)) | `{qualified_name: string, name: string, schema: string, project: string, path: string, start_line: int, end_line: int, source_kind: string, database_ids: list[string]?}` |
| Column (opt-in: [`schema`](#capture-groups)) | `{qualified_name: string, name: string, project: string, path: string, start_line: int, data_type: string?, nullable: boolean?, is_primary_key: boolean?}` |
| Service (opt-in: [`deployment`](#capture-groups)) | `{qualified_name: string, name: string, project: string, environment: string, hostnames: list[string], ports: list[string], image: string?, build_context: string?, source: string, path: string, start_line: int}` |
| Environment (opt-in: [`deployment`](#capture-groups)) | `{qualified_name: string, name: string, project: string, source: string, path: string, start_line: int}` |
| ConfigKey (opt-in: [`deployment`](#capture-groups)) | `{qualified_name: string, key: string, kind: string, project: string, environment: string, origin: string?, path: string, start_line: int, has_value: boolean}` |
| Section | `{qualified_name: string, name: string, heading_level: int, start_line: int, end_line: int, path: string, absolute_path: string}` |
| Pattern (opt-in: [`findings`](#capture-groups)) | `{qualified_name: string, name: string, message: string, start_line: int, end_line: int, path: string, snippet: string?}` |
| CodeSmell (opt-in: [`findings`](#capture-groups)) | `{qualified_name: string, name: string, message: string, start_line: int, end_line: int, path: string, snippet: string?}` |
| SecurityIssue (opt-in: [`findings`](#capture-groups)) | `{qualified_name: string, name: string, message: string, start_line: int, end_line: int, path: string, snippet: string?}` |
| Gloss (opt-in: [`glosses`](#capture-groups)) | `{qualified_name: string, kind: string, status: string, body: string, created_by: string, created_at: string, commit_sha: string?, target_qn: string, target_hash: string?, anchor_quote: string?, anchor_prefix: string?, anchor_suffix: string?, anchor_state: string, moved_from: string?, candidate_qns: list[string]?, project: string?, write_id: string?, mention_qns: list[string]?, mention_hashes: list[string]?, mention_quotes: list[string]?, mentions_lost: list[string]?}` |
| Parameter (opt-in: [`parameters`](#capture-groups)) | `{qualified_name: string, name: string, index: int, path: string, absolute_path: string, start_line: int?, start_col: int?, type_name: string?, is_variadic: boolean?, has_default: boolean?}` |
| Field (opt-in: [`fields`](#capture-groups)) | `{qualified_name: string, name: string, path: string, absolute_path: string, start_line: int?, start_col: int?, type_name: string?, modifiers: list[string]?, is_static: boolean?, docstring: string?}` |
| EnumVariant (opt-in: [`enum_variants`](#capture-groups)) | `{qualified_name: string, name: string, path: string, absolute_path: string, start_line: int?, start_col: int?, index: int, value: string?, docstring: string?}` |
| Constant (opt-in: [`constants`](#capture-groups)) | `{qualified_name: string, name: string, path: string, absolute_path: string, start_line: int?, start_col: int?, type_name: string?, value: string?, docstring: string?}` |
<!-- /SECTION:node_schemas -->

`start_col` and `name_start_col` are 0-based UTF-8 byte offsets into their line, the unit tree-sitter counts, not characters: on a line with non-ASCII text before the definition they are larger than the column an editor shows (issue #3162).

`ExternalModule` stands for an imported module that lives outside the repository (a third-party or stdlib target of `IMPORTS`, or a positively-external base class target of `INHERITS`/`IMPLEMENTS`). Its `path` is the resolved external module path, not a member name from an individual import. Rebuild indexes created by older versions to normalize all existing external-module paths.

`Project.captured_relationships` lists the relationship types the project's last sync captured (the resolved capture selection, as the index manifest records it). The `endpoints`, `endpoint_callers` and `remote_dependencies` tools read it: on a project synced without the `io` group they explain that and how to re-index, instead of answering `[]`. A graph synced before the property existed has none, and those tools answer as before.

`Resource` is a synthetic node standing for an external I/O target (a file, environment variable, network endpoint, database, standard stream, socket). Its `qualified_name` has the form `resource::<KIND>::<identity>`, where `identity` is a static string literal when one is available and `<dynamic>` otherwise, and `kind` is one of `FILE`, `NETWORK`, `DATABASE`, `STDIN`, `STDOUT`, `STDERR`, `ENV`, `SOCKET`. Resource nodes are captured only when the `io` capture group is enabled (see below).

`Section` is a heading in a document (Markdown), holding the heading's text, its level (1-6) and its line span. Links in the document start at the section they sit in, and a link whose anchor names a heading ends at that heading's section (see [Document links](#document-links)). Sections nest through `CONTAINS_SECTION` by heading level, so a subheading hangs off the heading above it rather than off the file; a top-level heading hangs off the document's `Module`. The span covers the heading and the prose beneath it, ending at the line before the next heading at the same or a shallower level (or at end of file), so a parent section's span contains its subsections.

`Pattern`, `CodeSmell`, and `SecurityIssue` are ast-grep finding nodes, captured only when the `findings` capture group is enabled.

`EnumVariant` is one member of an enum, captured only when the `enum_variants` capture group is enabled. Its `qualified_name` is the enum's plus `.<name>`, `index` is its declaration order (also on the `HAS_VARIANT` edge), and `value` is the discriminant exactly as written after `=`, absent when there is none. Rust, Java, C, C++, C#, PHP, TypeScript/TSX (`enum`, `const enum`, `declare enum`) and Dart (plain and enhanced enums; constructor arguments are not a `value`) hang their variants off the `Enum` node. A Python enum is a class whose direct base is `enum.Enum`, `IntEnum`, `StrEnum`, `Flag`, `IntFlag` or `ReprEnum` (under any import alias), so it stays a `Class` and its variants hang off that `Class`. Its members are its class-level assignments, except the `_ignore_` list and the names in it, dunder, sunder and private names, bare annotations, and descriptors (`lambda`, `property()`, `staticmethod()`, `classmethod()`, `nonmember()`). A class that only reaches `enum.Enum` through a first-party base is not recognised.

## Relationships

Every relationship type belongs to exactly one [capture group](#capture-groups). A relationship marked opt-in belongs to a group that a default index leaves out, so it appears only once that group is enabled.

<!-- SECTION:relationship_schemas -->
| Source | Relationship | Target |
|------|------------|------|
| Project, Package, Folder | CONTAINS_PACKAGE | Package |
| Project, Package, Folder | CONTAINS_FOLDER | Folder |
| Project, Package, Folder | CONTAINS_FILE | File |
| Project, Package, Folder | CONTAINS_MODULE | Module |
| Module, Section | CONTAINS_SECTION | Section |
| Module, Function, Method, Class | DEFINES | Class, Function, Method, Enum, Interface, Type, Union, Module |
| Class, Interface, Enum, Type, Union | DEFINES_METHOD | Method |
| Module | IMPORTS | Module, ExternalModule |
| Module | EXPORTS | Class, Function |
| Module | EXPORTS_MODULE | ModuleInterface |
| Module | IMPLEMENTS_MODULE | ModuleImplementation |
| Class, Interface, Function | INHERITS | Class, Interface, Function, ExternalModule |
| Class, Enum | IMPLEMENTS | Interface, Class, Enum, ExternalModule |
| Interface | INHERITS | Type |
| Class | IMPLEMENTS | Type |
| Type | IMPLEMENTS | Interface |
| Method, Function | OVERRIDES | Method |
| Function, Method | RETURNS | Class, Interface, Enum, Type, Union |
| Function, Method | ACCEPTS | Class, Interface, Enum, Type, Union |
| ModuleImplementation | IMPLEMENTS | ModuleInterface |
| Project | DEPENDS_ON_EXTERNAL | ExternalPackage |
| Module, Section | LINKS_TO | File, Section |
| Module, Function, Method, Class | CALLS | Function, Method, Enum, Type |
| Module, Function, Method, Class | REFERENCES | Function, Method, Class, Module |
| Module, Function, Method, Class | INSTANTIATES | Class |
| Module, Function, Method | REFERENCES | Interface, Enum |
| Module, Function, Method | PUBLISHES_TO (opt-in: [`io`](#capture-groups)) | Resource |
| Module, Function, Method | CONSUMES_FROM (opt-in: [`io`](#capture-groups)) | Resource |
| Module, Function, Method | READS_FROM (opt-in: [`io`](#capture-groups)) | Resource |
| Module, Function, Method | WRITES_TO (opt-in: [`io`](#capture-groups)) | Resource |
| Module, Function, Method, Resource | FLOWS_TO (opt-in: [`io`](#capture-groups)) | Module, Function, Method, Resource |
| Function, Method, File | EXPOSES (opt-in: [`io`](#capture-groups)) | Resource |
| Project | HAS_SERVICE (opt-in: [`deployment`](#capture-groups)) | Service |
| Project | HAS_ENVIRONMENT (opt-in: [`deployment`](#capture-groups)) | Environment |
| Environment | HAS_CONFIG (opt-in: [`deployment`](#capture-groups)) | ConfigKey |
| Environment | DEPLOYS (opt-in: [`deployment`](#capture-groups)) | Service |
| Service | BUILDS (opt-in: [`deployment`](#capture-groups)) | Project |
| Service | INJECTS (opt-in: [`deployment`](#capture-groups)) | ConfigKey |
| ConfigKey | DEFINES_ENV (opt-in: [`deployment`](#capture-groups)) | Resource |
| Service | MAY_REACH (opt-in: [`deployment`](#capture-groups)) | Service |
| Project | HAS_TABLE (opt-in: [`schema`](#capture-groups)) | Table |
| File | DEFINES_TABLE (opt-in: [`schema`](#capture-groups)) | Table |
| File | ALTERS_TABLE (opt-in: [`schema`](#capture-groups)) | Table |
| Table | HAS_COLUMN (opt-in: [`schema`](#capture-groups)) | Column |
| Class, Type, Interface | MAPS_TO (opt-in: [`schema`](#capture-groups)) | Table |
| Module, Function, Method | READS_TABLE (opt-in: [`schema`](#capture-groups)) | Table |
| Module, Function, Method | WRITES_TABLE (opt-in: [`schema`](#capture-groups)) | Table |
| Module, Function, Method | READS_COLUMN (opt-in: [`schema`](#capture-groups)) | Column |
| Module, Function, Method | WRITES_COLUMN (opt-in: [`schema`](#capture-groups)) | Column |
| Table | SAME_TABLE (opt-in: [`schema`](#capture-groups)) | Table |
| Resource | RESOLVES_TO (opt-in: [`io`](#capture-groups)) | Resource |
| Module | IMPLEMENTS_PATTERN (opt-in: [`findings`](#capture-groups)) | Pattern |
| Module | HAS_SMELL (opt-in: [`findings`](#capture-groups)) | CodeSmell |
| Module | HAS_VULNERABILITY (opt-in: [`findings`](#capture-groups)) | SecurityIssue |
| Gloss | ANNOTATES (opt-in: [`glosses`](#capture-groups)) | Module, Class, Function, Method, Interface, Enum, Type, Union |
| Gloss | MENTIONS (opt-in: [`glosses`](#capture-groups)) | Module, Class, Function, Method, Interface, Enum, Type, Union |
| Function, Method | HAS_PARAMETER (opt-in: [`parameters`](#capture-groups)) | Parameter |
| Class, Interface, Enum, Type, Union | HAS_FIELD (opt-in: [`fields`](#capture-groups)) | Field |
| Enum, Class | HAS_VARIANT (opt-in: [`enum_variants`](#capture-groups)) | EnumVariant |
| Module, Class, Interface, Enum, Type, Union | DEFINES_CONSTANT (opt-in: [`constants`](#capture-groups)) | Constant |
| Parameter, Field, Constant | OF_TYPE (opt-in: [`parameters`](#capture-groups)) | Class, Interface, Enum, Type, Union |
<!-- /SECTION:relationship_schemas -->

`REFERENCES` records a non-call mention of a callable or class (a function passed as a value, a callback stored in a dict, a Java method reference such as `Acc::add`). A template tag such as `<ArticleMeta />` can also reference an imported component module in [Vue, Svelte or Astro](language-support.md#vue-svelte-and-astro-components). `INSTANTIATES` records a class being constructed; a Java constructor reference (`Acc::new`) instantiates its class and references each declared constructor. Both belong to the default `calls` capture group. The findings relationships (`IMPLEMENTS_PATTERN`, `HAS_SMELL`, `HAS_VULNERABILITY`) are opt-in with the `findings` capture group.

### Deployment and configuration

The [deployment](../guide/deployment.md) capture group connects a manifest
owner to `Service` through `HAS_SERVICE` and to `Environment` through
`HAS_ENVIRONMENT`. An environment `DEPLOYS` services and owns `ConfigKey`
nodes through `HAS_CONFIG`. For example, `environment::infra::compose:default`
can deploy `service::infra::api` and define
`config::infra::compose:default::RATE_LIMIT`. Duplicate service names add
the environment to the identity, and the kind where two Kubernetes workloads
of one namespace share a name. Duplicate declarations add their origin and
line. A configuration node keeps `has_value`, kind, key and location only.

`BUILDS` goes from a service to its code project. The `via` property records
whether the match came from context, image or Dockerfile. `INJECTS.as_name`
is the variable a service sees, which may differ from a secret's key. The
variables of a pod's second and later containers carry `container` and
`image`. They reach the readers of that image's project, not the service's.
`DEFINES_ENV.project` identifies the consuming project on a link from the
definition to a shared `ENV` resource. Follow `READS_FROM` backwards to the
code, limiting readers to that project. In the absence of a build match a
key may link to readers in multiple projects by spelling alone.

`MAY_REACH` is directed. Its `via` identifies the source of the declaration.
A project whose manifests would take too many comparisons, about 550 pods that
can all reach each other, keeps its services and settings without these links.
The index run then logs a warning.
With `io` capture the network-to-endpoint `RESOLVES_TO` link records
`resolution` as `exact` for an unambiguous deployment host or `heuristic`
for a fallback. With `schema` capture, shared injection of one
`DATABASE_URL` declaration can produce `SAME_TABLE` with `via=deployment`.

### Tables and columns

The opt-in `schema` group gives every table an identity of the form
`table::<project>::<schema>.<name>`. The default schema is `public`. A column
appends its name, for example `table::api::public.users.email`. `HAS_TABLE`
and `HAS_COLUMN` carry ownership through scoped exports and project deletion.
`SAME_TABLE` links separate project identities. Follow it in either direction.

`DEFINES_TABLE` and `ALTERS_TABLE` connect source files to a surviving table.
Both carry a replay `step`. The latter also records `line`, `op`, the
affected `column` and the new name
`to_name` where applicable. Only head columns have nodes. The table records
its `source_kind` as `ddl`, `migration`, `orm` or `inferred`. `MAPS_TO`
records a model's physical fields and their declared types.

Each read or write records `language`, `via` (`sql` or `orm`), `line` and `col`.
An access to a missing column keeps its name on a table edge for
[migration checks](../guide/schema.md#review-a-migration). A single-value
write may carry a `bind_site` matching a database `FLOWS_TO` edge's `via`
in the same function. The query uses both to resolve a column sink.

### JVM build dependencies

With the `imports` group enabled, a project links to each declared JVM package by its `groupId:artifactId` name. A `DEPENDS_ON_EXTERNAL` edge records the configuration or scope in `group` and the requested version in `version_spec` when known.

| Manifest | What the index reads |
| --- | --- |
| Maven `pom.xml` | Project, profile and build plugin dependencies, including imported BOMs. Local parent POMs can supply properties and managed versions. A managed version alone creates no edge. |
| Gradle `build.gradle` and `build.gradle.kts` | Dependency blocks with literal coordinates, platforms, and library or bundle accessors from `gradle/libs.versions.toml`. Unused catalog entries create no edges. |
| sbt `build.sbt` | `libraryDependencies` entries and sequences using `%`, `%%` or `%%%`. Cross-built artifacts keep their declared names. |

The indexer reads repository files without running build scripts or downloading parents, plugins or transitive dependencies. When a version depends on a plugin or a remote BOM, the package can still appear without a version. A dependency declared in a profile can appear even when that profile is inactive.

### Edge-site properties

`CALLS`, `REFERENCES` and `INSTANTIATES` edges record *where* they were produced, not only that they exist, and `IMPORTS` edges record the statement that produced them (issue #1522):

| Edge types | Property | Meaning |
|---|---|---|
| PUBLISHES_TO, CONSUMES_FROM | `project: string`, `path: string`, `line: int`, `col: int`, `end_line: int`, `end_col: int`, `env: string?`, `parameter: int?` | One edge per source site. Its merge key includes the registration path and start position. `env` is a key name. `parameter` is the zero-based message argument of a resolved handler. |
| CALLS, REFERENCES, INSTANTIATES, IMPORTS | `line: int`, `col: int`, `end_line: int`, `end_col: int` | Span of the producing expression (the call, the referencing name, the constructor invocation) or of the import statement. Lines are 1-based, columns are 0-based UTF-8 byte offsets into the line, and the end is exclusive, matching node `start_line` / `start_col`. |
| CALLS, REFERENCES, INSTANTIATES | `arg_count: int?`, `kwarg_names: list[string]?` | Present when the site has an argument list: the number of arguments passed (positional plus keyword) and the keyword names in source order. A Python `*rest` or `**opts` unpacking is not counted: it passes an unknown number of arguments, and `star_args` / `star_kwargs` record it instead. A reference site (a bare function value) carries neither. |
| CALLS, REFERENCES, INSTANTIATES | `star_args: boolean?`, `star_kwargs: boolean?` | `true` when the Python argument list unpacks a sequence (`f(*rest)`) or a mapping (`f(**opts)`); absent otherwise (issue #2635). The arguments written beside a `*rest` are a lower bound on the positionals passed, which is how `cgr check` reads them. |
| IMPORTS | `alias: string?` | The name the statement binds in the importing scope: the `as` name when renamed, otherwise the imported symbol or module name. Wildcard imports and Go dot-imports bind no name and carry no alias. |
| IMPORTS | `imported_name: string?` | For symbol-level imports (`from x import y`, `import { y as z }`, `use a::b::y`, Java `import a.b.C`, `const { y } = require(...)`) the symbol's own name; `*` for wildcards; absent for whole-module imports. |
| CALLS, REFERENCES, INSTANTIATES | `resolution: string?` | How the edge was bound (issue #1526): `exact` (scope, import, type or signature), `overload` (one edge per same-named candidate), `heuristic` (name-only: trie suffix, wildcard import, package member, or a Python receiver typed only by its parameter's name, e.g. `payload` as `Payload`; a Rust glob `use` is `exact` when exactly one function it supplies is visible to the caller, judged by the function's `rust_visibility`: the path a `pub(crate)`, `pub(super)` or `pub(in ...)` restricts it to, `self` when private or a `macro_rules!` macro, which no glob of its module imports, absent when plain `pub`), `trace_confirmed` (a static edge a runtime trace observed), `dynamic` (a call only a trace saw). Absent on edges emitted before the label existed; they rank as `exact`. |
| CALLS, REFERENCES, INSTANTIATES | `candidates: int?` | Number of eligible definitions at the name lookup (issue #3165). Visibility, language and receiver rules can narrow this set. An absent count means the edge carries no such evidence. |
| CALLS, REFERENCES, INSTANTIATES | `heuristic_kind: string?` | `unique_name` for one eligible name match, `ranked` for a choice among several. Both retain `resolution: "heuristic"`. SQL `schema_fan_out` records the count on every matching routine. Other guesses can identify a wildcard import, an unimported declaration, receiver inference, dispatch, overload fallback or a build variant without claiming a count. |
| INHERITS, IMPLEMENTS (C#) | `resolution: string?` | `heuristic` when neither the class's namespace, an enclosing namespace, nor a `using` alias or namespace declares the base, and it was bound by a project-wide name match instead (issue #2534). Absent when scope resolved it. |
| IMPLEMENTS, OVERRIDES (Go) | `resolution: string?` | `heuristic` when a type was matched to an interface by method names and parameter counts alone, where the go/types frontend did not analyse both (issue #2483), on the IMPLEMENTS edge and on each OVERRIDES edge the pair implies. Absent for a pair go/types proved. A `CALLS` edge from a call through the interface to such an implementation is `heuristic` too, and `cgr rename` asks for `allow_heuristic` before rewriting a declaration reached only through these edges. |
| CALLS, INSTANTIATES | `via_param: string?` | Present when the source runs a callable it was handed (issue #2459): the parameter it invokes it through. `apply(double, 3)` in `main.py` with `f(y)` in `apply` yields `apply -[:CALLS {via_param: "f"}]-> double` located at `f(y)`, one edge per invocation, in `apply`'s own file. The text at that site is the parameter, not the callee's name; where `double` is named is the passing scope's `REFERENCES` edge. |
| CALLS | `via: string?`, `requested_as: string?` | `via: "fixture"` marks a call pytest makes: a test or a fixture requests the fixture through a parameter, a `usefixtures` mark or `autouse`. `requested_as` is the name it is requested by, which `name=` in the decorator or an import can make another than the function's own. No source line writes such a call, so the edge has no `line` or `col`. |
| CALLS (`dynamic` only) | `dispatch_literal: boolean?`, `unlocatable: boolean?` | `dispatch_literal: true` with `line`/`col` pointing at the `getattr(obj, "name")` argument or the registry-key literal the call went through; `unlocatable: true` when the caller's own body (nested definitions excluded) holds no such literal, or more than one, since two candidates cannot be told apart statically. |
| CALLS, REFERENCES, INSTANTIATES | `spread_args: boolean?` | `true` when a TypeScript, JavaScript, PHP or Go call passes a number of values its written arguments do not show: `f(...xs)`, `f(...$xs)`, `f(xs...)`, a Go call whose lone argument is itself a call (`f(pair())` passes every result of `pair`), or a tagged template, which passes its strings array and one value per substitution. `arg_count` keeps what is written; absent otherwise (issue #2517). `cgr check` gives such a site no definite arity verdict. |
| CALLS, REFERENCES, INSTANTIATES | `call_qualifier: string?` | What a Rust or C# call is written through: the last name of a Rust path (`S` in `S::m(s, 1)`, `Self`, `<S as Trait>`) or of a C# member call's left side when that name binds no local, parameter, field or property at the call (`Util` in `Util.Ext(s, 1)`), and `""` when the left side is a value (every Rust `s.m(1)`; C# `s.Ext(1)` for a parameter `s`, `"x".Ext(1)`, `this.Ext(1)`, `s?.Ext(1)`). Absent for a bare call and in other languages (issue #2517). `cgr check` reads it to count a Rust `self` or C# extension receiver only where the call passes it. |

A column counts bytes, not characters, so on a line with non-ASCII text before the site (an accented or Cyrillic string, a CJK comment, an emoji) it is larger than the column an editor or a Python `str` index uses. `cgr graph callers`, `callees` and `importers`, and the MCP `callers`, `callees` and `importers` tools, also return each column in characters (Unicode code points): `col_char` next to `col` and `end_col_char` next to `end_col` (issue #3162). They are worked out when the answer is read, from the file in the checkout the project was indexed from, as the indexer read it (a source declaring another encoding, a UTF-16 one and a notebook are first turned into the UTF-8 text it parsed), and are left out of a row when that file cannot be read there, when it is a Java source of a Lombok build (which the indexer may have parsed from its delombok expansion, whose columns are not the file's), or when the byte offset does not fall on a character of the line. The graph stores only the byte columns, which `cgr rename` and the other edits use.

A function running a callable it was handed is the exception among the interprocedural callable-parameter flow edges listed below (issue #2459): its `CALLS` (or `INSTANTIATES`, for a class) to that callable is located at each invocation of the parameter in its own body and names the parameter in `via_param`. The rest of that flow, a function's edge to a nested closure it returns and a scope's edge to the closure a factory-alias call (`run = make(); run(cb)`) runs, has no syntactic site.

`DEPENDS_ON_EXTERNAL` edges carry what the manifest declares: `version_spec: string?`, as written, and `group: string?`, the extra, the dependency group or the Cargo target (`cfg(unix)`) that names the package. The group joins the `MERGE` key too, so a package required for everyone and again in a group has one edge for each.

Sites are stored as **one edge per site**: a function that calls `g` twice has two `CALLS` edges to `g`, one per call expression, and `from x import a, b` yields two `IMPORTS` edges to `x` (same statement span, different `alias`). The site properties join the write-time `MERGE` key (`line`, `col`; plus `alias` for `IMPORTS`), the same mechanism that keeps parallel `FLOWS_TO` edges apart, so re-indexing is idempotent. A query that wants callers rather than call sites should `DISTINCT` on the endpoint; a query that wants the sites reads `r.line`.

Edges emitted without a syntactic site (and trace-written edges without a dispatch literal, those marked `unlocatable`) carry none of these properties. A pair's site-less rows share one site-less edge, kept beside the pair's located edges and never written onto them (issue #2879). They come from macro uses in the pure libclang mode (`CPP_FRONTEND=libclang`), macro-to-macro definition-body references, Roslyn-only facts, inferred C# namespace imports, interprocedural callable-parameter flow edges, and edges written back by dynamic tracing. For a Go grouped `import ( ... )` block the site is the individual spec line, which is the unit an import rewrite edits. `cgr diff-index` treats these properties as location, not structure: a line shift never reports as a changed relationship.

`CALLS` edges are otherwise created by static analysis with no further properties. [Dynamic call tracing](../guide/dynamic-tracing.md) decorates them with runtime provenance (`dynamic`, `dynamic_call_count`, `dynamic_workloads`, `dynamic_workload_count`, `dynamic_receiver_types`) and creates runtime-only edges flagged `static_missed: true` when no matching static edge existed in the graph at ingest time. Dynamic dispatch, reflection, and registries are the common causes. Ingest also upgrades every observed static edge's `resolution` to `trace_confirmed` in place (on each of its sites) and tags the runtime-only edges `dynamic`; `cgr dead-code --min-resolution` and the `callers`/`callees` tools read the label. An incremental sync that re-parses an endpoint keeps these edges, re-applied by qualified name, and sets `dynamic_stale: true` on the ones whose caller or callee definition changed since the trace was ingested.

### Document links

`LINKS_TO` is a relative link in a Markdown document to a file of the repository: an inline `[text](path)`, or a reference-style `[text][label]` resolved through its `[label]: path` definition. It belongs to the `imports` capture group, and is written once per link, carrying where the link is, its `text` and its `anchor`: a document that links one file twice has two edges to it (issue #2458).

- **Source**: the innermost `Section` the link sits in, which is the last heading at or before the link's line. A link above the document's first heading starts at the document's `Module`.
- **Target**: when the link carries a fragment (`guide.md#setup`, or `#usage` for a heading of the same document) and the linked file is a Markdown document with a heading whose anchor matches it, that heading's `Section`. Otherwise the linked `File`: a fragment that names no heading, and any fragment into a file that is not Markdown (`core.py#L1`), keeps the `File` as the target, with the fragment in `anchor`.

| Property | Meaning |
|---|---|
| `line: int`, `col: int`, `end_line: int`, `end_col: int` | Span of the link as written, from its opening `[` to its closing bracket or parenthesis, with the edge-site conventions above. `line` and `col` are the write-time `MERGE` key. |
| `text: string` | The link text, whitespace collapsed; `""` for `[](x.md)`. |
| `anchor: string?` | The fragment as written, without the `#`. Absent when the link has none. |

Anchors match the way GitHub renders them, from the heading's rendered text: a link or image contributes only its text or alt text, an autolink its address, inline code its content, and emphasis markers and HTML tags nothing. That text is lower-cased, every character except letters, digits, `-`, `_` and spaces is dropped, each space becomes `-`, and a repeated heading is numbered `-1`, `-2`, ... in document order. The fragment is percent-decoded and lower-cased before it is compared.

A link produces no edge when it is external (a URL with a scheme such as `https:` or `mailto:`, or a scheme-relative `//host/path`), when it is a bare `#`, when its path resolves outside the repository or to a directory, or when its path names nothing in the repository. Images (`![alt](src)`) are not links. A file that exists but is not indexed (ignored or excluded) has no `File` node, so a link to it is not written either.

A link whose path names nothing in the repository is broken, and the document's `Module` lists it in `broken_links` (`list[string]`): the path part as written (percent escapes kept, fragment dropped), once, in source order, and `[]` when every link resolves. Each sync logs one INFO line counting the broken links in the documents it parsed. An incremental sync keeps both in step with a clean index: a document is re-parsed when a file it links to is deleted, when a document it links into by anchor is re-parsed, and when a file one of its broken links names is created.

```cypher
// Documents that link to a file, from any of their sections
MATCH (m:Module)-[:CONTAINS_SECTION*0..]->()-[:LINKS_TO]->(f:File {path: $path})
RETURN DISTINCT m.path
// Sections that link to a heading, and from where
MATCH (s:Section)-[r:LINKS_TO]->(t:Section {qualified_name: $qn})
RETURN s.qualified_name, s.path, r.line, r.text
// Anchors into Markdown documents that name no heading
MATCH (src)-[r:LINKS_TO]->(f:File)
WHERE r.anchor IS NOT NULL AND f.extension IN ['.md', '.markdown']
RETURN src.qualified_name, r.line, r.anchor, f.path
// Documents with broken links
MATCH (m:Module) WHERE size(m.broken_links) > 0
RETURN m.path, m.broken_links
```

### Type facts on definitions

`return_type` and `param_types` (issue #1527) hold a definition's annotations
as written in the source. `return_type` is absent when the definition has no
return annotation, so "unknown" and "annotated as `None`" stay
distinguishable. `param_types` is parallel to the declared parameters in
source order, one entry per parameter and `""` for an unannotated one; it is
absent, not empty, for languages the extractor does not read (Python,
TypeScript/JavaScript, Go, Java, Rust, C# and, return type only, C/C++ are
read). Receivers (`self`, `&self`) count as a parameter with `""`.

`positional_params` lists a Python definition's positional parameter names
as CPython counts them, receiver included (issue #227). TypeScript,
JavaScript, Go, Rust, PHP, Java and C# definitions list every parameter a
call fills, marked with the optionality the signature declares (issue
#2517): `pad?` may be left out, `...rest` takes any number of trailing
arguments, and `self` (Rust) or `this s` (a C# extension method) is a
receiver one call form passes and another does not. The property is absent,
never empty, for every other language and for a bodiless TypeScript
signature, which reads as "kinds unknown". `cgr check` compares the lists to
report [signature changes](structural-delta.md#signatures-outside-python).

The names an annotation mentions are resolved after every file is parsed:
through the module's imports first, then the module and its enclosing
modules, then a unique project type of that name (two equally near
candidates stay unresolved rather than guessed). The parts of a C# `partial`
type split across files count as one candidate, as near as its nearest part,
and its edge goes to every part, so no choice of part goes stale
when a sync adds or drops one. Each resolved name yields
one `RETURNS` (return annotation) or `ACCEPTS` (any parameter annotation)
edge to the Class / Interface / Enum / Type / Union node. Builtins and
third-party types produce no edge.

Call resolution reads a Python annotation through `Annotated[T, ...]`
(PEP 593) to `T`, quoted or not, so `t: Annotated[Router, Depends(get)]`
types `t` as `Router` (issue #2873). A call written in a function's own
annotations (`Depends(get)`, `Doc("x")`) runs when the `def` runs. So it is
recorded on the scope that runs the `def`: the module, or the outer function
for a nested `def`. It is never recorded on the function itself. A call in a
local variable's annotation never runs and is not recorded.

## Capture Groups

Which parts of the schema above an index writes is chosen per capture group. Every relationship type belongs to exactly one group; a node label a group owns is written only while at least one of that group's relationships is enabled, and a label no group owns is always written. A default index enables the groups marked ✓. The others are opt-in: until the repository is indexed with one of them, a query for its labels or relationships, such as `MATCH (f)-[:HAS_PARAMETER]->(p)`, returns nothing.

<!-- SECTION:capture_groups -->
| Group | Default | Node labels | Relationships | Description |
|-----|-------|-----------|-------------|-----------|
| `structure` | ✓ | - | CONTAINS_PACKAGE, CONTAINS_FOLDER, CONTAINS_FILE, CONTAINS_MODULE, CONTAINS_SECTION, DEFINES, DEFINES_METHOD | The containment tree from the project down to modules and document sections, and what each module, class or function defines. |
| `calls` | ✓ | - | CALLS, REFERENCES, INSTANTIATES | Call sites, functions and classes used as values, and class instantiations. |
| `types` | ✓ | - | IMPLEMENTS_MODULE, INHERITS, IMPLEMENTS, OVERRIDES, RETURNS, ACCEPTS | Inheritance, interface and module implementation, method overrides, and the project types a signature returns or accepts. |
| `imports` | ✓ | - | IMPORTS, EXPORTS, EXPORTS_MODULE, DEPENDS_ON_EXTERNAL, LINKS_TO | Imports and exports between modules, the project's external package dependencies, and document links to files. |
| `schema` | - | Table, Column | HAS_TABLE, DEFINES_TABLE, ALTERS_TABLE, HAS_COLUMN, MAPS_TO, READS_TABLE, WRITES_TABLE, READS_COLUMN, WRITES_COLUMN, SAME_TABLE | Database tables and columns, migrations, ORM mappings and the code that reads and writes them. |
| `deployment` | - | Service, Environment, ConfigKey | HAS_SERVICE, HAS_ENVIRONMENT, HAS_CONFIG, DEPLOYS, BUILDS, INJECTS, DEFINES_ENV, MAY_REACH | Deployment services, environments and configuration keys, with network paths and links to code that reads them. |
| `io` | - | Resource | PUBLISHES_TO, CONSUMES_FROM, READS_FROM, WRITES_TO, FLOWS_TO, EXPOSES, RESOLVES_TO | External resources code reads, writes or exposes (files, environment variables, network, databases, endpoints, message topics), value flow between them, and client calls resolved to the endpoints they reach. |
| `findings` | - | Pattern, CodeSmell, SecurityIssue | IMPLEMENTS_PATTERN, HAS_SMELL, HAS_VULNERABILITY | ast-grep findings on each module: design patterns, code smells and security issues. |
| `glosses` | - | Gloss | ANNOTATES, MENTIONS | Notes agents write about definitions with the annotate MCP tool, rather than anything parsed from source. |
| `parameters` | - | Parameter | HAS_PARAMETER, OF_TYPE | One node per declared parameter of a function or method, and the OF_TYPE edge from a parameter or field to the project type its annotation names. |
| `fields` | - | Field | HAS_FIELD | One node per field of a class, interface, enum, type or union. A field's OF_TYPE edge belongs to parameters, so field types need both. |
| `enum_variants` | - | EnumVariant | HAS_VARIANT | One node per enum member, with its position and value. |
| `constants` | - | Constant | DEFINES_CONSTANT | One node per constant declared by a module or type, with its declared type and value. A constant's OF_TYPE edge belongs to parameters, so constant types need both. |
<!-- /SECTION:capture_groups -->

### Choosing Groups

Every indexing run reads the selection from the `CGR_CAPTURE` environment variable, whose tokens are separated by commas, semicolons or spaces. `cgr start --update-graph` and `cgr index` also take `--capture`, repeatable and comma-separated (`--capture none,structure`), applied after `CGR_CAPTURE`. Tokens apply left to right, starting from the default groups:

| Token | Effect |
|-------|--------|
| `GROUP`, `+GROUP` | Add the group. |
| `-GROUP` | Drop the group. |
| `TYPE`, `+TYPE` | Add one relationship type, such as `+HAS_PARAMETER`. |
| `-TYPE` | Drop one relationship type, such as `-OVERRIDES`. |
| `all` | Enable every group. |
| `none` | Disable every group, so the tokens after it build the selection from nothing. |

Names are case-insensitive. A name that is both a group and a relationship type is read as the group, so `-calls` and `-CALLS` both drop `CALLS`, `REFERENCES` and `INSTANTIATES`. Node labels are not tokens: `+Parameter` is not recognised, while the group `parameters` is. A bare group is added to what is already enabled, so naming a default group changes nothing and logs a warning saying so; put `none` first to capture only that group. A `--capture` token that names neither a group nor a relationship type is a usage error, and the command stops before indexing anything. In `CGR_CAPTURE`, which long-running servers also read, such a token is skipped with the warning `Ignoring unknown capture token`, and the rest of the selection still applies.

```bash
# The defaults plus Parameter and Field nodes
cgr start --repo-path . --update-graph --capture parameters --capture fields
# Every group
cgr index --repo-path . -o ./index-out --capture all
# Only the containment tree and definitions
CGR_CAPTURE=none,structure cgr start --repo-path . --update-graph
# The defaults without OVERRIDES edges
cgr start --repo-path . --update-graph --capture -OVERRIDES
```

![cgr start --update-graph --capture parameters --capture fields on pallets/itsdangerous, then cgr stats listing the new Parameter and Field nodes and HAS_PARAMETER, HAS_FIELD and OF_TYPE relationships](../assets/demos/graph-schema-capture.gif)

![CGR_CAPTURE=none,structure cgr start --update-graph on pallets/itsdangerous, then cgr stats showing only the containment tree and DEFINES relationships](../assets/demos/graph-schema-capture-structure.gif)

*Recorded on pallets/itsdangerous.*

The selection is part of the parser fingerprint, so enabling a group on an indexed project needs no `--clean`: the next `--update-graph` re-parses the project once and writes the group's nodes and relationships (see [Document Support](language-support.md#document-support-document-tier)).

### Constants

Use `--capture constants` to add a `Constant` for each named declaration below. Add `--capture parameters` for `OF_TYPE` links to project types. For example, the following query lists the stored names and initializers.

```cypher
MATCH (owner)-[:DEFINES_CONSTANT]->(c:Constant)
RETURN owner.qualified_name, c.name, c.type_name, c.value, c.docstring
ORDER BY c.qualified_name
```

| Language | Declarations captured |
|---|---|
| Python | Module-level uppercase names and bindings annotated with `Final`. |
| Go | Package `const`, including grouped declarations. Blank names are skipped. |
| Rust | Module `const` and immutable `static`, including inside inline modules. |
| JavaScript, TypeScript, TSX | Top-level `const`, including exports and destructured names. |
| Java | `static final` fields and implicit interface constants. |
| C# | `const` fields. |
| Dart | Top-level `const`, `static const` and `static final` fields. |
| PHP | File and class-like `const` declarations. |
| C, C++ | Simple file-scope `const` and `constexpr` bindings, plus static C++ members. Pointer declarators are excluded. |
| Scala | Simple `final val` bindings at file scope or in singleton objects. |
| Julia | File-scope `const` assignments to a single name. |
| Lua | File-scope locals marked `<const>`. |

The graph records the initializer as written, without evaluating it. Values longer than 200 characters are omitted. A destructured name has no individual initializer. In a Go group, a declaration with an omitted initializer keeps the preceding explicit type and has no stored value. Each named constant receives the group comment and any documentation on its own declaration.

A class constant can also appear as a `Field` when you enable `fields`. The two nodes share a qualified name. Match by label to select the one you need.

## Resource Kinds

A `Resource` node stands for something outside the code that code reads,
writes, exposes or calls. Its `kind` is one of:

| Kind | Stands for |
|------|------------|
| FILE | A file path an I/O call names |
| NETWORK | A URL or host a client call reaches |
| DATABASE | A database, table or query target |
| STDIN | Standard input |
| STDOUT | Standard output |
| STDERR | Standard error |
| ENV | An environment variable |
| SOCKET | A socket address |
| PROCESS | A command run as a subprocess |
| ENDPOINT | A route a handler exposes (`GET /users/{id}`), reached from a NETWORK resource through `RESOLVES_TO`. Its `project` property names the project that serves it, which scopes its qualified name and endpoint lookups. |
| CONTRACT | A codegen contract operation shared by client stubs and server implementations |
| RPC | An RPC method a handler exposes; callers join it directly |
| DISPATCH | A string-keyed dispatch target (a queue name, a command key); callers join it directly, or through `RESOLVES_TO` from a `key/deployment` variant of the key |
| TOPIC | A broker and destination shared across projects. The qualified name is `resource::TOPIC::<broker>::<name>`. |

`PUBLISHES_TO` and `CONSUMES_FROM` join a module, function or method to a
TOPIC. The broker is part of its identity across projects. A queue
`RESOLVES_TO` the source topic it is bound to. A dynamic topic can also
resolve to the ENV key read at the site. Dynamic names never join two
sites in a messaging report. The live index retains per-project binding
rules in `Project._topic_bindings` to relink when another project arrives.
See [Messaging](../guide/messaging.md).

`EXPOSES` joins a handler to the ENDPOINT, RPC or DISPATCH resource it
serves. `RESOLVES_TO` joins a client's NETWORK resource to the ENDPOINT its
literal URL matches, a client stub's RPC operation and a server's ENDPOINT
to the CONTRACT they implement, and a `key/deployment` DISPATCH variant to
its head key.

PHP routes are part of the `io` capture group. For example, a Laravel
`Route::get('articles/{slug}', [ArticleController::class, 'show'])` in
`routes/api.php` exposes `GET /api/articles/{slug}` from the controller's
`show` method. The indexer assumes Laravel's conventional `/api` mount,
combines literal group prefixes and expands unfiltered `resource` and
`apiResource` calls for regular plurals such as `photos`. It also reads
Symfony `#[Route]` attributes on classes and methods, and registrations
on locally created Slim, Lumen and Mezzio apps. Inline handlers use the
closure or its module. Dynamic paths and unresolved controllers are skipped.

## I/O and Data-Flow Edges

The `io` capture group (opt-in; excluded from the default capture set) adds the relationships that model how code touches external resources and how values move between them: the three below, and `EXPOSES` and `RESOLVES_TO` from [Resource Kinds](#resource-kinds).

`READS_FROM` and `WRITES_TO` connect a callable to a `Resource` it reads from or writes to (for example `os.getenv("K")` reads the `ENV` resource, `print(x)` writes the `STDOUT` resource).

For example, a JavaScript `fetch("http://server:8000/items", {method: "POST"})`
writes to a NETWORK resource. Its `RESOLVES_TO` edge points to the
`POST /items` ENDPOINT that a FastAPI `@app.post("/items")` handler exposes.
An RPC client and a Go Connect handler instead meet on the RPC operation.

`FLOWS_TO` records value flow, turning provenance questions into graph reachability. It is emitted in four shapes, distinguished by a `kind` edge property:

- **resource → resource** (`kind = resource`): a value read from one resource reaches a write to another within a function body, e.g. `x = os.getenv("K"); print(x)` yields `Resource(ENV::K) -FLOWS_TO-> Resource(STDOUT)`.
- **caller → callee** (`kind = arg`): a tainted local value is passed as an argument to a first-party callee. A `via` edge property names the conduit as `arg:<index>` or `kw:<name>`.
- **callee → caller** (`kind = return`, `via = return`): a callee whose return value is tainted flows that value back to its caller. The edge terminates at the calling function, not at the assignment that received the value.
- **handler → resource** (`kind = request`) records where an explicit FastAPI body parameter flows. Its name appears in `via`, `method` holds the verb of the request it is sent on in, if any, and `sends_body` tells whether that request's body carries it. On the sending side `via = body:POST` identifies a value in a POST body and `sends_body` on `WRITES_TO` marks a call with a payload. See the [two-project example](data-flow-edges.md#following-an-http-request-body).

Taint is propagated through plain `x = y` assignments. `FLOWS_TO` is intentionally conservative in this phase: flow inside a body is tracked by an intra-procedural walk, return taint composes transitively across functions and files, and argument hand-off is one level.

See [I/O and Data-Flow Edges](data-flow-edges.md) for the detailed reference: the taint model, propagation and kill rules, the `kind`/`via` edge properties, scope attribution, and example queries.

## Module Documentation

Every `Module` node carries the documentation for the file as a whole in its
optional `docstring` property, in whatever form the language uses.

The grammars do not distinguish a documentation comment from an ordinary one
-- tree-sitter reports Rust's `//!` and a throwaway `// note` both as
`line_comment` -- so the marker prefix decides, not the node type.

| Language | Marker | Notes |
|----------|--------|-------|
| Python | `"""docstring"""` | A string literal as the first statement |
| Rust | `//!`, `/*!` | Inner docs only; `///` documents the next item, not the module |
| Go | `//` above `package` | No marker: a blank line before `package` makes it a licence header instead |
| Java, Scala | `/**`, `/*!`, `///` | Javadoc/Scaladoc |
| JavaScript, TypeScript, TSX | `/**`, `/*!` | JSDoc. `///` is TypeScript's `<reference/>` directive, not a doc |
| C, C++ | `/**`, `/*!`, `///` | Doxygen |
| C# | `///`, `/**`, `/*!` | XML documentation comments |
| Dart | `///`, `/**`, `/*!` | Library docs |
| PHP | `/**`, `/*!`, `///` | Follows the `<?php` tag |
| Lua | `---` | LuaDoc/LDoc; a plain `--` is an ordinary comment |
| SQL | none | No module-documentation convention, so nothing is extracted |

Consecutive line comments join into one block, and a blank line ends it. A
shebang before the comment is skipped, so a CLI entry point keeps its
documentation.

A comment that does not carry its language's marker is left alone: recording a
licence header or a `// TODO` as the file's documentation is a wrong answer
that reads like a right one. Three further kinds are excluded for the same
reason, even when they do carry the marker:

- **Directives** -- `//go:generate`, `//nolint:`, `// Code generated ... DO NOT
  EDIT.` -- are instructions to tooling. They are skipped rather than treated
  as the end of the comment, so a real doc beneath one is still found.
- **Separator rules** -- `--------`, `////////` -- are decoration, not prose.
- **TypeScript's `/// <reference />`** is machine input, so `///` is not a doc
  marker in JavaScript, TypeScript or TSX; `/**` is.

## Definition Documentation

`Class`, `Function`, `Method`, `Interface`, `Enum`, `Type` and `Union` carry
the documentation of that one definition in the same optional `docstring`
property. Python's is the string literal that opens the body; every other
language's is the doc comment immediately above the declaration -- or above
the statement that wraps it: an `export`, a Go `type`, a `const f = () =>`
assignment, a `module.exports.f = function` assignment. A comment that trails
the previous line (`int a; ///< the a field`) is that line's remark, never the
next declaration's documentation.

The markers are the ones in the module table with one exception: Rust
documents a definition with the **outer** forms, `///` and `/**`, while `//!`
and `/*!` describe the enclosing module and are never attached to an item. Go
has no marker at either level, so `//` directly above a declaration is its doc.

Whether a comment belongs to the file or to the declaration beneath it is one
decision, made once, from the blank line: a doc comment touching a declaration
is that declaration's, a detached one is the file's. So `/** Class docs */`
directly above `class C {}` lands on the `Class` node and not on the `Module`,
and the same comment separated by a blank line does the reverse. Rust is the one
language where a detached `///` belongs to neither -- it documents nothing, and
`rustc` warns on it.

An attribute between the comment and its declaration does not detach it
(`/// doc` / `#[derive(Debug)]` / `struct S`). In the other languages an
annotation is part of the declaration node itself, so the comment is already
adjacent and no skipping is needed.

The exclusions are the module table's -- separator rules, directives, ordinary
comments without the marker -- for the same reason: an `// ordinary note`
recorded as a function's documentation is a wrong answer that reads like a
right one.

## Nested Definitions

A function or class defined inside another function or method (a closure or a function-local class) is attached by `DEFINES` to its **enclosing scope**, not flattened onto the Module. So `DEFINES` can originate from a `Function` or `Method` as well as a `Module`. A top-level function or class is still defined by its `Module`.

A C++ class, struct, union or enum written in a function body is also named under that function: `struct Checker` in `parse()` is `<module>.parse.Checker`, so two functions' local `Checker`s stay apart. An unnamed one that has member functions (a functor such as `struct { void operator()(int); } enter_state;`) is named by its position, `<module>.parse.anonymous_<row>_<col>` (0-based), and an unnamed one without member functions gets no node. A local type in an out-of-line method (`int Widget::run() { ... }`) is named from what the file writes, `<module>.<namespaces>.Widget.run.<Name>`, and is still defined by the `Widget.run` method node. Its member functions are `Method` nodes that own their calls. A call on an object of a C++ class type, local or not (`enter_state(n)`, `Cmp{}(a, b)`, or `Cmp{}` handed to `std::sort` the way a function pointer is), links to that type's `operator_call` method.

A JavaScript or TypeScript named function expression whose value is not stored under that same name (a callback argument such as `app.use(function createError (req, res, next) {...})`, a return value, `var g = function f () {}`) carries `is_body_scoped_name: true`. Its name is in scope inside its own body only, so a bare call by that name resolves to it from there (recursion). Anywhere else the name reaches it only as one `@line` variant of a same-named definition that does bind the name (see Qualified Name Uniqueness below).

Methods of classes defined inside function bodies are captured only when `CGR_CAPTURE_LOCAL_DEFINITIONS` is enabled, which is the default (see [Configuration](../getting-started/configuration.md)); function-local *classes* are always captured, and setting the flag to `false` skips their methods.

## Qualified Name Uniqueness

`qualified_name` uniquely identifies each `Function`, `Method`, and `Class` node. When the same qualified name is defined more than once in a module, every definition is kept as a distinct node. This happens with the `if has_x(): ... else: ...` import-fallback idiom, a `Protocol`'s `typing.overload` stubs (which have no implementation), and `try/except ImportError` fallbacks. Overload declarations that have an implementation are not definitions of their own: Python's `@typing.overload` stubs and TypeScript's overload signatures fold into the implementation, which keeps the plain name, and a TypeScript set without one (`declare function` in a `.d.ts`) is a single node at its first signature.

A Scala singleton `object` has a `Class` node with `kind` set to `object`. When a class or trait shares its name and scope, the companion uses the JVM suffix `$`. For example, `Circle.unit()` calls `Circle$.unit` and `Circle(2)` instantiates `Circle`. A declared `Circle$.apply` also receives a call from `Circle(2)`. Explicit `new Circle(2)` bypasses the factory. A standalone object keeps its plain qualified name.

The first definition keeps the plain dotted qualified name; each later definition is suffixed with `@<start_line>` (for example `pkg.module.store_embedding@161`) so both survive instead of one overwriting the other. The `name` property stays the plain name on every variant. Source order decides across labels too: a Python `class Tool` followed by a same-named `def Tool` in an `if` block (a docs or `TYPE_CHECKING` shim) keeps `m.Tool` for the class, and the `def` becomes `m.Tool@<line>`.

A `CALLS` edge to a name that has more than one definition can link to several variants. For C++ and Scala overloads, the argument count narrows the candidates when it is known. A parameter with a default can be omitted and a variadic parameter accepts extra arguments. A spread or a call that fits no known signature keeps all candidates. When a Python name has both a class and a function variant, a call such as `Tool()` records `INSTANTIATES` to each class variant and `CALLS` to each function variant, and a method call on the result (`Tool().run()`) resolves through the class. A bare decorator `@Tool` runs `Tool(func)` and binds the same way: the module `INSTANTIATES` a class decorator (and `CALLS` its `__init__`), whether or not a same-named function shares its name.

A JavaScript or TypeScript function written as an object literal's property value (`{retry: {delay: () => 0}}`, `{delay: function () {}}`, `{delay () {}}`) is named by its key under the enclosing scope, without the object's path, and carries `is_object_member: true`. Only its object reaches it (`options.retry.delay()`), so a bare call such as `delay(5)` never links to it by name, and a bare call to a real `delay` does not fan out onto such a variant. A binding imported from a module that exports the object (`const { delay } = require('./opts')`) still resolves to it. When the object is bound to a name (`const api = { fetchUser() {} }`, or `export default { ... }`), the function also carries `object_binding`, that binding's qualified name (`<module>.api`), and a call through the binding resolves to it exactly: `api.fetchUser()` in the same module or function, or through a named, namespace, default or CommonJS import of `api`.

In PHP, JavaScript, TypeScript, Go, Rust and C/C++ a call written with no receiver never links to a method by name match alone. There a method is reached only through a receiver (`$this->`, `this.`, a value). The one exception is C/C++, where a member of the method's own class or of a subclass can call it bare. So `count($xs)`, `parseInt(s)` and `max(a, b)` get no edge to a project class that happens to define `count`, `parseInt` or `max`; they are builtins or external. A C/C++ member's bare call to a base class's method resolves through the class's bases, and the edge is `exact`.

`Module` nodes are also identified by `qualified_name` (`File` and `Folder` nodes are keyed by `absolute_path` instead, so they stay per-checkout), but without the `@<start_line>` suffix mechanism: bodied modules that share one qualified name (for example mutually-exclusive `#[cfg]` twin `mod` blocks in one Rust file) merge into a single `Module` node whose location properties come from the last definition ingested. A bodied `mod` that shares its qualified name with another file's module (a `#[cfg]` twin of `mod b;` and `b.rs`) only merges into that file's node and leaves its location properties alone. This is an accepted representational merge: call resolution is unaffected, because each twin's functions bind through their own module body's imports rather than a merged import map.

## Macros

Macro definitions map onto the existing `Function` label rather than a dedicated node type, since macros are a cross-language concept (C and C++ `#define`, Rust `macro_rules!`). Macro Function nodes carry `is_macro: true`, macro invocations resolve to their definitions and emit `CALLS` edges, and dead-code analysis treats macros like any function.

Language notes:

- **Rust**: macros and functions live in separate namespaces, so a macro invocation (`write!`) never binds a same-named `fn` and a function call never binds a same-named macro. `#[macro_export]` sets `is_exported` (macros take no `pub`). A trait's methods take no `pub` either: a `pub trait`'s required and default methods are exported, and a `pub(crate)` or private trait's are not.
- **C/C++** (macro semantics, shared by the libclang-backed modes): compiler builtins, system-header macros, and empty-bodied object-like macros (include guards, feature flags) are not nodes. A macro use inside a function body emits `CALLS` from that function; a use outside any function attributes to the `Module`. A macro whose definition body references another macro emits a macro-to-macro `CALLS` edge, since nested expansions are never reported as individual uses.
- **C/C++ hybrid mode** (the default: `CPP_FRONTEND=hybrid`; `libclang` forces the pure libclang frontend and `treesitter` disables libclang entirely; the libclang bindings ship in the `cpp` extra, `pip install "code-graph-rag[cpp]"`): tree-sitter remains the backbone (every file gets its tree-sitter definitions and calls; nothing is skipped) and libclang layers on only macro `Function` nodes and `#include` `IMPORTS` edges, whose qualified names are identical between the two schemes. Macro uses are attributed to the tightest enclosing tree-sitter definition span after the definition pass, so macro `CALLS` edges join the qualified-name scheme the rest of the graph uses. Each macro-use `CALLS` edge and `#include` `IMPORTS` edge carries the same site as the edge tree-sitter emits for that construct (the macro name's span; the directive's line, `#` column, `alias` and `imported_name`), so where both passes see a function-like macro call or an include, the two `MERGE` into one located edge (issue #2944). An object-like macro use is a bare identifier to tree-sitter, so its libclang edge is its only one.
- **C#**: a namespace that mirrors the file's directory is not repeated in the qualified name: `src/Serilog/Capturing/PropertyBinder.cs` under `namespace Serilog.Capturing` is `proj.src.Serilog.Capturing.PropertyBinder.PropertyBinder`, not `…PropertyBinder.Serilog.Capturing.PropertyBinder`. A namespace the directory does not spell stays in the qualified name, so two same-named types in one file remain distinct. The declared namespace is always on the type node as `namespace`, and `resolve` finds a type by `<namespace>.<name>` through it.
- **C# hybrid mode** uses Roslyn to classify base types, select overloads and extension methods, group partial declarations, and link LINQ query operators to project methods. Set `CSHARP_FRONTEND=hybrid` or `roslyn` to enable it. The default is `treesitter`. With `auto`, the tool runs when `dotnet` is available. Review the [security model](security.md#repository-parsing-and-toolchains) before enabling build tools.
    - `FLOWS_TO` follows values that LINQ selectors and switch arms return. For example, `from x in items where x == secret select x` carries values from `items`. Reading `secret` in the filter alone adds no flow. A helper can also write a resource it reads into a specific `out` or `ref` parameter.
    - Roslyn adds inherited `IMPLEMENTS` relationships and matches `OVERRIDES` to individual interface methods, including methods inherited from a parent class. Each project has a 15-second budget for these searches. Missing compiler facts leave the normal syntax-based lookup in place.
    - A source generator can add methods to a partial type in the repository. Each generated `Method` has `generated=true`, `generator=roslyn` and the owner’s source path. It has no editable source span. Calls target the selected overload. When the source already declares a partial method, its declaration remains the target.
- **Java** (default `JAVA_FRONTEND=heuristic`): a call to same-arity overloads is bound by the argument types the parser can see: literals, declared and cast types, and widening up the project's own classes and interfaces or common JDK collection, map and reflection types. Overloads a class inherits compete with the ones it declares. When the argument types cannot tell candidates apart, each tied overload gets a `CALLS` edge labelled `overload` instead of the first declaration getting one labelled `exact`. The same happens when a candidate the parser cannot rule out could beat the pick: a type-variable parameter, or a JDK supertype outside that table (an `IOException` argument beside `f(Throwable)` and `f(Object)`).

## Language-Specific AST Mappings

The function- and class-defining AST node types captured per language (auto-generated from the language specs):

<!-- SECTION:language_mappings -->
- **C**: `enum_specifier`, `function_definition`, `struct_specifier`, `union_specifier`
- **C#**: `class_declaration`, `constructor_declaration`, `conversion_operator_declaration`, `destructor_declaration`, `enum_declaration`, `indexer_declaration`, `interface_declaration`, `local_function_statement`, `method_declaration`, `operator_declaration`, `property_declaration`, `record_declaration`, `struct_declaration`
- **C++**: `class_specifier`, `declaration`, `enum_specifier`, `field_declaration`, `function_definition`, `lambda_expression`, `struct_specifier`, `template_declaration`, `union_specifier`
- **Dart**: `class_definition`, `constant_constructor_signature`, `constructor_signature`, `enum_declaration`, `extension_declaration`, `extension_type_declaration`, `factory_constructor_signature`, `function_signature`, `getter_signature`, `mixin_declaration`, `operator_signature`, `setter_signature`
- **Go**: `function_declaration`, `method_declaration`, `type_alias`, `type_spec`
- **Java**: `annotation_type_declaration`, `class_declaration`, `compact_constructor_declaration`, `constructor_declaration`, `enum_declaration`, `interface_declaration`, `method_declaration`, `record_declaration`
- **JavaScript**: `arrow_function`, `class`, `class_declaration`, `function_declaration`, `function_expression`, `generator_function`, `generator_function_declaration`, `method_definition`
- **Julia**: `abstract_definition`, `arrow_function_expression`, `assignment`, `function_definition`, `macro_definition`, `primitive_definition`, `struct_definition`
- **Lean 4**: `axiom`, `class_inductive`, `constant`, `definition`, `inductive`, `opaque`, `structure`
- **Lua**: `function_declaration`, `function_definition`
- **PHP**: `anonymous_class`, `anonymous_function`, `arrow_function`, `class_declaration`, `enum_declaration`, `function_definition`, `interface_declaration`, `method_declaration`, `trait_declaration`
- **Python**: `class_definition`, `function_definition`
- **Rust**: `closure_expression`, `enum_item`, `function_item`, `function_signature_item`, `impl_item`, `macro_definition`, `struct_item`, `trait_item`, `type_item`, `union_item`
- **TypeScript (TSX)**: `abstract_class_declaration`, `arrow_function`, `class`, `class_declaration`, `enum_declaration`, `function_declaration`, `function_expression`, `function_signature`, `generator_function`, `generator_function_declaration`, `interface_declaration`, `internal_module`, `method_definition`, `type_alias_declaration`
- **TypeScript**: `abstract_class_declaration`, `arrow_function`, `class`, `class_declaration`, `enum_declaration`, `function_declaration`, `function_expression`, `function_signature`, `generator_function`, `generator_function_declaration`, `interface_declaration`, `internal_module`, `method_definition`, `type_alias_declaration`
- **Scala**: `class_definition`, `function_declaration`, `function_definition`, `given_definition`, `object_definition`, `trait_definition`
- **SQL (PostgreSQL)**: `create_function`
- **SystemVerilog**: `class_constructor_declaration`, `class_declaration`, `function_declaration`, `interface_ansi_header`, `interface_declaration`, `interface_nonansi_header`, `module_ansi_header`, `module_declaration`, `module_nonansi_header`, `package_declaration`, `program_ansi_header`, `program_declaration`, `program_nonansi_header`, `task_declaration`
<!-- /SECTION:language_mappings -->
