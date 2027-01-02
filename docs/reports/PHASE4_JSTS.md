# Rust Rewrite, Phase 4: JavaScript and TypeScript

[RUST_REWRITE_PLAN.md](RUST_REWRITE_PLAN.md) names phase 4 in one line:
"The other languages, one release each: JS/TS, Python, Java, ... Families
move together (JS with TS, C with C++)." This document decides how the Rust
engine indexes JavaScript, TypeScript and TSX, the first family of phase 4:
where the line between JS/TS and the later phases runs, how TypeScript's
types are read, how module resolution moves, what
phase 3 taught and where it changes the plan, how the default moves and
JS/TS's Python code goes, the pull requests in order, and the numbers the
default has to meet.

It was written against `main` at `e29e852ad` (0.7.263, December 2026), after
phase 3's step 12 put Rust's module-name plan in production (#3973) and
while phase 3's last pull requests were in review (#3969 to #3977). Its
structure follows [PHASE3_GO.md](PHASE3_GO.md), and where this document is
silent, that one's rules hold.

## Where phase 4 starts

- **Phase 3.** Go runs on the Rust engine wherever a selection asks for it,
  in every CI cell (step 10, #3966), and the internals tests are rewritten
  (step 11, #3967, #3968). In review: the driver tests (#3969), the default
  move (#3970), the definition properties, rows and facts from Rust (#3971,
  #3972, #3974), pass 2 reading no Go file (#3975), and the faster sync
  (#3977). Phase 4 builds on all of them except #3970 and the deletion: its
  first engine step waits for #3975 and #3977 to land.
- **The crate.** `cgr-graph-rs` 0.1.46 on `main`: 48,865 lines of Rust. The
  engine (`src/engine/`) is 33,732 of them, and Go's part of it
  (`src/engine/go/`) 22,118: 16,041 in code files and 6,077 in test files,
  192 `#[test]`s. The grammars compiled in are the patched C and C++ forks,
  Go and Lean. No JS/TS grammar is compiled in.
- **The grammars on Python's side.** `treesitter-full` asks for
  `tree-sitter-javascript>=0.23.1` and `tree-sitter-typescript>=0.23.2`,
  floors rather than exact pins; `uv.lock` holds 0.25.0 and 0.23.2. Both
  releases exist on crates.io and depend only on `tree-sitter-language`
  (`tree-sitter` is a dev dependency), so neither needs a shim. The
  TypeScript crate holds both grammars, `LANGUAGE_TYPESCRIPT` and
  `LANGUAGE_TSX`, as the Python package does.
- **What the crate already does for JS/TS.**
  - The bridge's tree walks: `interface_fingerprint` has a JS/TS flavour
    (`InterfaceFlavor` in `src/trees/interface.rs`), the callable-parameter
    scan covers JS/TS, and `anchor_hash` and `ast_fingerprint` take any
    language.
  - The merge's module names cover JS/TS since phase 2: a `.d.ts` beside its
    implementation keeps its declaration extension (#1720), a same-stem file
    of another family keeps its extension (#2586), and the first file in
    walk order claims the bare name (#1569). Since #3973 every run that puts
    a language on Rust names its modules by that plan.
  - `merge.rs` already names the two TypeScript rules its fold lacks: a
    type-and-value twin, and a class and interface of one name whose parents
    append.
- **The selection.** `INDEX_ENGINE_DEFAULTS` holds `JS_TS_LANGUAGES`
  (`javascript`, `typescript`, `tsx`, `constants/ast_nodes.py`) as one
  family entry on Python. `_refuse_split_families` refuses a value that puts
  them on two engines, so a selection names all three:
  `javascript=rust,typescript=rust,tsx=rust`.
- **JS/TS on Python today**, measured on this commit:

  | Code | Lines | Functions | Role |
  |---|---:|---:|---|
  | `parsers/js_ts/` (eight modules) | 7,294 | 370 | Type inference (`type_inference.py`, 2,071), CommonJS export tables (`commonjs_exports.py`, 1,850), syntax helpers (`utils.py`, 1,045), the definition ingest (`ingest.py`, 878), ES and CommonJS module systems (`module_system.py`, 648), workspace packages and `exports` maps (`module_paths.py`, 374), re-export following (`reexports.py`, 237), overload folding (`overloads.py`, 180) |
  | `parsers/handlers/js_ts.py` | 132 | 9 | Decorators, nested names, class-method tests |
  | JS/TS's functions in the shared processors | 6,934 | 358 | Calls (`call_processor.py` 4,225, `call_resolver.py` 566), imports and tsconfig (`import_processor.py` 1,222), `export_detection.py` (159), `utils.py` (127), parents (`class_ingest/` 158), type inference (`type_inference.py` 100), fields, parameters and enum variants (173), `interface_fingerprint.py`, `positional_params.py`, `function_ingest.py`, `definition_processor.py`, `stdlib_extractor.py`, `type_facts.py`, `graph_updater.py`, `language_spec.py` |
  | JS/TS's functions in the I/O group's passes | 914 | 46 | Flows (`flow_access/processor.py`, 674), call-registered routes (`endpoint_routes.py`, 152), URL folding and I/O access (112) |
  | JS/TS in the edit tools | 2,494 | | `editing/signature_ts.py`, `signature_js.py`, `signature_js_bind.py` (930), and the functions named for JS/TS in `rename.py` (618), `extract_operation.py`, `crud_shared.py`, `imports.py`, `move.py` and others |
  | JS/TS in the analyses | 2,477 | | `unresolved_references.py` (1,279), `structural_delta.py` (432), `trace/sourcemap.py` (647), `trace/resolution.py`, `dead_code.py` |
  | JS/TS's constants (`constants/ast_js.py`) | 667 | | Node kinds, field names, keywords, builtins |

  "Functions in the shared processors" counts the functions and classes
  named for JS/TS (`js`, `ts`, `tsx`, `jsx`, `commonjs`, `esm`, `jsdoc`,
  `tsconfig` as a word of the name), a nested one once. JS/TS files run far
  more shared code than that, with JS/TS branches inside functions named
  for no language: section 8 measures how much.
- **No type checker.** Unlike Go, nothing runs a JS/TS compiler while
  indexing: there is no frontend for JS/TS in `parsers/frontends/`. What
  Python knows of TypeScript's types it reads from the syntax: annotations,
  `new` expressions, casts, returns, JSDoc tags (section 2). `tsc` and Node
  appear only as test oracles: the evaluations' `evals/oracles/ts_oracle`
  and the edit tests that check an edit still compiles (#3628). That was so
  when this plan was written; since #4276 there is one (section 2, "The
  compiler's facts").
- **One embedded view.** A Vue, Svelte or Astro file is read as TSX with its
  markup and styles blanked, byte for byte in place (#4227, after this plan
  was written: `utils/component_source.py`, `engine::js_ts::component`), and
  its module keeps its extension. `.json` is no module; `package.json` and
  the tsconfig files are read by module resolution (section 4), and
  `package.json` is also a dependency manifest (the `manifest` route).
- **JS/TS's tests.** 374 test files hold JS/TS: they name a JS/TS language,
  write a JS/TS file, a `package.json` or a tsconfig. They define 6,094
  test functions, many about other languages too. 1,437 of them write
  JS/TS source in their own body, and 149 files are named for JS/TS (1,338
  tests). About 270 test functions in 29 files name JS/TS's own Python
  state: the modules under `parsers/js_ts/`, `JsTsHandler`, and the
  functions named for JS/TS in the shared processors. Most of them are in
  `test_js_type_inference_integration.py` (39), `test_js_utils.py` (34),
  `test_ts_workspace_package_imports.py` (31),
  `test_js_ts_utils_integration.py` (27),
  `test_js_type_inference_unit.py` (26),
  `test_js_ts_module_system_unit.py` (22), `test_handlers_unit.py` (18),
  `test_js_ts_ingest_helpers.py` (14) and `test_ts_reexport_visibility.py`
  (10). The rest assert on the graph or on ingestor calls.
- **The pinned repositories** are `expressjs/body-parser` (13 JavaScript
  files, CommonJS, a 2,686-line graph, 34 recorded answers) and
  `sindresorhus/ky` (34 TypeScript files, ES modules, a 2,652-line graph, 36
  recorded answers). Neither has a tsconfig `paths` entry, a workspace
  package, an `exports` map with subpaths, a `.tsx` file, decorators or
  overloads.
- **The evaluations.** `evals/js_l1.py` and `evals/ts_l1.py` (structure
  against tsc) and `evals/js_retrieval.py` and `evals/ts_retrieval.py`
  (cross-file call localisation against tsc) exist and are type-checked in
  CI, but no job runs them. Toolchain Tests already installs tsc from the
  oracle's lockfile. None of the four takes `--preview`, and their default
  target is the working directory, where this repository holds no JS/TS
  but the oracle's own scripts.
- **Time** (section 9): a fresh index of zod (523 JS/TS files) takes 85 s
  and of nest (2,388) 238 s, about 90% of each in the call pass. A cache in
  the call pass that never hits costs more than half of zod's; with it
  fixed, zod takes 36 s and nest 169 s.

## What phase 3 taught

Each lesson below cost phase 3 time after its plan was written. Each is
built into this plan's steps rather than found again.

1. **The engine must be the only reader of a file from the step that
   writes its rows.** PHASE3_GO.md had the engine build Go's index, and
   Python's pass 2 kept parsing every Go file for its own tables and wrote
   the definition rows. Gate 7 failed at the default move: `golang/tools`
   indexed in 36 s fresh and 104 s after an edit against targets of 15 s
   and 20 s (#3970). Four more pull requests moved the definition
   properties (#3971), the definition rows (#3972), the type facts, IMPORTS
   entries, parameters and fields (#3974), and stopped pass 2 reading Go
   (#3975); the fresh index fell to 14 to 17 s. Here those four are step 4,
   in the same order, before the call pass moves (section 3).
2. **One read per file, checked by its digest.** Once pass 2 reads no Go,
   the old check "the engine's definitions are pass 2's" has nothing to
   compare. What is left is the digest check: the md5 the run records for
   a file against the bytes the engine read. On a difference or an
   unreadable file the run warns, writes the engine's rows, and marks that
   file and every re-parsed file to be read again (#3975). JS/TS has it from
   its first read, and extends it to the `package.json` and tsconfig files
   the engine reads (section 4).
3. **Registration order crosses languages.** Python's one registry names a
   definition `@line` when another took its plain name first, whatever the
   language. A file read by the engine must register at its own place in
   pass 2's order (`_register_go_slot`, #3975), names another language
   holds under a module's name must be held first (#3944, #3948, #3960),
   and a call fans out over its own language's definitions only (#3956).
   JS/TS takes the same mechanisms, which are the merge's, not Go's.
4. **Once the analysis is fast, the shared sync is the cost.** On a
   `golang/tools` sync, the callable-flow closure took 22.5 s, a quadratic
   settle in `callable_flow_scope._settle_flow_step` 35 s, the subtree
   deletes 9.4 to 10 s and the per-file sweeps 2.4 s, against a second for
   re-reading every Go file (#3975, #3977). Those fixes are shared and
   JS/TS inherits them; the callable-flow scan of each language's files is
   not, and JS/TS's moves to the engine with its calls (step 8).
5. **The order of ingestor calls is not the graph.** Writing Go's
   definition rows at stage 6 broke the tests that compared the exact order
   of ingestor calls; #3972 compared Go's as a multiset, as the plan says
   the store is what counts. JS/TS's rows are compared the same way from
   step 4.
6. **A scheduled job may never run.** Phase 3's nightly preview job never
   ran on the repository's schedule, and step 10 ran its selection by hand.
   This plan has no nightly job: each step's pull request runs the preview
   over every test file that holds JS/TS and posts the count of differing
   tests.
7. **Stacked pull requests collide on the crate's version.** Phase 3's
   steps were developed stacked, and many merges re-bumped `cgr-graph-rs`
   after another took the same patch number. Section 11 sets a rule for it.

## The decisions

| Question | Decision | Instead of |
|---|---|---|
| Where JS/TS ends in phase 4 | Everything that writes JS/TS's definitions, imports, exports, types, inheritance, overrides and calls, in every capture group but `io` (section 1) | Porting the I/O group's frameworks or the edit tools for one family |
| TypeScript's types | Ported as Python reads them, from the syntax, joined with the facts the TypeScript frontend already collects (section 2); the frontend itself stays as it is | A type checker of the engine's own |
| The grammars | `tree-sitter-javascript` 0.25.0 and `tree-sitter-typescript` 0.23.2 compiled into the crate, their Python pins made exact (section 3) | Floors that let the two engines parse with different grammars |
| Module resolution | Ported whole into the engine: `package.json`, `exports` maps, workspaces, tsconfig `paths`, `baseUrl`, `extends` and `customConditions`, index files, re-exports (section 4) | Python resolving specifiers for the engine |
| The reads | The engine reads each JS/TS file once, before pass 2, and is the only reader of it from step 4: properties, rows, facts and the index all come from that read (section 3) | Pass 2 still reading JS/TS for its own tables (lesson 1) |
| The index | Rust's merge holds JS/TS's index and hands it into Python's registries after stage 6, as Go's (section 3) | Python's registries as the source |
| The writer | Rust builds the rows; today's ingestor writes them | Rust writing to the store |
| Incremental runs | The engine reads every walked JS/TS file on every run; nothing of JS/TS is read back from the graph or re-parsed by Python (section 5) | Porting the import closure's re-parse and the read-back of modifiers and exports |
| The I/O group meanwhile | Python's I/O, flow, endpoint and route passes keep running on JS/TS until phase 5, on py-tree-sitter trees of the crate's grammars and the callers' facts from Rust (section 6) | Keeping JS/TS's Python analysis alive for them |
| A production shadow | None. One release with JS/TS on Rust by default and `javascript=python,typescript=python,tsx=python` as the way back, then the deletion (section 7) | Both engines in production |
| Internals tests | Pinned to Python with the `index_engine` marker, then rewritten as graph-level tests on both engines or as Rust tests (section 7) | Kept as they are, or deleted |
| A third pinned repository | `pmndrs/zustand` at v5.1.0, recorded on Python first (section 7) | body-parser and ky alone, which have no tsconfig paths, `exports` subpaths or TSX |

## 1. Where JS/TS ends in phase 4

As for Go, "JS/TS end to end" means the family's language analysis: what
the default capture groups (`structure`, `calls`, `types`, `imports`) and
the definition extras (`parameters`, `fields`, `constants`,
`enum_variants`) hold for a JS/TS file. The `io` group is phase 5's, the
edit tools phase 7's, and the analyses (`structural_delta.py`,
`unresolved_references.py`, the trace resolver) phase 7's.

| Python today | Phase 4 | Until |
|---|---|---|
| `parsers/js_ts/` | Ported, then deleted | |
| `parsers/handlers/js_ts.py` | Ported, then deleted | |
| JS/TS's functions in the shared processors and the updater | Ported, then deleted | |
| The shared code JS/TS files run (function and class ingest, the generic call resolution, imports, docstrings, export detection, type facts) | Ported for JS/TS; what phase 3 ported for Go is reused (section 3); Python's stays for the other languages | Each language's move |
| `constants/ast_js.py` | Moved to Rust, each node kind and field checked against the compiled grammars | |
| JS/TS's tables in the I/O group's passes (`flow_access`, `endpoint_routes.py`, `io_access`) | Kept; they read JS/TS's facts from Rust (section 6) | Phase 5 |
| What the edit tools, the analyses and the I/O group read of a JS/TS tree: `overload_signatures` (`editing/rename.py`), `this_names_class_at` (`structural_delta.py`), the names a function is held under and a pattern binds | `parsers/js_overloads.py` and `parsers/js_bindings.py`; whether a module is CommonJS (`structural_delta.py`, `unresolved_references.py`) is asked of the engine | Phases 5 and 7 |
| The imports, bases and re-exports of the run's files, which Python's passes after stage 6 still join | The engine hands them back; `import_processor.py` and `parsers/js_exports.py` write their edges | Phase 9 |
| `parsers/py/ast_analyzer.py`'s JS/TS branches (`find_js_method_in_ast`, the `JsTypeInferenceEngine` getter) | Deleted with the rest: no JS/TS file reaches them on the engine | |
| `package.json` as a dependency manifest (the `manifest` route) | Unchanged | Phase 5, with the other manifests |
| `editing/signature_*.py`, `trace/sourcemap.py`, `unresolved_references.py`'s own tsconfig and barrel readers | Unchanged: they parse with py-tree-sitter and read the graph | Phase 7 |

So every module under `parsers/js_ts/` goes, and no JS/TS indexing is left
in Python once phase 4 ends. The edit tools and analyses keep their own
JS/TS code, as Go's kept theirs.

## 2. TypeScript's types

Go's types came from `go/types` through a helper program. JS/TS had no such
thing when this was written, and this phase adds none: a TypeScript type is
read from the source by `parsers/js_ts/type_inference.py`
(`JsTypeInferenceEngine`), the JS/TS functions of `parsers/type_inference.py`
and `parsers/type_facts.py`, and the call processor's JS/TS readers. The
port reproduces them rule for rule:

- **Annotations.** Parameter, variable, field and return annotations
  (`annotated_parameter_types`, `_js_ts_declarator_type`,
  `_js_ts_annotated_class_params`), peeled of utility types (`Partial<T>`,
  `Readonly<T>` and the others `_ts_peel_utility_types` knows), type
  aliases and unions (`ts_type_alias`, `_ts_union_declaration`), generics
  (`_ts_generic_declaration`) and the type-or-value declaration spaces a
  name can live in (`_ts_type_declaration`, `_ts_names_scoped_type`).
- **Values.** `new` expressions (`construction_at`, `constructor_of`),
  casts (`as`, `<T>x`, `satisfies`: `_ts_cast_target`), factory returns
  (`_js_static_assigned_factory`, `analyze_return_expression`), destructured
  returns, object literals and their members, `this.x = ...` field writes,
  `for ... of` element types, getters, prototype members.
- **JSDoc** in JavaScript: `@param {T}` (`_jsdoc_param_type`).
- **Scopes.** Block and function scoping, hoisting, shadowing and
  reassignment, with the byte spans each binding holds in (`SpanBinding`,
  `conflicting_declaration_spans`, the `_js_ts_push_*_frames` walk), so a
  name reassigned or shadowed in a block is typed as Python types it.
- **Type facts.** Each function's and method's annotation spans for
  RETURNS and ACCEPTS (`type_facts.py`), each parameter's and field's type
  for OF_TYPE, as #3974 did for Go.

### The compiler's facts

This plan first left the question of running `tsc` for after the rewrite.
#4276 answered it: `parsers/ts_frontend/` runs a pinned TypeScript compiler
of cgr's own over the project's JS/TS files, and `TS_FRONTEND` defaults to
`auto`, so on a machine with Node an index has a type checker's facts today.
A machine without Node, `TS_FRONTEND=treesitter` and the test suite (its
conftest) still read types from the syntax alone, as the list above says.

The engine takes those facts as Python has them, already joined to the
graph's names, and asks no compiler itself. The frontend stays in Python
until phase 5. Each fact goes to the step that reads it:

| Fact (`SemanticFacts`) | Read by | Handed to the engine |
|---|---|---|
| `expression_types` | The types of a caller's variables | Step 7, part 1 (`js_ts_local_types`) |
| `module_resolutions` | An import's module | Step 7, part 3b (`js_ts_index`, `compiler`), before the fold's own resolution |
| `base_targets` | A class's parents | Step 7, part 3b, with the resolutions |
| `resolved_call_sites`, `external_sites`, `ambiguous_sites`, `member_sites` | The target of a call | Step 7, part 3d (`js_ts_call_edges`, `compiler`) |

The comparisons of section 7 still run without the compiler, as the suite
does; `test_js_ts_engine_compiler_links.py` holds the fold to Python with
answers of its own making, and the switch (step 12) needs every comparison
run with the compiler too.

## 3. The Rust JS/TS engine, stage by stage

The engine runs JS/TS's part of stages 2 to 8 of `GraphUpdater.run`, as it
does Go's (PHASE3_GO.md, section 3). Once the family resolves to `rust`,
`_route` sends each JS/TS file of the tree-sitter tier to the engine.

| Stage | Python today | The Rust engine | Hands to the next |
|---|---|---|---|
| 2. Module resolution's inputs | `discover_js_workspace_packages`, `_find_tsconfig_files` and the tsconfig loaders, once per updater (`ImportProcessor.__init__`) | Read on every run before pass 2, on the pool (section 4) | The packages, tsconfig rules and their digests |
| 3. Change detection, JS/TS's part | The shared rules; the import closure re-parsed on a sync | No read-back (section 5) | The JS/TS files to write rows for |
| 4. Read and extract | `definition_processor.process_file` with `JsTsIngestMixin`, `function_ingest`, `class_ingest`, `import_processor._parse_js_ts_imports`, `export_detection` | Every walked JS/TS file, read once on the pool before pass 2, into a summary | One `FileSummary` per file |
| 4. Registration | Pass 2's walk-order loop | Each JS/TS file registers at its own slot in pass 2's loop, from the engine's read (`_register_go_slot` generalised) | Python's names for the other languages' files, unchanged |
| 4. Merge | Registration as pass 2 walks | The walk-order fold, with JS/TS's sections | JS/TS's project index |
| 6. Deferred definitions | Deferred anonymous functions, direct module exports, ESM default exports | The same in the fold | The complete index; definition rows |
| 6. Overrides | `process_all_method_overrides` after the call pass, for every language but Go's interfaces | The same walk over JS/TS's classes and interfaces, which Python's pass then leaves alone (`linked_apart`, as for Go's) | OVERRIDES rows |
| 6. Hand-back | (registries filled in place) | JS/TS's index written into Python's registries and import tables | What Python's later passes and `index.txt` read |
| 7. Calls | `collect_js_symbol_bindings`, `collect_callable_field_bindings`, then `process_calls_in_file` for each JS/TS file | Both pre-passes over every JS/TS file, their finalize, then every re-parsed JS/TS file on the pool against the read-only index | CALLS, INSTANTIATES and REFERENCES rows; deferred IMPORTS; the callers' facts for section 6 |
| 8. After calls | IMPORTS flush, unresolved references, the callable flow's finalize | The same, for JS/TS | Rows, Module properties |

### The grammars

`tree-sitter-javascript = "=0.25.0"` and `tree-sitter-typescript =
"=0.23.2"` join `Cargo.toml` and the fuzz workspace, three entries in
`GRAMMARS` (`javascript`, `typescript`, `tsx`), and the Python pins become
`tree-sitter-javascript==0.25.0` and `tree-sitter-typescript==0.23.2`, as
AGENTS.md's "Bumping a compiled grammar" asks. `test_grammar_pins.py`'s
`COMPILED` gains the three, `tsx` with the TypeScript package's names.
From the step that reads JS/TS (step 4), the parser loader hands
py-tree-sitter the crate's three grammars under the preview, as it does
Go's (`crate_grammars.py`), so the passes still in Python read the same
trees. The modifiers are read with a highlights query: the grammar
package's `HIGHLIGHTS_QUERY` followed by the repository's own
`queries/highlights/javascript.scm` or `typescript.scm`, which TSX shares
(`_highlights_source`, `_highlights_language`). For a language the engine
indexes, the first part already comes from the crate's copy of the same
file, as Go's does, so both engines read one query.

### Stage 4: reading and extraction

- **Reading.** `Engine.go_read` (#3975) generalised to a family: every
  walked JS/TS file read once on the pool before pass 2, each file's md5
  recorded beside its bytes for the digest check, one `tree_sitter::Parser`
  per worker and grammar. A tree is dropped once its summary is made and
  parsed again at stage 7: parsing all of zod's JS/TS takes 0.51 s on one
  core, 0.6% of its index.
- **What a summary holds**, mapped to the Python that writes it now, in
  pass 2's order (`definition_processor.process_file`):
  - the imports (`_parse_js_ts_imports`): ES imports, `require`,
    namespace, default and side-effect imports (a statement that is only
    `require("./x")` or `import("./x")`), `export ... from`, each resolved to
    a module or an external name by section 4's rules, and the module's
    `unresolved_specifiers`; then `_ingest_missing_import_patterns`;
  - TypeScript overloads folded (`folded_overload_signatures`);
  - inline modules (`namespace`, `declare module`), then every function,
    then classes, interfaces, enums and type aliases with their members, as
    `_ingest_inline_modules`, `_ingest_all_functions` and
    `_ingest_classes_and_methods` order them;
  - then the module extras, in `_ingest_js_ts_module_extras`' order: object
    literal methods, CommonJS exports, ES exports, assignment arrows,
    prototype inheritance, the deferred anonymous functions, the direct
    `module.exports` functions finalised by span, and the ESM default
    export;
  - each definition with every property the graph holds for it: name,
    positions, `name_start_*`, `docstring` (JSDoc), `is_exported`
    (`export_detection.py`), `modifiers` (the highlights query),
    `decorators`, `param_types`, `positional_params`, `return_type`,
    `is_object_member`, `object_binding`, `is_body_scoped_name`,
    `anchor_hash` and the AST fingerprints from the existing Rust walks,
    and the Module's `interface_fingerprint`;
  - each class's parents (`extends`, `implements`, and the prototype links
    `_ingest_prototype_inheritance` reads), with the TypeScript rule that a
    class and an interface of one name append their parents;
  - JS/TS's own tables: each module's export bindings and star sources
    (`js_export_bindings`, the re-export walk's input), CommonJS export
    tables (`commonjs_exports.py`), the default export, Symbol constants
    (`js_symbol_constants`), workspace package imports
    (`js_ts_package_imports`);
  - parameters, fields, constants and enum variants when their groups are
    on (`parameter_nodes.py`, `field_nodes.py`, `enum_variants.py`);
  - the type facts and IMPORTS entries with their sites, as #3974 hands
    Go's.
- **Constants.** `constants/ast_js.py` becomes Rust constants, each asked
  of the compiled grammar (`id_for_node_kind`, `field_id_for_name`) in a
  test, for JavaScript, TypeScript and TSX apart: a TypeScript-only kind
  must exist in both TypeScript grammars, and a name the grammar lacks
  fails the build's tests instead of matching nothing.

### Stage 4: registration and the merge

Each JS/TS file registers at its own place in pass 2's loop
(`_register_go_slot`, generalised): its module and its definitions in the
order pass 2 registers them, so a later file of another language takes the
plain or `@line` name it takes today. The fold fills the sections phase 3
filled for Go and adds JS/TS's:

- **TypeScript twins.** A type and a value of one name (`interface Foo`
  and `const Foo`, an enum and a namespace) register as Python's registry
  registers them; `merge.rs` names this rule as TypeScript's to add.
- **Merged parents.** A class and an interface of one name append their
  parents, where the fold's rule is last-wins.
- **JS/TS's tables**, keyed by module and filled in walk order, so a later
  declaration replaces an earlier one where Python's dicts do.
- **Held names.** The names other languages hold under a JS/TS module's
  name are handed to the fold first (`Registry::hold`), as Go's are.

### Stage 6: the deferred definitions and the hand-back

What pass 2 defers for JS/TS resolves in the fold: anonymous functions no
named pass claimed (`_flush_deferred_js_anonymous`), direct
`module.exports` functions by span (`_finalise_direct_module_exports`),
the ESM default exports (`record_esm_default_export`), and the deferred
parent links. The merged index is written into Python's registries
(`function_registry`, `simple_name_lookup`, `module_qn_to_file_path`,
`import_mapping`, `class_inheritance`, `function_locations`) and the import
processor's JS/TS tables, which the overrides pass, the endpoints,
`known_module_paths`, `index.txt` and the I/O group read. The definition
rows are written there, nodes first, then edges, as #3972 writes Go's.

### Stage 7: calls

Each re-parsed JS/TS file is parsed again on a worker and walked as
`process_calls_in_file` walks it, against the read-only index:

- **The two pre-passes first**, over every JS/TS file of the run:
  `collect_callable_field_bindings` (the functions a construction site
  binds to a class's callable fields) and `collect_js_symbol_bindings`
  (`_JsFileBindingCollector`, Symbol-keyed members, #989), then their
  finalize. They read every file before any file's calls resolve, so they
  are a pass of their own on the pool.
- **Type inference** (section 2) per caller, each worker with its own
  caches.
- **Resolution** (`call_processor.py`'s and `call_resolver.py`'s JS/TS
  functions, and the shared path they fall back to): `this` and `super`
  dispatch, static and instance members, prototype siblings
  (`_resolve_js_prototype_sibling`), object literal members, namespace
  imports and members, default imports, re-exports followed through barrels
  (`_followed_js_reexport`, `follow_js_reexports`), CommonJS bindings,
  member chains (`_fold_js_call_hop`), IIFEs, `.call`, `.apply` and
  `.bind`, getters as reads (`_ingest_js_ts_getter_reads`), JSX components
  as REFERENCES (`_ingest_jsx_component_references`), functions as values,
  `new` as INSTANTIATES.
- **Edge properties** (`line`, `col`, `end_line`, `end_col`, `arg_count`,
  `kwarg_names`, `spread_args`, `resolution`), as the site recorder writes
  them (#1522).
- **After calls.** The deferred IMPORTS edges, each module's
  `unresolved_references`, and the callable flow's finalize
  (`finalize_callable_param_flow`), which `engine/callable_flow.rs` does for
  Go and JS/TS alike.

### What is generalised and what is new

Phase 3 wrote Go's engine under `src/engine/go/`, and #3971 to #3977 add to
it. Part of it is not Go's, and moves to shared modules in step 3 before
JS/TS uses it:

| From Go's engine | Becomes | For |
|---|---|---|
| Reading on the pool and the digest (`go_read`, `read_head`, `wide_source`, the UTF-16 and UTF-32 marks) | `engine/read.rs` | Every language |
| The fold's registration, `Registry::hold`, the slot registration, the hand-back | `engine/merge/` | Every language |
| Definition properties (#3971): docstrings' shared rules, modifiers from a highlights query, positional parameters, the fingerprint walks' rules | `engine/definitions/` | Every language |
| The definition rows and their containment rules (`engine/go/rows.rs`, #3972), the type facts and member rows (`engine/go/facts.rs`, #3974) | `engine/rows/` | Every language |
| The call pass's skeleton: workers, per-worker caches, the site recorder, edge properties, the fan-out over one language's definitions, `last_resolution` verdicts, the unresolved names | `engine/calls/` | Every language |
| The callable flow's finalize (moved in step 7, part 4b) and the sync's flow scan (#3977) | `engine/callable_flow.rs` | Every language with callable parameters |
| The I/O group's view (`engine/go/calls/io.rs`, `view.rs`, `parsers/engine_io_view.py`) | Shared, keyed by language | Every language until phase 5 |
| The incremental hooks (`changes.rs`'s plan lines and reasons) | Shared | Every language |

New for JS/TS: extraction for three grammars, module resolution (section
4), the CommonJS and ES export tables and the re-export walk, overload
folding, TypeScript's twins and merged parents, the type inference, the
JS/TS resolution, and the Symbol and callable-field pre-passes. Go's own
parts (`builds`, `gotypes`, `interfaces`, `link`, `package`) stay Go's.

### The rows

As for Go: Rust builds the rows, Python's ingestor writes them through the
`FilteringIngestor` and the capture selection, the definition rows at stage
6 and the call rows at stage 7. Tests that compare ingestor calls compare
JS/TS's as a multiset (lesson 5). A file whose extraction or resolution
fails, by an error or a caught panic, is reported as a failing file is now
(#3173), and the run goes on. Every walk keeps a stack of its own, so deep
nesting (a long `.then` chain, a deeply nested JSX tree) cannot overflow a
worker's stack.

## 4. Module resolution

Module resolution is to JS/TS what the type checker's driver was to Go:
the part that reads files outside the source set, with rules a compiler
defines. It moves whole, in its own step, held to Python's answers by a
differential test.

- **Workspace packages** (`discover_js_workspace_packages`): every
  `package.json` under the root, by its own walk (`walk_tree`), not the
  indexer's: it prunes `cs.IGNORE_PATTERNS` and names that are not UTF-8
  (#3722), and refuses links, pipes and manifests resolving outside the
  root (#3721). Ordered longest name first, then by name and directory.
- **`exports` maps** (`_manifest_targets`, `_exports_matches`,
  `_leaf_targets`): subpaths with `*` patterns, `null` blocks, nested
  conditions chosen in the manifest's order from `import`, `module`,
  `default` (ES) or `require`, `default` (CommonJS), plus the importer's
  tsconfig `customConditions` (#2935); then `main`, `module`, `types`; then
  a build output folder (`dist`, `build`, `out`, `lib`) mapped back to its
  source (`_source_module`).
- **tsconfig** (`load_tsconfig_index`, which asks the crate since step 11b):
  `tsconfig.json`, `tsconfig.base.json` and `jsconfig.json` at any depth,
  skipping `TS_ALIAS_SKIP_DIRS` and dot folders, never raising in a folder
  cgr may not enter (#3748) and never following a link out of the
  repository, read as JSONC (`strip_jsonc`, a BOM allowed). `extends` is
  followed with cycle detection, to a relative path or to a config of a
  workspace package, and each option replaces its inherited value in full:
  `paths` with wildcards, `baseUrl` and `customConditions`. The nearest
  config above an importer is the only one its specifiers are read by.
- **Relative and bare specifiers** (`_resolve_js_import_target`,
  `_resolve_js_internal_module`, `_js_module_rel_on_disk`): extension
  probing in `JS_TS_MODULE_EXTENSIONS`' order, `.js` written for a `.ts`
  source, directory `index` files, `.d.ts` beside an implementation, and
  the external schemes (`node:`, `npm:`, `jsr:` and the rest of
  `JS_EXTERNAL_IMPORT_SCHEMES`). `$lib/` written in a Svelte component, or
  naming one, is the `lib` folder of its source folder, after the config's
  own aliases.
- **Re-exports** (`reexports.py`): `export *`, `export { a as b } from`,
  `export { default as x } from` and namespace re-exports followed through
  barrels by exported name only, never through a private import, with the
  CommonJS barrel's published names (`commonjs_exports.py`).

The engine reads the JSON with the crate's own copy of `json.loads`
(`src/engine/state/json.rs`), so it accepts and refuses exactly what
Python does, and the JSONC stripper is ported with the cases of
`test_tsconfig_jsonc.py`. Since step 11b it is the only reader of these
configs: Python's own resolution, a sync's change detection, the edit tools
and the TypeScript compiler's inputs take the rules from it
(`parsers/js_configs.py`). Each manifest and tsconfig the engine reads joins
the digest check: one edited between the run's walk and the engine's read
marks the run's JS/TS files to be read again.

One difference is known before the port starts. Python reads the
workspace packages and the tsconfig rules once per updater, when the
factory first builds its `ImportProcessor` (`js_tsconfigs`,
`js_governing_configs`, `discover_js_workspace_packages`
in `ImportProcessor.__init__`). The watcher and the MCP server hold one
updater across runs, so they keep their first run's rules after a
tsconfig or `package.json` is edited. A sync hashes both files, but
`graph_updater.py` names no rule that re-parses the JS/TS files they
govern. The engine reads them on every run. Step 0 settles which is right
with a held-updater test and a sync test, and fixes Python first if a sync
then differs from a fresh index.

A differential test holds the port to Python while Python's exists: a
generated corpus of workspaces (`package.json` names, `exports` maps with
conditions and patterns, tsconfig chains with `paths` and `baseUrl`) and
specifiers, each resolved by both. After the deletion its cases stay as
Rust tests.

## 5. Change detection and incremental runs

- **No read-back.** On a sync Python now re-parses the unchanged modules a
  re-parsed one imports to restore their imports and default exports
  (`_restore_import_closure`, `_restore_module_imports`,
  `_js_entry_modules`) and reads JS/TS's modifiers back from the graph
  (`_rehydrate_js_ts_modifiers`). With the family on the engine, the engine
  reads and extracts every walked JS/TS file on every run and writes rows
  for the re-parsed ones only, as it does for Go (PHASE3_GO.md, section 4).
  Its index on a sync is then the fresh index's by construction. Parsing
  zod's 523 files takes half a second on one core, nest's 2,388 about a
  second (section 9).
- **JS/TS's dependents.** The shared rules stay in Python until phase 5:
  the callers holding edges into re-parsed files, the interface fingerprint
  that spares them, the subtree deletion, the capture and restore of
  inbound edges. Change detection names no rule for JS/TS today, as it
  named the same-folder rule for Go. A re-parsed consumer resolves through
  the engine's fresh index, barrels included; whether one left alone keeps
  an edge a fresh index would not hold is what the incremental comparison
  (section 7) checks, with `test_incremental_reexport_typing.py`'s 40 or so
  cases among the tests it runs.
- **The callable-flow scan.** #3977 moved Go's scan to the engine; the
  JS/TS files' scan moves with JS/TS's calls (step 8), so the closure reads
  no JS/TS file in Python.
- **The watcher.** `reingest` calls the engine's entry with the changed
  set, as for Go.
- **Module names** are Rust's plan's already (#3973).

## 6. What the I/O group reads from JS/TS until phase 5

With the `io` group on, Python's I/O access, flow and route walks read each
JS/TS caller's local types, its positional parameter slots and the callee
of each call site; `_emit_pending_endpoints` reads the route decorators
pass 2 queued (`pending_endpoints`). Once JS/TS's analysis is Rust's:

- **Trees.** Python parses the JS/TS files these passes need with the
  crate's grammars, only with the `io` group on.
- **Callers.** The engine lists each JS/TS caller with its facts, as
  `GoCaller` does for Go, and the view (`parsers/engine_io_view.py`) takes
  either. A JS/TS caller's facts are the callees of the calls under it, each
  by the call's own span: the walks read the parameter slots off the
  caller's node, and ask for a local's type only to resolve a call.
- **Endpoints.** The engine hands back the pending endpoints in pass 2's
  order (label, handler, route decorators, module).
- **Registries.** The hand-back gives them the rest.

Phase 5 removes this view with the I/O group's move.

## 7. Parity, the switch, and the deletion

### The comparisons

- **The `both` cells** compare the file plan, the project index and the
  stored graph on every test that indexes JS/TS once the family is in
  `rust_engine_languages()`, fresh and, through PHASE3_GO.md's incremental
  comparison, after an edit. `index.txt` gains format version 3, with
  JS/TS's sections written by Python from its tables and by Rust from its
  index: `js_export` (module, name, binding), `js_star_export` (module,
  sources in order), `js_default_export`, `js_commonjs_export`,
  `js_package` (name, directory), `js_tsconfig` (config, the rules it
  resolved), `ts_overload` (the signatures folded).
- **The `rust` cells** (Windows and macOS, 3.13) run JS/TS on Rust with
  every check strict, so case-insensitive file systems (an import of
  `./Foo` finding `foo.ts`) and Windows paths in `exports` targets are
  exercised.
- **The pinned repositories.** `scripts/reference_graphs.py check
  --index-engine rust` with the family listed must give body-parser's, ky's
  and zustand's recorded graphs and answers, and `scripts/handoff.py
  compare --engines python,javascript=rust;typescript=rust;tsx=rust` must
  find no difference.
- **A third pinned repository**, `pmndrs/zustand` at v5.1.0
  (`9fed2eb2f3af672da9f7bf694b996df3831fc207`): 52 JS/TS files (22 `.ts`,
  13 `.tsx`, 8 `.jsx`, 6 `.js`, 2 `.mjs`, 1 `.mts`), a tsconfig `paths`
  map with a wildcard, a `package.json` `exports` map with subpaths, and
  example apps with manifests of their own. It covers what body-parser and
  ky do not, and is recorded on Python before any JS/TS code moves (step
  0).
- **The preview count.** No nightly job (lesson 6). From step 4, each
  step's pull request runs the preview over every test file that holds
  JS/TS, with the family forced on Rust in `both` mode, and posts the
  number of differing tests and lines; it may only fall.

### Joining `rust_engine_languages()`

`Engine.languages()` names the three in one pull request, once the preview
count is zero. Every test that reads JS/TS's Python state is marked
`@pytest.mark.index_engine("javascript=python,typescript=python,tsx=python")`
in that pull request, and the list of marked tests is the work left.

By then the Ubuntu 3.13 `both` cells ran in quarters of 20 to 38 minutes with
nothing compared (Go had no Python side left), and the comparison of JS/TS was
a job of its own of three shards of 23 to 33 minutes (section 10). The same
pull request joins the two in six `both` cells.

### The internals tests, rewritten

| Tests | Rewritten as | Against |
|---|---|---|
| The pure functions of `parsers/js_ts/` and the handler (`test_js_utils.py`, `test_js_ts_utils_integration.py`, `test_js_type_inference_unit.py`, `test_js_ts_module_system_unit.py`, `test_js_ts_ingest_helpers.py`, `test_handlers_unit.py`'s JS/TS cases, `test_ts_overload_signatures.py`'s helper cases) | Rust `#[test]`s, case for case | The ported functions |
| Module resolution (`test_ts_workspace_package_imports.py`, `test_ts_tsconfig_paths.py`, `test_tsconfig_jsonc.py`, `test_javascript_path_resolution.py`, `test_import_parsing.py`'s JS cases, the `module_paths` cases in `test_symlink_policy.py` and `test_manifest_utf8_bom.py`) | Rust tests, and the differential corpus of section 4 | The engine's resolver |
| Tests that read the type inference engine's or the import processor's JS/TS state (`test_js_type_inference_integration.py`, `test_ts_reexport_visibility.py`, `test_positional_parameter_slots.py`'s JS cases, `test_js_class_body_cache_ownership.py`) | Graph-level tests: index the snippet and assert the CALLS, REFERENCES, IMPORTS or EXPORTS the graph holds | Both engines, in the `both` cells |
| Tests that count ingestor calls where Rust's stream differs | The same assertion on the stored graph | Both engines |
| Tests that read the shared registries after indexing JS/TS | Unchanged | The hand-back fills the registries |

Each removed test gets its entry in `removed_tests.toml` naming its
replacements; none uses `obsolete`.

### The gates for moving the default

JS/TS's entry in `INDEX_ENGINE_DEFAULTS` turns to `rust` when all of these
hold:

1. The `both` cells are clean on every test that indexes JS/TS, fresh and
   incremental, and the `rust` cells pass.
2. No test is marked to run JS/TS on Python but those that patch or count
   Python's own functions, each with its counterpart on Rust (section 11,
   step 11).
3. The reference graphs and recorded answers of body-parser, ky and zustand
   are unchanged with `--index-engine rust`, three runs, the later two at
   another path under another hash seed.
4. `scripts/handoff.py compare` finds no difference on the three.
5. `evals/js_l1.py`, `evals/ts_l1.py`, `evals/js_retrieval.py` and
   `evals/ts_retrieval.py` score the same on Rust as on Python on the three
   pinned checkouts and on zod, run in Toolchain Tests, the score files in
   the pull request.
6. The engine's output is identical on 1, 2 and every thread, at another
   path and under another hash seed, on the three and on zod.
7. No pinned repository indexes slower on Rust, fresh or after an edit, and
   zod and nest meet the targets in section 9, on the embedded store.
8. The digest check (lesson 2) has never fired on any of the runs above
   with no edit in between.
9. Go's default has been out for a release with no open report of a Go
   difference (decision 4 below).

### No production shadow

As for Go (PHASE3_GO.md, section 6): the analysis is nearly all of the
index (section 9), so a shadow would double exactly what this phase makes
fast. The release that moves the default keeps the Python engine one
release, with `CGR_INDEX_ENGINE=javascript=python,typescript=python,tsx=python`
as the way back, announced under breaking changes, with the one re-parse
on the first sync the fingerprint records.

### The deletion

Once that release is published and no report of a JS/TS difference is
open, one pull request deletes section 1's code and the markers left
(step 13). The
`tree-sitter-javascript` and `tree-sitter-typescript` packages stay, with
their exact pins, until phase 5 removes the grammar packages: the edit
tools, the analyses and the tests load them. After the deletion,
`javascript=python` warns once and runs the family on Rust, as `go=python`
does after phase 3's.

What compared the two engines on JS/TS then has one side, as Go's had:

- **The `both` cells** compare the languages Python still indexes, and until
  the next one is ported there is none. The Ubuntu 3.13 cells go back to
  quarters. The recorded answers (`fixtures/js_ts_answers`), a sync held to a
  fresh index of the same files, and the tests of each rule hold the engine.
- **`scripts/handoff.py compare`** has no pinned repository to compare and
  leaves the workflow until the next port's preview. The reference graphs and
  answers of body-parser, ky and zustand are what they were on Python.
- **The four JS/TS evaluations** run once, and the job fails when a score is
  not the one in `fixtures/js_ts_evals`, which both engines reached.

## 8. What the port reaches

The inventory at the top counts the code named for JS/TS. What a JS/TS
index runs is wider. Four JS/TS repositories (body-parser, ky,
zustand and zod, 622 JS/TS files between them) were indexed on Python under
coverage, with every capture group on, and so was a repository holding only
a README and a text file. Lines of `codebase_rag` that ran for the JS/TS
repositories and not for that one:

| Area | Lines |
|---|---:|
| JS/TS's own modules (`parsers/js_ts/`, the handler) | 2,339 |
| The shared processors (the rest of `parsers/`, the I/O group and the Markdown tier apart) | 11,641 |
| The I/O group's passes (`io_access/`, `flow_access/`, routes, endpoints) | 1,842 |
| `graph_updater.py` | 150 |
| Everything else (registries, the parser loader, the Markdown tier, the writer) | 998 |
| Total | 16,970 |

The largest shares of the shared processors are `call_processor.py`
(4,410), `call_resolver.py` (1,543), `class_ingest/` (921),
`import_processor.py` (906), `utils.py` (665), `parsers/py/` (610: the
scope and expression helpers other languages' passes share),
`function_ingest.py` (437), `type_facts.py` (385),
`interface_fingerprint.py` (283), `definition_processor.py` (235),
`export_detection.py` (182) and `type_inference.py` (174).

So for every line of JS/TS's own code a JS/TS index runs, it runs five of
shared code, as Go's did. The same measurement over uuid and afero, on
Python, says how much of that phase 3 has already met: 5,544 of the 11,641
shared lines (48%) also run for Go, and Go's engine ports them for Go's
calls; step 3 makes those parts shared. The other half is new to the
engine. As in phase 3, JS/TS's own modules are ported whole, and of the
shared processors only what JS/TS reaches, case by case from the JS/TS
tests. These figures are a floor: four repositories reach a third of
JS/TS's own code, and the tests reach further.

## 9. Performance

Measured on a 4-core x86_64 Linux container, Python 3.12, this commit:
`GraphUpdater.run` on the embedded store, no embeddings, the default
capture groups, the CLI's INFO log level. Fresh indexes are the median of
three (nest one run); the sync appends one function to one file and syncs,
then syncs with nothing changed. Another session's test run shared the
machine (load average 6 to 16). The process time of each median fresh
index was within 3% of its wall time, and within 6% for the runs with the
cache fix, which ran beside other measurements: the numbers are the
indexer's, but differences under 5% are noise. The scripts are outside the
repository.

| | body-parser | ky | zod | nest |
|---|---:|---:|---:|---:|
| JS/TS files, bytes | 13, 0.12 MB | 34, 0.13 MB | 523, 3.6 MB | 2,388, 8.6 MB |
| Functions and methods registered | 491 | 465 | 11,658 | 35,067 |
| Rows written (nodes, relationships) | 698, 1,988 | 653, 1,999 | 13,683, 68,653 | 41,923, 164,086 |
| Fresh | 1.24 s | 1.28 s | 85.1 s | 237.5 s |
| Pass 2, definitions | 0.50 s | 0.56 s | 8.2 s | 24.3 s |
| Pass 3, calls | 0.53 s | 0.50 s | 76.2 s | 209.8 s |
| Sync after one edit | 0.55 s | 0.94 s | 70.2 s | 216.4 s |
| Files that sync re-parsed | 5 | 6 | 127 | 554 |
| of which change detection and pass 2 | 0.20 s | 0.36 s | 9.1 s | 42.1 s |
| of those, the callable-flow closure | 0.11 s | 0.14 s | 3.3 s | 17.1 s |
| of those, the subtree deletes | 0.02 s | 0.03 s | 1.1 s | 6.0 s |
| of which pass 3 | 0.06 s | 0.30 s | 59.2 s | 167.5 s |
| Sync with nothing changed | 0.08 s | 0.09 s | 0.12 s | 0.28 s |
| Parsing every JS/TS file, one core | 0.015 s | 0.018 s | 0.51 s | 1.05 s |
| With step 0's cache fix: fresh | not run | not run | 36.1 s | 168.8 s |
| of which pass 3 | | | 27.1 s | 139.3 s |
| With step 0's cache fix: sync after one edit | | | 28.4 s | 145.6 s |

zod is `colinhacks/zod` at v4.6.7
(`b500a2ee95134f81d74da7911d7378dd2853d042`), edited in
`packages/zod/src/v4/core/util.ts`; nest is `nestjs/nest` at v12.6.3
(`b05385b100593e55a5a40c26803675eb701e0b7c`), edited in
`packages/core/injector/injector.ts`; body-parser and ky are the pinned
commits, edited in `lib/read.js` and `source/core/Ky.ts`.

What the numbers say:

- **JS/TS's Python analysis is the index.** Passes 2 and 3 are 99% of a
  fresh zod or nest index, the call pass alone 88 to 90%. Parsing is 0.6%
  of zod's.
- **A bug costs more than half of zod's index.** A profile of zod's index
  (cProfile, 190 s under the profiler) puts 114 s under
  `_js_ts_program_env`, called 3,437 times from
  `_js_ts_enclosing_class_params`. It replays a module's top level for
  each caller nested in it, and is meant to do so once per module: its
  cache, and `_js_ts_program_reassigned`'s, test
  `cached[1] is program`, but py-tree-sitter returns a new `Node` for every
  `.parent`, so the test never holds when the program is reached from a
  caller. With `==` in its place (patched in the measuring process only),
  zod's graph is the same, row for row, a fresh index takes 36 s instead
  of 85 s and the sync 28 s instead of 70 s; nest's take 169 s and 146 s
  instead of 238 s and 216 s. Step 0 lands that fix, and the port is
  measured against the baseline it leaves.
- **A one-line edit costs nearly a fresh index.** Editing zod's `util.ts`
  re-parses 127 files and takes 70 s against 85 s fresh; nest's
  `injector.ts`, 554 files and 216 s against 238 s. The call pass of the
  re-parsed files is most of it. Of the 42 s nest spends before its call
  pass, the callable-flow closure is 17 s and the subtree deletes 6 s: the
  shared machinery #3977 makes cheaper for every language.
- **zod's index drops 37 REFERENCES edges.** A module's REFERENCES to a
  class field holding an arrow function (`static create = (...) => ...`,
  `addIssues = (...) => ...` in `v3/ZodError.ts` and `v3/types.ts`) names
  its target as a Function, while the node is a Method, and the writer
  drops the edge ("an endpoint node did not exist"). A Python bug, fixed
  in step 0 before the port copies it.

The gates and the targets, on the baseline step 0 records:

- **Gate** (section 7): no pinned repository and no run type slower on
  Rust.
- **Target, fresh:** zod under 8 s and nest under 25 s on this container,
  4.5 and 7 times faster than the fixed baseline. The writer stays
  Python's ingestor at about 30 µs a row (PHASE2_FRAME.md, section 9):
  2.5 s of zod's 82,336 rows and 6 s of nest's 206,009, the largest part of
  what is left besides the analysis in Rust. Parsing on four cores is about
  0.15 s and 0.3 s.
- **Target, sync:** zod after the `util.ts` edit under 8 s, nest after the
  `injector.ts` edit under 25 s, 3.5 and 6 times faster than the fixed
  baseline. Re-reading every JS/TS file is a second or less on four cores;
  what bounds the sync is the shared incremental machinery that stays in
  Python until phase 5, with #3977's fixes in.
- **Small repositories** keep their fixed costs: start-up, the frame, and
  the prune of orphan nodes (0.16 s of body-parser's and ky's 1.25 s).

## 10. CI and fuzzing

No new gating job was planned. One was added until step 10: **JS/TS Engine
Comparison** ran every test file that writes JavaScript or TypeScript with
`--engine-mode both` under the preview. Between steps 6 and 7 changes to Python
alone had parted the two (30 of 6,935 tests), and only a run by hand showed it.
From step 10 to step 13 the `both` cells compared them on every test, and
Reference Graphs compared the engines on the pinned repositories.

- **Rust Graph Core** runs the JS/TS engine's `cargo test`, the module
  resolution corpus and the grammar checks among them.
- **Wheels** carry three more grammars: the Python packages' compiled
  parsers are 0.56 MB (JavaScript) and 3.1 MB (TypeScript and TSX)
  uncompressed, against Go's 0.30 MB. `scripts/smoke_wheel.py` gains a
  check that the installed extension parses JavaScript, TypeScript and TSX,
  as it checks C and C++ today.
- **The unit cells.** The Ubuntu 3.13 `both` cells become six shards in the
  step that lists the family (section 7), and four again with the deletion.
- **Reference Graphs** gains zustand: one more repository indexed in each
  of its checks.
- **Toolchain Tests** has the four JS/TS evaluations, each on
  Python and on Rust (under `--preview` until step 10) until the deletion,
  run on the pinned checkouts (fetched through the reference graphs' cache)
  and diffed. tsc is already installed there.
- **Fuzzing.** Three cargo-fuzz targets join `fuzz_targets/` and the Rust
  job's budget: `js_ts_extract` (any bytes as a `.js`, `.ts` or `.tsx`
  file: no panic, the same summary on one thread and on four),
  `js_module_resolution` (any `package.json` and tsconfig bytes and a
  specifier: no panic, an answer or none, bounded time on an `extends`
  cycle), and `jsonc` (any bytes: the stripper never panics and leaves
  valid JSON valid). Each gets a row in `CONTRIBUTING.md`'s table and a
  seed corpus from the JS/TS tests' snippets.
- **Toolchains.** No new crate beyond the two grammars; `RUST_TOOLCHAIN`
  does not move.

## 11. The steps

Each is one pull request unless it names several. Each keeps the whole of
CI green, and none removes, skips or marks a test as expected to fail,
except the rewritten internals tests of step 11, each with its entry in
`removed_tests.toml`. Until step 10 nothing a user or a gating cell runs
indexes JS/TS on Rust: the engine runs only under a preview naming the
family (`--engine-preview javascript,typescript,tsx`). From step 10 a user's
run does where `CGR_INDEX_ENGINE` asks for it (`rust`, or
`javascript=rust,typescript=rust,tsx=rust`), and by default from step 12.

Every step that changes `rust/cgr_graph_rs/` bumps the crate's version and
the `cgr-graph-rs` floor, as CI requires. To keep stacked steps from
re-bumping each other (lesson 7), a step takes its patch number only when
it is next to merge, in a commit of its own on top.

The tests a step names as finding no difference compared the engine's answers
with Python's. Step 13 deleted them with Python's side; the recorded answers
hold the same sources, and `removed_tests.toml` names for each what checks it
now.

0. **Python first.**
   - zustand pinned: its entry in `repos.json`, its graph and its recorded
     answers, recorded on Python. *Worked when:* the reference-graphs job
     passes three runs alike, with no other fixture changed.
   - The four JS/TS evaluations take `--preview` and a target, and run in
     Toolchain Tests on Python on the pinned checkouts, numbers recorded.
   - The program-environment cache of section 9 compared by value, not by
     identity, with a test that counts the replays; then the baselines of
     section 9 recorded again on that commit, so the port is measured
     against an honest one (RUST_REWRITE_PLAN.md, "What the moves so far
     show").
   - The 37 REFERENCES edges zod's index drops (section 9) traced and fixed,
     with a test that fails first.
   - The tsconfig and `package.json` question of section 4 settled with a
     held-updater test and a sync test.
   - Throughout the phase, a difference the comparison traces to a Python
     bug is fixed in Python first, in its own pull request, with a test that
     fails first.
1. **This document.**
2. **JS/TS's index sections and the grammar pins.**
   - Adds: `index.txt` format version 3 with the JS/TS sections, written by
     Python; the exact pins of `tree-sitter-javascript` and
     `tree-sitter-typescript`, the two crates in `Cargo.toml` and
     `fuzz/Cargo.toml` (`cargo update -p` in both), three entries in
     `GRAMMARS` and `COMPILED`, the licences regenerated
     (`scripts/generate_rust_licenses.py`), as AGENTS.md's "Bumping a
     compiled grammar" lists.
   - Tests: the sections on fixtures (a barrel with `export *`, a CommonJS
     module, a workspace import, a tsconfig alias); `test_grammar_pins.py`
     on the three; the same bytes at another path under another seed.
   - Worked when: the hand-off check passes on body-parser, ky and zustand,
     and the reference graphs are unchanged.
3. **The shared engine, out of Go's.**
   - Adds: the moves of section 3's table, with no behaviour change: Go's
     engine calls the shared modules.
   - Tests: every Go test and Rust test unchanged; uuid's and afero's graphs
     and Go's three evaluations unchanged; the same output on 1, 2 and every
     thread.
4. **Reading, definitions and the merge**, in four pull requests, in the
   order phase 3 found it needed (lesson 1), each under the preview:
   - 4a, the read and the fold: `src/engine/js_ts/` with reading on the
     pool and the digest, JS/TS's constants checked against the three
     grammars, the extraction (section 3, stage 4) with every property
     computed, the fold's JS/TS sections and TypeScript's two rules, Rust's
     `index.txt`, the `js_ts_extract` fuzz target. Nothing is written from
     it yet. *Tests:* a property test like #3971's
     `test_go_engine_definition_props.py`, every value held to Python's, key
     for key, over every JS/TS snippet the tests write and a generated
     corpus, on 1, 2 and every thread; the preview count for `definition`,
     `simple_name`, `module`, `imports` and `inherits` at zero. Until step
     5 ports section 4, an import's target comes from a bridge: the engine
     extracts each import's specifier, kind and names, and Python's
     resolver (`ImportProcessor`, with the tsconfig and workspace rules it
     already read) resolves them, so a tsconfig alias such as `@/util`
     reaches the same target as in pass 2. The comparison holds both the
     specifiers and the bridged targets to Python's; step 5 replaces the
     bridge and keeps the comparison.
   - 4b, the definition rows written at stage 6 from the engine's
     properties, Python's held and dropped, as #3972 does for Go. *Tests:*
     the stored graph unchanged on every JS/TS test under the preview;
     ingestor calls compared as a multiset.
   - 4c, the type facts, IMPORTS entries, parameters and fields, put in
     Python's lists where pass 2 queued its own, as #3974 does. *Tests:* the
     same, with `CGR_CAPTURE=+parameters,+fields` too.
   - 4d's first part, the constants of the `constants` group, which only
     pass 2 read: each name a `const` at the module's own level binds, in
     the engine's rows with its declared type for the OF_TYPE pass. *Tests:*
     the rows and the types held to Python's as 4c's are.
   - 4d, pass 2 reads no JS/TS file, as #3975 does for Go
     (`codebase_rag/js_ts_hand_back.py`). The engine reads every walked
     JS/TS file before pass 2 (`js_ts_read_ahead`): a re-parsed one from the
     bytes the run hashed, any other from the disk. It keeps the extracted
     read and the module resolution's answers, and the fold at stage 6 takes
     both, so what is edited or made on the disk while the run goes on is the
     next run's. At a file's place in the walk pass 2 registers its
     definitions from that read, under the names other languages left; after
     the fold, the run's tables are the engine's: the registry with its
     marks, the import maps, the export tables, each class's bases, the
     locations, the overloads and the route handlers. A run stopped in
     between folds on its way out and writes the rows of the files it
     reached. A fold that fails stops the run: no pass of Python's holds
     anything to go on with. *Tests:* `test_js_ts_engine_hand_back.py`
     compares every table of the run's registry, definition processor and
     import processor with those of the run on Python, on each corner, on
     generated files, on every source the tests write and beside files of
     other languages with the same names; and gives a run no JS/TS parser at
     all. Two questions of change detection still parse in Python on a sync:
     an edited file's interface fingerprint and whether an importer holds a
     module-level instance (section 5, phase 5's).
5. **Module resolution.**
   - Adds: section 4, the digest of every manifest and tsconfig read, the
     `js_module_resolution` and `jsonc` fuzz targets; step 4a's bridge to
     Python's resolver goes.
   - Tests: the differential corpus against Python's resolver; Python's
     resolution tests run against the engine's through the preview; zod's
     and nest's resolutions equal, by hand, with the times in the pull
     request.
6. **Exports and re-exports.**
   - Adds: the CommonJS and ES export tables, the re-export walk, the ESM
     default exports, EXPORTS and EXPORTS_MODULE rows.
   - Tests: the preview count for the `js_*` sections at zero;
     `test_ts_reexport_visibility.py`'s and `test_ts_barrel_reexport_calls.py`'s
     cases through the preview.
7. **Calls.**
   - Adds: the two pre-passes, type inference, resolution, the call rows,
     IMPORTS and unresolved references, the callable flow's finalize; the
     four JS/TS evaluations on both engines in Toolchain Tests.
   - Tests: body-parser's, ky's and zustand's graphs and answers on the
     preview equal the recorded ones; the preview count posted.
   - In nine pull requests, by what each answers. All but the last hold
     the engine's answers to Python's on every JS/TS source the tests write
     and on generated ones; no run asks for them until the last.
     1. *The types of a caller's variables* (`engine/js_ts/calls/`): the
        caller's own, those it reads from the functions around it, and
        where in the source each holds another type, with the compiler's
        class of an expression first. The fold leaves the call pass its
        index and tables (`JsTsLinked`), and `js_ts_local_types` answers as
        `CallProcessor._caller_local_types` does. *Worked when:*
        `test_js_ts_engine_types.py` finds no difference, on 1, 2 and every
        thread.
     2. *Getters read as members*: the accessors each member access of a
        caller runs, by the class its receiver is of where it is read
        (`_ingest_js_ts_getter_reads`). `js_ts_accessor_uses` answers them
        from the same index and tables. *Worked when:*
        `test_js_ts_engine_accessors.py` finds no difference, on 1, 2 and
        every thread, and neither do 15 npm packages (57,762 callers, 3,410
        accesses). It keeps what Python leaves out, for a change of its own
        after the switch: a `static {}` block, what a `case` declares, what
        a `case` or a `finally` holds after a write in the part before it, a
        loop over an array parameter, and a static accessor behind an
        instance one of its name two classes up.
     3. *The target of each call*, in four:
        - 3a, what its name resolves to: the scopes around the call, the
          file's imports and re-exports, `this` and `super`, the class of a
          typed receiver, chains, and the search by name with its nearest
          winner (`CallResolver.resolve_function_call`).
          `js_ts_resolved_names` answers with the definition and how sure
          it is. *Worked when:* `test_js_ts_engine_names.py` finds no
          difference, on 1, 2 and every thread, and neither do 15 npm
          packages (1.03 million names). It changes Python twice: a class
          called without `new` types no receiver, and an import the parser
          repaired without a local name no longer costs its file's calls. It
          keeps, for a change of its own, that `super.m()` reaches a static
          member from an instance's and the other way round.
        - 3b, what the TypeScript compiler says an import and a base name:
          the fold takes both from Python, joined to the graph's names
          (`TsBindings.links`), before what it finds itself. Without them
          half of pixi.js's class parents differed on a machine with Node.
          *Worked when:* `test_js_ts_engine_compiler_links.py` finds no
          difference, whatever the compiler answers, and neither do 11 npm
          packages with it on. It changes Python twice: a base the compiler
          places outside the project no longer keeps the name of a class of
          the project, and an import is named alike by a sync and a clean
          index where two files share a stem.
        - 3c, the checks the call processor makes on 3a's answer: the
          receiver's declared type and the class of the value it holds,
          with the type annotations, JSDoc and aliases they read; what a
          member of the instance is declared as; a global's methods; and
          the exact or by-name verdict each leaves
          (`_judge_js_callee`). `js_ts_callees` answers with the name a
          call goes by, the definition, how sure it is and the bound
          member. *Worked when:* `test_js_ts_engine_callees.py` finds no
          difference, on 1, 2 and every thread, and neither do 15 npm
          packages (333,871 calls). It keeps, for a change of its own, that
          `p.help()` on what a constructor function makes reaches a function
          nested in it.
        - 3d, the edges it becomes: a CALLS to each definition of the name
          the call can reach, a class's INSTANTIATES and the CALLS to its
          constructor, the overrides `this.run()` can run, the one class
          that implements an interface, and the other name of a prototype's
          function, each with where the call stands, what it passes and how
          sure it is. Some calls say what they run before their name does,
          and are read here too: one the compiler answers for, one of a
          module `import()` loads, one of a function written where it is
          called, of `run.call(..)`, of a member kept under a Symbol, of
          what a factory returned, of an array's element or of what a
          generic's method hands back. *Worked when:*
          `test_js_ts_engine_call_edges.py` finds no difference, on 1, 2
          and every thread, whatever the compiler answers, and neither do 14
          npm packages (345,141 calls), four of them also with the compiler
          on. What a call does with the functions passed to it is part 4's.
          It keeps, for a change of its own, that an element of a parameter
          given another array is still read by the parameter's own type.
     4. *Whole files*, in three:
        - 4a, all a file writes, in Python's order: which callers it has,
          the functions and members with a name, the classes for what their
          fields are set to and the file itself, which calls each owns, and
          the REFERENCES to what a caller names without calling it, a
          function it passes on, stores, returns or puts in a table, and a
          component its JSX renders. `js_ts_file_edges` answers them.
          *Worked when:* `test_js_ts_engine_files.py` finds no difference,
          on 1, 2 and every thread, whatever the compiler answers, and
          neither do 21 npm packages, eight of them also with the compiler
          on. It changes Python once: the names a function can be
          registered under are tried in one order, not in a set's, so every
          run writes the edges to it in the same order. It keeps, for a
          change of its own, that a JSX tag is looked up without its
          language, so a name of another language can answer, and that its
          edge always says `exact`. The language alone is not the fix: on
          ra-ui-materialui it gives 212 better edges and loses about 980,
          where a component's default export is wrapped and only its name
          leads to it.
        - 4b, the callable flow: a function followed through the parameters it
          is passed to, to where one is called, and out of the factory that
          returns it, to the call of what the factory returned. Each file's
          walk records what its callers hand on (`js_ts/calls/flow.rs`), and
          once every file is walked Go's finalize, now shared
          (`engine/callable_flow.rs`), writes the edges. The calls named in a
          string (`.cgr.toml`) come with it. `js_ts_file_edges` answers both.
          *Worked when:* `test_js_ts_engine_flow.py` finds no difference, on
          code written to hand functions on in every way, and neither do 16
          npm packages with the compiler on (387,580 edges, 4,502 of them
          followed). It changes Python once: a class with a field that is set
          to something no longer loses its constructor's parameters. It keeps,
          for a change of its own, that `cb => cb()` is not seen to call `cb`,
          and that neither `new Panel(run)` nor `super(run)` is followed into
          the constructor.
        - 4c, the switch: on a run that parses every file, the preview
          writes the engine's call rows and keeps the names it left
          unresolved, and Python's call pass neither walks nor parses a
          JS/TS file. Python's pass stays on a sync and a re-ingest until
          step 8, on a run that captures the I/O group until step 9, and
          where the engine read, named or resolved a file otherwise than
          pass 2 did or its own pass fails. *Worked when:* `test_js_ts_engine_call_pass.py`
          finds Python's graph with no JS/TS file walked or parsed for its
          calls, and Python's graph again after every edit; every test file
          that holds JS/TS source finds no difference with `--engine-mode
          both` on the preview; `scripts/handoff.py compare` finds none
          on body-parser, ky and zustand; and the four evaluations, which
          already run on both engines in Toolchain Tests, score the same.
8. **Incremental runs and the watcher.** In three pull requests:
   - 8a, the calls of a sync and of a re-ingest: the engine walks the files
     the run re-parses, through the index of every file, and Python's call
     pass walks no JS/TS file but in the cases 4c lists for a full run. The
     callable flow takes every file, so an updater that lives on holds what
     the walks of its earlier runs recorded (`Flows` in
     `js_ts/calls/flow.rs`), as Python's holds `_callable_flow`; a new one
     starts with none, as Python's does, and leaves the edges of a function
     whose file it did not walk as they are. *Worked when:*
     `test_js_ts_engine_call_pass.py` finds Python's graph after each edit,
     by one updater that syncs, by one that re-ingests and by a new one each
     time; every test that syncs after an edit finds no difference with
     `--engine-mode both` on the preview; and neither do random edits
     (append, delete, rename, add a file, add a call) of generated files and
     of real repositories. One bug of Python's sync is not copied, since the
     engine's index holds every file: a call through a Symbol key is lost
     from a re-parsed file when the file that puts the member there is not
     re-parsed with it.
     After one edit a sync takes 17 s in place of 28 s on zod 4's npm
     package (828 files, 108 re-parsed) and 9 to 13 s in place of 36 to
     39 s on typeorm's (1,961 files, 37 re-parsed). The call pass is 1.2 to
     1.8 s of that where Python's is 15 to 31 s; the largest part left is
     8b's scan.
   - 8b, the callable-flow scan of JS/TS files on the engine
     (`_scan_flow_file`), as #3977 did for Go: `js_ts/flow_scan.rs` reads
     the files a round of the closure reaches in one batch on the pool, and
     the closure itself stays Python's. *Worked when:*
     `test_js_ts_flow_scan.py` finds what Python's scan reads in every
     source the tests write, in generated and in damaged ones, and a sync
     that plans the same files. After one edit a sync takes 13 s in place
     of 19 s on zod 4's npm package (103 files re-parsed) and 16 to 18 s in
     place of 22 to 24 s on typeorm's (76 re-parsed, for an edit of another
     file than the one 8a was timed with).
     It also fixes a bug of the scan in both engines: a function took part
     in callable flow only under a name of its own or a declared variable's,
     so an update lost the callback edges of one stored in a constant
     (`const run = function (cb) {}`), a class field, an object's key, an
     export (`exports.pick = () => { return show; }`) or a default export.
     The scan now names a function as pass 2 registers it. A factory that is
     a whole module (`module.exports = () => { return show; }`) is still
     missed by a new updater that re-parses a caller alone: the caller knows
     it by a name of its own.
   - 8c, no read-back for JS/TS, with 4d: a sync and a re-ingest read every
     JS/TS file on the engine and fold them all, so nothing re-parses an
     unchanged module for its imports, exports or base classes. A re-ingest
     of files of other languages alone folds nothing.
     Measured with 4d on 4 cores, on the embedded store without the
     TypeScript compiler, one run each, from the step before to this one:

     | | fresh index | sync after one edit, new updater | both, on Python |
     |---|---:|---:|---:|
     | zod 4 (npm), 840 files | 19.9 s to 10.7 s | 14.4 s to 10.2 s | 51.9 s and 29.1 s |
     | typeorm (npm), 2,943 files | 25.0 s to 12.5 s | 18.2 s to 11.6 s | 167.6 s, not run |
   - Tests: every test that syncs after an edit, on the preview, compared;
     a sync of zod and of nest after one edit timed against Python's.
9. **The I/O group's view.**
   - Adds: the callers' facts for JS/TS (`js_ts/calls/io.rs`, `SpanCaller`).
     Under the preview py-tree-sitter already takes the three grammars from
     the crate, and the pending endpoints came with step 4.
   - The call pass lists the callers as it reaches them, and resolves what
     the walks ask once the file is walked, apart from the calls: an answer
     kept for a file is the first caller's, so the edges of the calls are
     the same with the group on or off. On Python they need not be, which no
     comparison met.
   - The trees are read from disk, and only from the bytes the engine read: a
     file edited in between is left without its I/O edges and read again by
     the next run, as Go's.
   - It fixes two bugs beside. Go's callers were walked without their file's
     messages being selected, so a payload a Go program sends had no
     FLOWS_TO its topic, and one could be read off the place of another
     file's call. And a call through a Symbol key nobody is seen to install
     referred to every method of its name in any language; it now keeps to
     its own family, as every other call does (#3954).
   - A fresh index with the `io` group on, measured as in step 8, one run
     each, from the step before to this one: 33 s in place of 166 s on
     typeorm, 34 s in place of 74 s on zod and 8 s in place of 14 s on
     mongoose (all npm). The walks themselves, Python's until phase 5, are
     13, 18 and 3 s of that.
   - Tests: `test_js_ts_engine_io_view.py`, on code that takes a value from a
     read to a write in every way the walks follow, on generated files, and
     after a sync and a re-ingest; the tests that index JS/TS with the group
     on, on the preview, compared; and with every group on, 11 npm packages,
     the sources of the `npm` tool (17,264 calls asked of, each of them
     listed), 30 generated projects and 66 random edits, each synced or
     re-ingested.
10. **JS/TS joins the Rust engine's languages.**
    - Adds: `Engine.languages()` naming the three; every test that reads
      JS/TS's Python state marked; the Ubuntu 3.13 `both` cells in six
      shards, in place of the job that compared the family.
    - With it Python parses JS/TS with the crate's grammars in every process,
      on either engine, as it does Go: the edit tools and the analyses too.
    - Also the warning for a name an invalid byte cut short (issue #1810),
      which the engine never gave: Go had lost it since phase 3.
    - Worked when: every cell passes; the pull request lists the marked
      tests and the cells' times.
11. **The internals tests, rewritten**, in one pull request.
    - Adds: for each test that must stay on Python's engine, because it
      patches or counts Python's own functions, a test of the same rule on
      Rust. The Python tests stay marked while Python can still index JS/TS
      and go with it in step 13, each entry in `removed_tests.toml` naming
      its counterpart:

      | On Python's engine | On Rust |
      |---|---|
      | `test_incremental_js_resolution_config.py`: a config, a base or a manifest unreadable for a moment | the same tests, unmarked: they take the file's permissions while the engine reads |
      | there: a sync with no config change reads no config | `test_a_sync_with_no_config_change_reparses_no_extra_file` |
      | there: a manifest read for its name serves its exports | `resolve::tests::a_manifest_read_for_its_name_serves_its_exports_too` |
      | `test_linear_definition_scans.py` | `js_ts::tests::many_documented_functions_one_list_exports_are_read_in_one_pass` and the `calls::tests` that end in `_once_for_all_its_callers`, `_once_for_all_the_loops_over_it` |
      | `test_js_ts_program_env_cache.py` | `a_module_s_top_level_is_replayed_once_for_all_its_functions`, `a_store_gives_a_file_read_before_again` |
      | `test_js_ts_reassigned_cache.py` | `what_a_block_writes_is_read_once_for_all_the_functions_in_it` |
      | `test_ts_alias_receivers.py`: aliases that name each other | `test_aliases_that_name_each_other_type_no_receiver`, `aliases_that_name_each_other_type_nothing_in_time` |

    - Adds: Rust tests for what the tests that call Python's functions
      directly check and no Rust test did yet: a package's `exports` and the
      packages themselves, which config governs a file, what a CommonJS
      module publishes, the loader a scope declares, a barrel's kept
      imports, loop variables and constructions as receivers. The Python
      ones stay as long as the function they call does: a sync, a rename
      and the analyses still resolve specifiers in Python.
    - Adds: `not_compared()` in `engine_modes.py`, for a run in which each
      engine misses reads of its own.
    - Fixes: three walks of the call pass that grew with the square of a
      file's functions, found by the new timed tests: the names an enclosing
      scope hides, the functions a block declares and the type parameters
      around a caller were each worked out again for every caller.
    - Worked when: each marked test has its counterpart, and the graphs are
      unchanged.
    - **11b. One reader of the configs.**
      - Adds: `resolve/chains.rs`, Python's reader of `extends` chains with
        its budget, its loop check and what a sync has to know of each file
        read; `js_ts_configs` and `js_ts_config_inputs`, by which Python
        asks for the rules (`parsers/js_configs.py`).
      - Leaves: Python's reader of tsconfig, jsconfig and Vite configs.
      - Fixes: the engine's own walk had neither the budget nor the loop
        check, so two folder links back up, each named by an `extends`,
        doubled it without end.
      - Worked when: the graphs are unchanged, and each test that looked
        inside Python's reader asks the same of the rules.
12. **The default moves.**
    - Adds: the family's `INDEX_ENGINE_DEFAULTS` entry turned to `rust`,
      the breaking-change note (what changed, the way back for one release,
      a re-parse on the first sync).
    - Worked when: the gates of section 7 hold, each with its numbers in
      the pull request.
    - Measured for gate 7, as in section 9, on the embedded store without the
      TypeScript compiler, against Python with step 0's fix:

      | | Python, fresh | Rust, fresh | Python, after an edit | Rust, after an edit |
      |---|---:|---:|---:|---:|
      | body-parser | 1.2 s | 0.7 s | 0.7 s | 0.7 s |
      | ky | 1.3 s | 0.5 s | 0.6 s | 0.5 s |
      | zustand | 4.0 s | 1.4 s | 4.1 s | 1.4 s |
      | zod | 39 s | 7.0 s | 25 s | 6.9 s |
      | nest | 115 s | 18.8 s | 82 s | 20.0 s |

    - After it, only the Ubuntu 3.13 `both` cells, the hand-off comparison,
      the evaluations and the reference graphs with `--index-engine python`
      still index JS/TS on Python in CI: the cells of `--engine-mode python`
      run the default.
13. **The deletion**, in three pull requests, the first two of which take no
    engine away.
    - Adds, first: `fixtures/js_ts_answers`, what Python answers, recorded
      while it still runs (`js_ts_recorded.py`), as Go's were: the project
      index and the graph with every capture group on of the 309 repositories
      the engine's tests write (their corners, generated and damaged files,
      answers invented for the TypeScript compiler, every source the JS/TS
      tests wrote), and what the 14,400 generated specifiers of section 4's
      corpus and its corners resolve to. Both engines are held to it until
      Python's code goes.
    - Adds, second: the extension answers what a sync and the edit tools
      still asked Python's JS/TS code: whether a module is CommonJS
      (`structural_delta.py`, `unresolved_references.py`), which importers
      hold an instance of an edited file's class, which wait for an added
      file, and the packages of the project for the TypeScript compiler
      (`questions.rs`, `Resolver::awaiting`).
    - Adds, third: section 1's deletions; what `editing/rename.py`, the I/O
      group and `structural_delta.py` read of a JS/TS tree moved out of
      `parsers/js_ts/` (`parsers/js_bindings.py`, `js_overloads.py`), and
      with them the re-export tables' walk (`js_exports.py`), which the
      bases and imports Python still joins follow; `javascript=python` warns
      once and runs the family on Rust; the workflow compares the engines no
      more (section 7).
    - Leaves in Python, as Go's deletion did: the JS/TS entries of tables the
      shared passes read for every language (`field_nodes.py`,
      `parameter_nodes.py`, the docstring and type-fact readers), which the
      edit tools and the analyses ask of one file.
    - Worked when: `scripts/test_removals.py check` passes, no file is left
      under `parsers/js_ts/`, the reference graphs and answers are
      unchanged, and no test is marked.

### Exit criteria

Phase 4's first family is done when all of these hold:

- JavaScript, TypeScript and TSX index on Rust by default, fresh and
  incremental, on every platform the wheels cover.
- The gates of section 7 held when the default moved.
- No JS/TS indexing is left in Python; what the I/O group, the edit tools
  and the analyses still read of JS/TS comes from the engine or their own
  code.
- Every removed test has its entry in `removed_tests.toml`.
- The porting rate (section 12) is recorded, and the next family's order
  is set from it.

## 12. Size and rate

JS/TS is the largest language-specific body of code in the indexer.
PHASE3_GO.md's count (section 11) gave it 13,955 lines against Go's 7,857,
1.8 times; this document's count, on today's `main`, gives 7,426 lines of
its own and 6,934 named for it in the shared processors, 14,360. Its call
pass alone (`call_processor.py`'s 4,225 lines named for JS/TS) is larger
than Go's own package was (3,869 lines).

Phase 3 ported Go in about sixteen days, from its design (27 November) to
the last step under review (12 December). `src/engine/go/` holds 22,118
lines of Rust on `main`, tests included, before #3971 to #3977 add theirs,
for 7,857 lines of Python: at least 2.8 lines of Rust per line of Python.
At that rate JS/TS is about 40,000 lines of Rust. About half of the shared
path it runs has a Go port to generalise (section 8), and module
resolution, the export tables and the type inference are new. Phase 3's
steps 4 to 10 were developed stacked from 27 November and merged between
10 and 12 December. By lines, phase 4's first family is about twice that
work, with step 4 here in four pull requests and step 7 in nine.

Each step records, in a table appended here by its pull request, the
Python lines it ports, the Rust lines it adds (code and tests apart), its
time from first commit to merge, its review rounds, and every difference
the preview or `both` found, classed as a Python bug, a port bug or an
accident of Python's (an iteration order, a reused updater's state).

## 13. Risks and open questions

- **The call pass is most of the work and most of the time.** 4,225 lines
  named for JS/TS in `call_processor.py` alone, and 90% of zod's index.
  *Recommendation:* split step 7 by resolution family if its pull request
  passes a reviewable size (receivers and `this`; imports and re-exports;
  CommonJS and prototypes; JSX and getters), each with the preview count
  falling.
- **Module resolution reads files the walk does not.** Manifests and
  tsconfigs outside the source set, links and pipes among them (#3721,
  #3748). *Recommendation:* port the walks' refusals exactly, and fuzz the
  reader.
- **Case-insensitive file systems.** An import of `./Foo` finds `foo.ts` on
  macOS and Windows. *Recommendation:* the `rust` cells there run every
  JS/TS test; nothing moves until they pass.
- **The `both` cells' time.** JS/TS more than doubles what they compare.
  *Recommendation:* three shards in step 10 (section 7).
- **Generated and minified files.** A bundled `dist/` file can hold one
  line of megabytes. *Recommendation:* hold the engine to Python's limits on
  file size and depth (#2453, #3173), and add a minified bundle to the
  fuzz corpus.
- **The way back takes three tokens.** `CGR_INDEX_ENGINE` has no family
  token, so the way back is
  `javascript=python,typescript=python,tsx=python`. *Recommendation:* keep
  it, and spell it in the breaking note; a family token would be an
  interface change, which waits until after the rewrite.
- **Rust's grammars change what py-tree-sitter parses with.** From step 9
  the I/O group's walks parse JS/TS with the crate's grammars under the
  preview, and the exact pins hold them to the same release.
  *Recommendation:* as for Go; `test_grammar_pins.py` compares their
  fingerprints and parses samples with both.

### For a maintainer to decide

1. **Whether to add a type checker.** Settled since: #4276 added one, as a
   frontend like Go's, on by default where the project and the machine
   allow it. The engine takes its facts (section 2, "The compiler's
   facts").
2. **The third pinned repository.** `pmndrs/zustand` v5.1.0 adds tsconfig
   `paths`, an `exports` map and TSX in 52 files. Decorators, `.d.ts`
   files, overloads and a multi-package workspace are still not pinned.
   *Recommendation:* zustand now; add a fourth only if the reference-graphs
   job has time to spare, chosen for decorators and workspaces.
3. **Whether phase 4 waits for phase 3's deletion.** *Recommendation:* no:
   step 3 needs #3975 and #3977 merged, not step 13.
4. **Whether the default move waits for a release of Go on Rust without a
   reported difference.** Phase 3's gate 8 waited for #3766 for the same
   reason: one engine change per release is easier to place.
   *Recommendation:* yes; JS/TS's default moves in a release after Go's
   way back is gone.
5. **The way back's spelling** (above): three tokens, or a family token.
   *Recommendation:* three tokens.
6. **Step 7's size.** Nine pull requests (section 11): the first alone is
   about 4,200 lines of Rust.
7. **The timing repositories.** zod v4.6.7 and nest v12.6.3 measure gate 7
   by hand in the pull requests, as `golang/tools` did for Go; neither is
   pinned in CI. *Recommendation:* yes; pin neither, since one zod index
   on Python takes longer than the reference-graphs job can spare.
