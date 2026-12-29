---
description: "How to add a compiler-backed language frontend on top of the Tree-sitter backbone."
---

# Adding a Language Frontend

Tree-sitter is the backbone: it parses every supported language and produces the
graph on its own. A **frontend** layers a real compiler or language server on
top of one language, supplying facts Tree-sitter cannot derive — which
declaration a call actually binds to, whether a callee leaves the repository,
what a macro expanded to.

The invariant every frontend preserves: **a missing toolchain degrades to
today's behaviour, never worse.** If the compiler is absent, unavailable, or
slow, the graph is the Tree-sitter graph. A frontend adds precision; it never
subtracts coverage.

## Two protocols, and which one you want

Both live in `codebase_rag/parsers/frontends/protocol.py`.

### `LanguageFrontend` — returns facts

The common case. Your frontend runs a compiler, translates what it learned into
a `SemanticFacts` bundle, and returns it. The graph builder applies the facts
and writes nothing you did not describe.

```python
class LanguageFrontend(Protocol):
    language: SupportedLanguage

    def available(self) -> bool: ...
    def applies(self, repo_path: Path) -> bool: ...
    def run(self, repo_path: Path, files: Sequence[Path]) -> SemanticFacts: ...
```

C#, Dart, Go, Java, JavaScript, PHP, Python, Rust, Scala and TypeScript are implemented this way.

### `EmittingFrontend` returns graph facts

Use this protocol for new nodes and relationships such as expanded macros,
`#include` edges and generated members. Return the facts in publication
order. The graph builder publishes them once, in the declared phase.

```python
class EmittingFrontend(Protocol):
    language: SupportedLanguage
    phase: FrontendPhase

    def available(self) -> bool: ...
    def applies(self, repo_path: Path) -> bool: ...
    def emit(self, ctx: FrontendEmitContext) -> FrontendEmitResult: ...
```

`FrontendPhase` declares when it should run: `BEFORE_DEFINITIONS` for a frontend
that emits its own definition nodes (the definition pass then skips the files it
covered), or `AFTER_DEFINITIONS` for one that attaches to spans Tree-sitter
already produced.

Registration is enough to run it. `_run_emitting_frontends` iterates
`EMITTING_FRONTENDS`, selects the entries whose `phase` matches the pass being
run, and skips any that are unavailable or do not apply. Declaring `phase`
correctly is therefore load-bearing rather than advisory: it is what decides
when — or whether — your frontend is called.

A frontend that raises from `available()` or `applies()` is skipped with a
warning rather than failing the run, on the same principle as a join miss: a
missing toolchain must never make the graph worse than the Tree-sitter
backbone.

!!! note "C++ is dispatched separately, and that is deliberate"

    The generic loop explicitly skips C++, which keeps its own call site. Two
    things force this, both specific to libclang and neither general:

    - It needs `compdb_dir` — the discovered `compile_commands.json`
      directory — which the generic context cannot supply because it is found
      by probing for that file.
    - In HYBRID mode it returns typed lists of pending macro and expansion
      calls. The builder joins them to function spans after Pass 2.

    This is not a gap to close on the way to adding a language. If you are
    writing a new emitting frontend, use the generic path; C++ is the exception
    that pre-dates it, not the pattern to copy.

**Choose `LanguageFrontend` unless you are emitting nodes.** The two live in
separate registries precisely because they are different jobs, and a fact
provider that reaches for the ingestor is doing something the protocol is
telling it not to do.

## The fact families

`SemanticFacts` is a bundle of independent families. **Every family is optional.**
Fill the ones your compiler models; leave the rest empty. Each is applied
separately, and any site your frontend did not describe falls back to the
Tree-sitter heuristics.

| Family | What it carries |
|---|---|
| `resolved_call_sites` | The declaration a call binds to |
| `external_sites` | Sites proven to leave the repository |
| `ambiguous_sites` | Conflicting exports where a compiler recovery choice would misidentify the callee |
| `module_resolutions` | JS/TS imports mapped to source files or marked external |
| `expression_types` | Local type declarations for inferred receivers |
| `base_targets` | Base declarations, including merged TypeScript interfaces |
| `php_names` | Declared type names and function candidates in PHP lookup order |
| `base_kinds` | Base types, distinguishing `INHERITS` from `IMPLEMENTS` |
| `implements_pairs` | `IMPLEMENTS` for structurally-typed languages with no base list |
| `arg_flows`, `bind_flows`, `out_writes` | Data-flow facts backing `FLOWS_TO` |
| `partial_groups`, `query_calls` | C# partial types and implicit LINQ operator calls |
| `members` | Roslyn dispatch pairs and generated methods on source types |
| `override_pairs` | Implementation and trait method declaration locations |
| `invisible_constructs` | Macro-generated declarations, owners and expansion sites |

### Three states, not two

The distinction that matters most, and the one most easily got wrong:

- **key in `resolved_call_sites`** — analysed, and it binds *here*;
- **key in `external_sites`** — analysed, and it leaves the repo, so the
  name-trie must **not** fabricate a first-party edge;
- **key in neither** — not analysed. Fall back to the heuristics.

"Found nothing" and "did not look" are different facts, and they are two
separate collections so that a consumer can tell them apart.

### When you cannot resolve to exactly one target

Omit the fact. Do not guess.

`resolved_call_sites` maps one key to one target, so a site with several
plausible bindings has no representation — and that is deliberate. The Python
frontend shows the intended handling:

```python
def _single_resolvable_target(names):
    # Exactly one inferred function/class is a usable fact; anything else
    # (ambiguity, modules, instances) is the ceiling: no fact, never a guess.
    if len(names) != 1:
        return None
    name = names[0]
    if name.type not in _RESOLVABLE_TYPES:
        return None
    return name
```

A site you decline to describe degrades to the heuristic, which is correct. A
site you describe wrongly poisons the graph, and nothing downstream can tell.

This is a known limit rather than an oversight: a frontend that *knows* three
candidates cannot say so, and the trie re-derives them less well. Languages
whose dispatch is genuinely dynamic — Ruby `method_missing`, mixin ancestry,
`noSuchMethod` — will hit it first. Raise it with the concrete case when you do.

## The join key

```python
CallSiteKey = tuple[str, int, int, str]
# (rel_file, name_token_line, name_token_byte_col, simple_name)
```

Two details, both load-bearing:

**The NAME token, not the expression start.** Nested invocations such as
`Make().Handle(x)` share a start position; their name tokens never collide.

**Columns are UTF-8 BYTE offsets.** Tree-sitter is byte-oriented. A compiler
reporting UTF-16 columns (Roslyn) or character columns (Jedi) must re-measure
before building a key, or every join silently misses on any line containing a
non-ASCII character.

That failure mode deserves emphasis, because it has bitten this repository more
than once: the offsets agree exactly until a line contains a character outside
ASCII, and then they diverge by the difference. **An all-ASCII fixture cannot
distinguish byte offsets from character offsets from UTF-16 code units** — all
three are "correct" until they are not.

Byte columns are **line-relative**, so where you put the non-ASCII character
decides whether the fixture can see anything at all. A character on an earlier
line does not shift the target token's column, and such a fixture stays green
under a broken conversion. It has to sit **before the asserted token on the
same line**:

```python
x = café_var.method()  # `method` is at char column 13, byte column 14
x = plain_var.method()  # both are 14 -- this line proves nothing
```

Put it there, then deliberately break the conversion and
confirm the test fails. If it stays green, the fixture is not positioned to
catch anything.

## TypeScript and JavaScript

With `TS_FRONTEND=auto`, a TypeScript source file, `tsconfig.json` or
`jsconfig.json` enables the checker when Node is available. Plain JavaScript
projects can opt in with `TS_FRONTEND=typescript`. To keep the syntax-only
path and prevent setup or compiler subprocesses, use `TS_FRONTEND=treesitter`.

The first run needs Node and npm. CGR runs `npm ci --ignore-scripts` with
its bundled lockfile to cache TypeScript 6.0.3 under
`$CGR_HOME/typescript/6.0.3`. Later runs only need Node and this cache.
Keep the cache outside the checkout. CGR never installs the project's
dependencies. See [toolchain trust](security.md).

```sh
TS_FRONTEND=typescript cgr start --repo-path /path/to/app --update-graph
```

CGR reads project references and nested configs, then checks the indexed
sources with `allowJs`. The nearest project's resolution options also
apply to examples excluded from the build. Workspace package names and
exports work without a package installation. Installed declarations can
supply additional types. Missing tools or an unsuccessful run leave the
syntax-based graph available.

The checker selects declarations for calls, constructors, tagged templates
and JSX components. CGR joins these by file, line and UTF-8 byte column.
A React component becomes a reference. A call into a dependency or a
missing import cannot bind to a same-named local function. Ambiguous
receivers keep the existing resolver. Changing the active compiler,
project settings or package manifests invalidates the index.

A member that a type only declares, such as `setState` on a store interface,
has no body to bind to. A call through it gets an `overload` edge to each
function the checker sees assigned to that member, or supplied by a value
passed where the type is expected. A value typed `any` hides its functions, so
the list can be incomplete. A type that comes from a dependency needs that
dependency installed, otherwise its calls keep the `heuristic` label.

## Go

`GO_FRONTEND=auto` type-checks each module of the repository with the Go on
`PATH`. Modules joined by a local `replace` or a `go.work` are read together:
a call into a sibling module, and a type that satisfies one of its
interfaces, are the compiler's facts too, and a pair it refuses gets no edge.
A call through an interface keeps its edge to the interface method and gets
an `overload` edge to each proven implementation.

A target only some builds hold is `heuristic`, because of its file name's
GOOS or GOARCH or its `//go:build` line. The tags `go1.1` to `go1.20` don't
make it one: every supported Go sets them.

## Dart

With `DART_FRONTEND=auto` (the default), CGR uses the Dart analyzer when it
finds a `pubspec.yaml` and Dart SDK 3.11 or later on `PATH`. To check the SDK
and index a project, run

```bash
dart --version
DART_FRONTEND=auto cgr start --repo-path /path/to/app --update-graph
```

Use `DART_FRONTEND=analyzer` for standalone files or `treesitter` to disable
the analyzer. On first use, CGR runs [`dart pub get`](https://dart.dev/tools/pub/cmd/pub-get)
with `--enforce-lockfile` for the bundled tool (`analyzer` 14.5.0) and
[compiles a kernel snapshot](https://dart.dev/tools/dart-compile) under
`$CGR_HOME/dart-analyzer`. This can require network access. The cache key
includes the SDK version, tool source and dependency files.

The [analyzer](https://pub.dev/documentation/analyzer/latest/dart_analysis_analysis_context_collection/AnalysisContextCollection-class.html)
reads existing `.dart_tool/package_config.json` files. Where one is missing,
CGR supplies local package paths in memory. It never runs `pub get` in your
project. Changes to the SDK, pubspec, lockfile, package configuration or
analysis options invalidate the index.

Resolved elements connect calls across `part` files, including extension
methods, mixins and named factories. Present `.g.dart` and `.freezed.dart`
declarations can link back to a source annotation. CGR never runs generators.
SDK calls, calls outside the index and calls through missing import prefixes
cannot become local matches. If the tool fails, a unit is malformed or a
call has no binding, the syntax resolver still works.

## Scala

The syntax index works without a compiler. It separates companion objects
from their classes and keeps extension methods, nested definitions and
`given` instances in their source scopes. A `given` is a `Class` node with
`kind=given`. An anonymous instance gets an `anonymous_<row>_<column>`
name using its zero-based source position.

For exact overload, implicit conversion and extension targets, opt in with
`SCALA_SEMANTICDB_ROOT`. Point it at your build's `META-INF/semanticdb`
directory, either absolutely or relative to the checkout. Set the compiler's
source root to the directory being indexed. In a trusted Scala CLI project
you can produce the files with

```bash
scala-cli compile . --semanticdb --semanticdb-source-root "$PWD" \
  --semanticdb-target-root "$PWD/out" -d "$PWD/out"
SCALA_SEMANTICDB_ROOT=out/META-INF/semanticdb cgr start --repo-path . --update-graph
```

For other builds see the [SemanticDB guide](https://scalameta.org/docs/semanticdb/guide.html).
Scala 3 has `-Xsemanticdb`. Scala 2 uses the `semanticdb-scalac` plugin.
Enable `-P:semanticdb:synthetics:on` with that plugin for implicit calls.
CGR never invokes the build.

The reader checks [SemanticDB4](https://scalameta.org/docs/semanticdb/specification.html)
source text or checksums before joining compiler positions to graph nodes.
An emitted synthetic call is exact. When the compiler omits a `for` tree,
a simple `yield` with named receivers can get heuristic `map` and `flatMap`
edges if their types each declare a single matching method. Guards, patterns
and ambiguous overloads do not qualify.

Recompile after source changes. Missing, stale, corrupt or conflicting
documents leave syntax resolution in place. Changing or removing the build
output invalidates the index even if source files are unchanged. Unset
`SCALA_SEMANTICDB_ROOT` to return to the syntax index.

## Lua

The default `LUA_FRONTEND=heuristic` uses the Lua syntax tree. To resolve
annotated calls, put [LuaLS](https://luals.github.io/wiki/usage/) on `PATH`
as `lua-language-server` and opt in for the index run.

```bash
LUA_FRONTEND=luals cgr start --repo-path . --update-graph
```

```lua
---@class Red
local M = {}
function M:show() return 1 end

---@param widget Red
local function draw(widget)
  return widget:show()
end
```

Here LuaLS identifies `M:show` even when a second table declares `show`.
CGR looks up definitions and receiver types at the call, so `---@type`
and `---@return` annotations can guide the same lookup. A standard-library
definition in LuaLS's generated metadata rules out a local namesake.

CGR opens a temporary workspace containing the selected UTF-8 Lua sources.
It leaves project configuration, plugins and symlinks out. LuaLS receives
no build or install commands. The server has 90 seconds per run. Missing
tools, timeouts and unsupported replies leave the syntax graph in place.
The server starts only for a workspace with annotations. Individual calls
without a usable answer keep their usual inference.

A Lua class can be visible across files without a `require`. With LuaLS
enabled, a Lua edit therefore rechecks other Lua callers in the project.
Set `LUA_FRONTEND=heuristic` to disable the adapter.

## Rust

Tree-sitter is the default. To resolve generic calls, trait methods and
macro expansions in a **trusted Cargo project**, put Cargo and rust-analyzer
on `PATH`. For a rustup toolchain, run

```bash
rustup component add rust-analyzer rust-src
rust-analyzer --version
RUST_FRONTEND=scip cgr start --repo-path /path/to/crate --update-graph
```

`RUST_FRONTEND=auto` enables the same analysis when the tools are available.
Both modes run the version probes, since a rustup shim alone can exist
without a working analyzer. The probes run in the repository, and in each
folder with a `rust-toolchain.toml`, because the shim uses the toolchain
that file names. `RUST_FRONTEND=treesitter` disables the runner.

The runner uses `cargo metadata` to group selected crates by workspace and
runs `rust-analyzer scip` once per workspace. Cargo and rust-analyzer can
fetch dependencies, run build scripts and expand procedural macros. The
`$CGR_HOME/rust-scip` cache must be outside the checkout. Tool versions,
selected Rust source bytes, manifests, lockfiles and Cargo configuration
determine whether to reuse an index. A failed workspace keeps syntax-based
resolution while other workspaces can still supply compiler facts.

The [SCIP reader](https://github.com/sourcegraph/scip/blob/main/scip.proto)
converts positions to byte columns and separates document-local symbols.
Rust syntax selects call sites, including those in macro arguments such as
`assert!(a.b())`, and locates the declarations behind `impl` blocks. A call
through a closure or function-typed parameter gets no `CALLS` edge. Code that
rust-analyzer leaves out of its index, such as a module compiled for another
platform, keeps the syntax-based edges and their `heuristic` label. This also works when the [emitter](https://github.com/rust-lang/rust/blob/1.97.1/src/tools/rust-analyzer/crates/rust-analyzer/src/cli/scip.rs)
omits relationship records. An unambiguous macro expansion gets a node at
the invocation or derive attribute with `generated` and `generator`
properties. An item the analyzer never reports, or one without a unique
source site, can still be absent.

## PHP

The default `PHP_FRONTEND=treesitter` needs no PHP installation. A function
keeps its file-based graph ID and records its declared namespace. Calls use
the imports in their own namespace block. An unqualified call such as
`format()` in `App` tries `App\format` first, then the global function.
An explicit `use function` selects only its target. A unique declaration
also gives the importing module an `IMPORTS` edge to the file that owns it.

To enable PHP's name resolver, install PHP 8.1 or newer and Composer, then
install the helper's dependencies outside the indexed repository.

```sh
tools="${CGR_HOME:-$HOME/.cgr}/php"
mkdir -p "$tools"
composer --working-dir="$tools" require --no-plugins --no-scripts 'nikic/php-parser:^5'
PHP_FRONTEND=php-parser cgr start --repo-path /path/to/app --update-graph
```

The bundled visitor uses `NameResolver` to qualify function calls, static
receivers, `new`, `instanceof`, parent classes, interfaces and traits. The
indexer joins each name to the declaration in the graph at the written
name's UTF-8 byte column. A missing tool or syntax error leaves the
tree-sitter result in place for the affected files.

Without any tool, the indexer reads a receiver's class from the declared types
of parameters, properties and return values, from `new` and `clone`, and from a
local variable whose values all have one class. A chain such as
`$this->store()->save()` is followed call by call. For receivers known only
from PHPDoc or flow analysis, add PHPStan.

```sh
composer --working-dir="$tools" require --no-plugins --no-scripts 'phpstan/phpstan:^2'
PHP_FRONTEND=phpstan cgr start --repo-path /path/to/app --update-graph
```

PHPStan can use installed dependency declarations from the app's `vendor`
directory. Install those separately for a trusted app. The indexer never
runs Composer. The collector accepts a single known receiver type and leaves
conflicting answers undecided. A call on an anonymous class takes the named
class that declares the method. When the anonymous class declares it itself,
the existing resolver decides. If analysis fails, the name resolver still
runs. See [toolchain trust](security.md) before enabling either mode.

## Availability and enablement

`available()` must answer "can this actually run", not "is something installed".
A tool present on disk whose runtime is missing is present, executable, and
non-functional — probe by invoking it, and treat any failure as unavailable.

Register a per-language enum following the existing pattern
(`constants/languages.py`), for example `PythonFrontend.HEURISTIC | JEDI`, and
register with `parser_fingerprint.py` so that changing mode invalidates the
incremental graph. A graph built with one frontend and updated with another is
worse than either.

![PYTHON_FRONTEND=jedi cgr start --update-graph re-parsing pallets/itsdangerous after a heuristic index, and cgr graph callees then listing the extra Signer.unsign call Jedi resolves](../assets/demos/language-frontends.gif)

*Recorded on pallets/itsdangerous: switching `PYTHON_FRONTEND` from the default `heuristic` to `jedi` changes the fingerprint, so the next sync re-parses every file.*

The fingerprint currently records the **resolved mode**, not the external
tool's version — so upgrading `go`, `javac` or `dotnet` reuses a graph the
older tool produced. That gap is tracked in #1465; `LOMBOK=` in
`_frontend_settings` shows the shape the fix takes. If your frontend drives a
tool whose output changes between versions, say so on that issue rather than
assuming the mode covers it.

## Shelling out

Always pass an explicit encoding:

```python
subprocess.run(..., text=True, encoding=cs.ENCODING_UTF8)
```

`text=True` alone decodes with the **locale** encoding — cp1252 on Windows —
while the tool you called almost certainly wrote UTF-8. `test_subprocess_encoding.py`
fails the build if you forget, so this is enforced rather than advisory.

## Checklist

1. Pick `LanguageFrontend` (facts) or `EmittingFrontend` (nodes and edges).
2. Implement `available()` by probing, not by checking for a file.
   Find the program with `program_on_path`, not `shutil.which`.
3. Implement `applies()` — usually "is there a project file for this language".
4. Fill only the fact families your compiler genuinely models.
5. Build keys with byte columns, re-measuring if your tool reports otherwise.
6. Omit rather than guess whenever resolution is ambiguous.
7. Register at module scope and import the module in `frontends/__init__.py`:
   `register_frontend(...)` for a `LanguageFrontend`, or
   `register_emitting_frontend(...)` for an `EmittingFrontend`. The two
   registries are separate, so the wrong call registers into the wrong one and
   nothing reports it. Registration is sufficient to run it — declare `phase`
   correctly, because that is what decides when it is called.
8. Add a per-language enum and a `parser_fingerprint.py` registration.
9. Write fixtures with a non-ASCII character **before the asserted token on the
   same line** (byte columns are line-relative), and prove they fail when
   the offset conversion is broken.

## C++ modes and graph publication

`CPP_FRONTEND` chooses which pass defines each symbol.

| Mode | Who owns definitions | Phase |
|---|---|---|
| `treesitter` | Tree-sitter | frontend does not run |
| `hybrid` (default) | Tree-sitter | `AFTER_DEFINITIONS` |
| `libclang` | libclang, for the files it covers | `BEFORE_DEFINITIONS` |

Both compiler modes use the registered `CppLibclangFrontend`. The adapter
looks up each repository-relative file in `ctx.module_names`. The builder
uses the same naming rules for the definition pass, imports and compiler
facts. For example, when `shape.cpp` and `shape.h` share a directory, the
source takes `proj.shape` and the header takes `proj.shape.h`. Use the
supplied names even when the compilation database lists files in a
different order.

Return a `FrontendEmitResult` with an ordered `facts` list. Import
`NodeFact` and `EdgeFact` from `codebase_rag.parsers.emissions`. Supply the
definition language and a repository-relative `path` for symbols that
should enter the function registry. The builder records their source files
as it publishes them. In hybrid mode, leave `covered_files` empty so the
regular parser still handles every file. Only a full replacement reports
files it has defined completely.

A compiler run before the definition pass has already refreshed its covered
files when incremental cleanup starts. A watch event runs without that pass
and withdraws just the changed file's registrations. A shared name survives
while another file still defines it. See `test_frontend_emissions.py` for
the two modes and the cleanup cases.

### Compiler-selected C++ calls

In hybrid mode the full byte range identifies a call. For example, the
calls in `out << a << b` begin at the same byte but end at different
columns. The compiler supplies the position of the declaration. After
restoring unchanged files and matching out-of-line methods, the builder
looks up the definition that contains that position. A project definition
in another translation unit takes precedence over a prototype in a header.

An exact call has one target. Two implicit instantiations of `Box<T>::put`
share the same method node and carry `specialization` values such as
`Box<int>` and `Box<double>` on their respective edges. A handwritten
`Box<char>` specialization has its own definition. A conversion or copy
that runs at an argument can add a separate `CALLS` edge marked
`implicit`. A confirmed external call suppresses a same-named local match.
Missing tools, uncertain positions and conflicting answers from different
translation units leave the regular resolver in control.

The checkout's `cpp-units` cache stores compiler facts before joining
them to definitions. This lets a cached caller find a moved definition.
Changing a source, an included header, the compile flags or the parser
fingerprint invalidates the affected entries. The collector checks a
60-second budget per translation unit after native parsing returns and
during traversal. An overrun discards that unit's partial results.
