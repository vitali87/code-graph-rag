---
description: "Supported programming languages and their feature coverage in Code-Graph-RAG."
---

# Language Support

Code-Graph-RAG uses Tree-sitter for language-agnostic AST parsing with a unified graph schema across all languages.

Run `cgr language list-languages` to see every language below, its tier, and whether your install can parse it.

## Support Matrix

<!-- SECTION:supported_languages -->
| Language | Status | Extensions | Functions | Classes/Structs | Modules | Package Detection | Additional Features |
|--------|------|----------|---------|---------------|-------|-----------------|-------------------|
| C | Fully Supported | .c | ✓ | ✓ | ✓ | ✓ | Functions, structs, unions, enums, preprocessor includes |
| C# | Fully Supported | .cs | ✓ | ✓ | ✓ | - | Namespaces (block and file-scoped), classes/structs/records/interfaces/enums, generics, inheritance/interfaces/overrides, typed call resolution with overloads, using directives |
| C++ | Fully Supported | .cpp, .h, .hpp, .cc, .cxx, .hxx, .hh, .ixx, .cppm, .ccm, .mxx | ✓ | ✓ | ✓ | ✓ | Constructors, destructors, operator overloading, templates, lambdas, C++20 modules, namespaces, preprocessor macros |
| Dart | Fully Supported | .dart | ✓ | ✓ | ✓ | - | Classes, mixins, extensions, enhanced enums, factory/named constructors, Flutter widgets, package/relative/dart: imports, part directives, pubspec dependencies |
| Go | Fully Supported | .go | ✓ | ✓ | ✓ | - | Receiver methods with cross-file binding, structs, interfaces, type declarations, function-local types |
| Java | Fully Supported | .java | ✓ | ✓ | ✓ | - | Generics, annotations, modern features (records/sealed classes), concurrency, reflection |
| JavaScript | Fully Supported | .js, .jsx, .mjs, .cjs | ✓ | ✓ | ✓ | - | ES6 modules, CommonJS, prototype methods, object methods, arrow functions |
| Julia | Fully Supported | .jl | ✓ | ✓ | ✓ | - | Modules, struct/abstract/primitive types with single-supertype <: inheritance (the grammar error-recovers a comma supertype list), concise methods, inner constructors, macros (separate @ namespace), arrow functions, using/import, broadcast calls |
| Lean 4 | Fully Supported | .lean | ✓ | ✓ | ✓ | ✓ | def/theorem/lemma/abbrev/instance/opaque/axiom declarations, structures, type classes and inductive types with their fields and constructors, extends inheritance, instances as implementations, namespaces, sections and open, attributes, modifiers and doc comments, imports resolved to modules, Lake packages, every use of a declaration as a call (applications, proof terms, tactic arguments, dot notation on typed locals). The grammar reads a subset of Lean's extensible syntax: a command it cannot parse keeps its declaration and loses only what could not be read |
| Lua | Fully Supported | .lua | ✓ | - | ✓ | - | Local/global functions, metatables, closures, coroutines |
| PHP | Fully Supported | .php | ✓ | ✓ | ✓ | - | Classes, interfaces, traits, enums, namespaces, PHP 8 attributes |
| Python | Fully Supported | .py, .pyi | ✓ | ✓ | ✓ | ✓ | Type inference, decorators, nested functions |
| Rust | Fully Supported | .rs | ✓ | ✓ | ✓ | ✓ | impl blocks, associated functions, macro_rules! macros |
| TypeScript (TSX) | Fully Supported | .tsx, .vue, .svelte, .astro | ✓ | ✓ | ✓ | - | JSX elements, component scripts and template expressions |
| TypeScript | Fully Supported | .ts, .mts, .cts | ✓ | ✓ | ✓ | - | Interfaces, type aliases, enums, namespaces, ES6/CommonJS modules |
| Scala | In Development | .scala, .sc | ✓ | ✓ | ✓ | - | Case classes, objects |
| SQL (PostgreSQL) | In Development | .sql | ✓ | - | ✓ | - | Stored functions (CREATE FUNCTION), each one a dead-code root, schema-qualified names, invocations between routines, and the DDL that runs a routine by name (trigger EXECUTE FUNCTION, aggregate SFUNC/FINALFUNC, cast WITH FUNCTION, operator FUNCTION, type INPUT/OUTPUT, HANDLER/VALIDATOR, SUPPORT). CREATE PROCEDURE and in-depth PL/pgSQL bodies await upstream grammar support: the published grammar parses plain SQL statements only |
| SystemVerilog | In Development | .sv, .svh, .v, .vh | ✓ | ✓ | ✓ | - | Design units, packages, classes, functions, tasks, instances, static calls, package imports and includes |
<!-- /SECTION:supported_languages -->

## Database columns

[Schema capture](../guide/schema.md) is opt-in. Recall below counts labelled
file, line, column and direction combinations in the two
[pinned samples](https://github.com/vitali87/code-graph-rag/blob/main/evals/README.md#database-column-access).
It describes those files only.

| Language | Sources | Read recall | Write recall |
|---|---|---|---|
| Python | Django, SQLAlchemy, Alembic, literal SQL | 30/30 | 2/2 |
| Java | JPA mappings and accessors, JDBC calls, Flyway SQL | 9/13 | 10/10 |
| Go | GORM tags, `TableName` and literal queries | Unmeasured | Unmeasured |
| C# | EF Core attributes, `DbSet`, `ToTable` and SQL commands | Unmeasured | Unmeasured |
| JavaScript, TypeScript | TypeORM, Drizzle, Knex, Prisma client and literal queries | Unmeasured | Unmeasured |
| SQL, Prisma, Ruby | SQL DDL, Prisma models and Rails `schema.rb` | Declarations | Declarations |

Neither sample produced extra accesses. The four missing Java reads came
from untyped stream lambdas and the getters chained from them.

## SystemVerilog

Install the `treesitter-full` extra for [tree-sitter-systemverilog](https://pypi.org/project/tree-sitter-systemverilog/).
The parser reads `.sv`, `.svh`, `.v` and `.vh` files. It treats a hardware module,
interface, program, package or class as a `Class` inside the file's `Module`.
A design unit also has a same-named `Method` for its executable body.

```systemverilog
module leaf;
  task tick; endtask
endmodule

module top;
  leaf u();
  initial u.tick();
endmodule
```

For `rtl/units.sv` in project `demo`, run
`cgr graph callees demo.rtl.units.top.top -p demo`. The result includes
`demo.rtl.units.leaf.leaf` for the instance and `demo.rtl.units.leaf.tick`
for the task. The instance also has an `INSTANTIATES` edge to the container.
Competing definitions leave the target unresolved. Changing a SystemVerilog
file rechecks the project's HDL files because adding a second definition
can invalidate a call anywhere in the design.

Package imports and qualified references point to the declaring file.
A literal include searches beside its source, then the repository root,
then `include/`. Only indexed files participate. A macro that expands to a
single design unit, function or task can introduce a generated definition
at the invocation. Arguments must be identifiers. The parser skips nested
expansion and token concatenation and does not evaluate conditional
compilation, elaborate generate loops or trace port connectivity.

## Vue, Svelte and Astro components

With the TSX grammar installed, each `.vue`, `.svelte` and `.astro` file
becomes one module. Its name keeps the extension, so `src/Card.vue` and
`src/Card.ts` can coexist as `app.src.Card.vue` and `app.src.Card`.
Reindex existing projects with `cgr start --update-graph` to include
components that were previously stored as files.

The indexer reads inline JavaScript and TypeScript, including Vue
`<script setup>`, Svelte module scripts and Astro frontmatter. Calls in
template expressions share those bindings. In a component that imports
`formatDate`, both `{{ formatDate(date) }}` in Vue and `{formatDate(date)}`
in Svelte or Astro appear in callers at their original lines and columns.
An imported `<ArticleMeta />` tag adds a `REFERENCES` edge to the component
module. Literal markup, comments and styles stay out of the script.

Use explicit imports. Alongside relative paths and TypeScript path mappings,
the indexer understands SvelteKit's default `$lib/` and static Vite aliases
such as `'@': fileURLToPath(new URL('./src', import.meta.url))`. It reads
the config without running it. It does not infer framework auto-imports,
execute preprocessors or model separate component lifecycle scopes.

## Scripts without a recognized extension

For a regular file such as `scripts/report`, a first line like
`#!/usr/bin/env -S python3.12 -u` selects the Python parser. The module is
named `scripts.report.script`, so a `scripts/report.py` beside it, now or
later, keeps `scripts.report`. Indexing, watch updates and structural
search recognize Python and PyPy, Node.js, Lua and LuaJIT, PHP, Ruby and
the shell interpreters sh, bash, dash, zsh and ksh. Ruby and shell scripts
require the ast-grep extra for structural indexing.

The interpreter must fit on the first line within 256 bytes. A recognized
file extension takes precedence. If the next 4 KiB contain a NUL byte, the
indexer skips the file as binary. The indexer never runs the script.

## Python Stubs and Source Encodings

**Type stubs (`.pyi`).** A stub is parsed as Python and indexed under the
module name its `.py` would have: `fastmath/_core.pyi` defines the module
`fastmath._core`, and `pkg/__init__.pyi` defines the package module `pkg`.
This makes a compiled extension (C, Cython or Rust/PyO3 built into a `.so` or
`.pyd`) visible in the graph. Its stub is the only source of its functions and
classes, so `from ._core import add` resolves to `fastmath._core.add`, and so do
calls made through the re-export.

A stub **beside its implementation is skipped**. When `x.py` is indexed, or the
package `x/__init__.py` (or, for `__init__.pyi`, the `__init__.py` next to
it), that file owns the module, and `x.pyi` is recorded only as a `File`, so
the module is never duplicated. The stub's signatures are not merged into the
implementation's `Function` nodes: an unannotated implementation gets no
`return_type` or `param_types` from its stub. An implementation that is
excluded from indexing (`--exclude`, `.cgrignore`) does not count, and the
stub then defines the module. Package detection still keys on `__init__.py`,
so a directory holding only `__init__.pyi` stays a `Folder`.

**Source encodings.** A Python source is decoded the way CPython decodes it.
A [PEP 263](https://peps.python.org/pep-0263/) declaration names the file's
encoding (`# -*- coding: latin-1 -*-`, `# vim: set fileencoding=cp1252 :`).
It must be on line 1, or on line 2 below a comment or blank line 1. The file
is re-encoded to UTF-8 before parsing, so `def café():` in a Latin-1 file is
indexed as `café`. A UTF-8 byte-order mark means UTF-8 and overrides a
conflicting declaration. Recorded line numbers are those of the file on disk,
and code snippets are read back in the same encoding. A declaration anywhere
else is an ordinary comment. If a declaration cannot be honoured (an unknown
codec, one that is not an ASCII-compatible text encoding such as `utf-16`, or
bytes that do not decode), a warning names the file and the codec, and the
file is read as UTF-8, as before. Files in other languages are always read as
UTF-8.

## Lean 4

Lean 4 files (`.lean`) are parsed with
[tree-sitter-lean4](https://crates.io/crates/tree-sitter-lean4), which has no
Python package: the grammar is compiled into the `cgr-graph-rs` extension, so
it comes with every install, like the C and C++ grammars.

**What a file becomes.** Lean has no methods: `def Point.add` is a function in
the namespace `Point`, so every declaration that is not a type is a
`Function`.

| Lean | Graph |
|---|---|
| `def`, `theorem`, `lemma`, `abbrev`, `instance`, `opaque`, `axiom` | `Function` |
| `structure` | `Class`, its fields as `Field` |
| `class`, `class inductive` | `Interface` |
| `inductive` | `Enum`, its constructors as `EnumVariant` |
| `import A.B` | `IMPORTS` to the module of `A/B.lean`, or an `ExternalModule` |
| `structure B extends A` | `INHERITS` |
| `instance : C T` | `T IMPLEMENTS C` |
| a use of a declaration | `CALLS` from the declaration it is written in |
| a directory with `lakefile.lean` or `lakefile.toml` | `Package` |

`import A.B` names `A/B.lean` under a source root: the repository, a directory
with a lakefile, or a `srcDir` a lakefile declares, the nearest one the
importing file is under first. A declaration's qualified name is its module,
the namespaces open where it is written, and its own dotted name; `_root_.A.b` ignores the namespaces. An
anonymous `instance : Add Point` is named `instAddPoint`, as Lean names it
(Lean also adds the classes the instance assumes, which the graph leaves
out).
Attributes (`@[simp]`) are the declaration's `decorators`; `private`,
`protected`, `noncomputable` and the like, plus the keyword unless it is
`def`, are its `modifiers`. A `/-- ... -/` comment is its docstring, and a
`/-! ... -/` note the module's. A `private` declaration is not exported, and
no other file can reach it. Fields, constructors and parameters are recorded
when their capture groups are on (`--capture fields,enum_variants,parameters`).

**Uses.** Lean has no call syntax of its own, so every use of a project
function is a `CALLS` edge: an application, a bare name, a proof term, a
tactic's argument (`simp [f]`, `exact f h`), a pipeline, dot notation on a
typed parameter (`p.add q` with `p : Point`). A name is resolved the way Lean
resolves it: the namespaces open where it is written (the declaration's own
included), then what `open` brings in, then the file's imports. `open B`
opens what `B` named where the `open` was written (`A.B` under `namespace A`),
and `open B (f)` makes `f` whatever `B.f` named there, as Lean fixes both
then: a namespace the use is nested in does not change them. A name a
binder, `let`, `fun`, pattern or introducing tactic binds is that local
wherever the declaration uses it, and so is a section variable
(`variable (p : Point)`) in every command after it, until its section or
namespace ends: `p.norm` is `Point.norm`. In `p.add q`, `p` is the binding around the
use: a `fun`'s, a `let`'s or a match arm's in its body, a `do` block's or a
proof's `let` and `have` in the steps after them, a parameter in the rest of
its declaration, a section variable in the whole command. Where a binding the tree cannot place (`intro p`, or one in a
declaration the grammar could not read whole) gives `p` another type, the use
names no function. A use is `exact` when the declaration is in the same file or one the file reaches
through its imports, and `heuristic` when the only declaration of the name is
in a file it does not import. A use outside any declaration (`#eval`,
`example`) is the module's.

`extends` gives `INHERITS`. `instance : C T` gives `T IMPLEMENTS C` when `C` is
a project class of one argument, `T` a project type, and the instance is in
the file of either.

**Lean the grammar does not read.** Lean's syntax is extensible and the
grammar reads a subset of it: no `termination_by`, no `mutual`, no attribute
arguments such as `grind =`, no subscripts in a name. Worse, after an error
the grammar keeps reading the next declarations as part of the broken one.
Such a file is parsed again from a copy in which each top-level command
stands alone, and the copy is used only when it finds more declarations. For
each command the copy keeps the nearest form the grammar can read: as
written; with attribute arguments, the modifier `nonrec` and the termination
clauses blanked; with what the grammar reports as errors blanked; with its body
replaced by a hole, which keeps its name, signature and line range but loses
the uses in its body; its keyword and name alone. The copy keeps every line
and column, and the characters of a name the grammar cannot lex stay, so
`h₁` is still `h₁`. A file whose declarations no form can read is named in a
warning with how many it lost:

```text
Basic.lean: 1 Lean declaration(s) could not be parsed and are not in the graph (tree-sitter-lean4 reads a subset of Lean's syntax)
```

Measured on leanprover/lean4-cli, leanprover-community/plausible and
leanprover-community/batteries, the graph holds every declaration their
sources open but one, which the warning names.

**Known limits.**

- `structure A.B where` (a dotted structure name) is a declaration the grammar
  cannot read; the warning reports it.
- `nonrec` is not among a declaration's modifiers.
- Lean's block comments nest, doc comments' too, and the grammar's do not; the
  marks of a comment nested in another are blanked before parsing, so the
  docstring of a doc comment holding one reads it without its `/-` and `-/`.
- After a declaration that ends in a name the grammar cannot lex (`f v₀`), the
  next declaration's doc comment counts in the first one's line range. It is
  still the second one's docstring.
- Lake dependencies (`require` in a lakefile) are not read, so an import from
  another package is an `ExternalModule`.
- A declaration that a macro writes (`def $name`) is not indexed; neither is
  one in a commented-out block.

## Structural Support (ast-grep tier)

The `ast-grep` extra indexes definitions and imports. A YAML file per
language supplies extensions and matching rules. COBOL, Fortran, PL/I and
RPG use dedicated readers for their source formats and can follow some
named calls. Dead-code detection skips the structural tier because call
coverage is incomplete.

Kotlin, Swift and Solidity name their members the way the tree-sitter tier
does: a function in a type is a `Method` `<module>.<Type>.<name>` defined by
the type, a nested function is `<module>.<outer>.<name>`, and a second
definition of one name (an overload) gets an `@<line>` suffix, so overloads
and same-named methods of different types stay distinct nodes. A Swift
`extension T` and a Kotlin extension function `fun T.f()` add their members to
`T` without declaring a second `T`.

Ruby methods belong to their enclosing class or module. The instance
method `Worker.build` and the singleton method `Worker.self.build` stay
distinct. Both `def self.build` and `def build` in `class << self` use the
singleton form. A leading `::` starts a constant path at the file root.

Perl uses the [tree-sitter-perl](https://pypi.org/project/tree-sitter-perl/)
grammar installed with the `ast-grep` extra. Each `package` or `class`
is a `Class` container. A named `sub` with a body is a `Function` and a
`method` is a `Method`. Anonymous subs and forward declarations add no
definition. A semicolon package applies until the next such declaration
or the end of its scope. A block package restores the previous namespace
on exit.

```perl
package Shop::Cart;
sub total { return 42 }
package Shop::Test { sub total { 0 } }
sub display { total() }
1;
```

In `lib/Shop/Cart.pm`, `cgr graph resolve total` finds both
`<project>.lib.Shop.Cart_pm.Shop.Cart.total` and
`<project>.lib.Shop.Cart_pm.Shop.Test.total`. The `display` sub belongs
to `Shop::Cart`.

`use Shop::Cart` and `require Shop::Cart` look up `Shop/Cart.pm` in the
project root and conventional `lib/` directories. A quoted literal such
as `require "Shop/Cart.pm"` keeps its filename. Only a unique match
receives a local edge. The indexer skips computed paths. It does not run
Perl, evaluate `@INC` changes, or infer dispatch from `bless`.

Nix qualifies functions by their enclosing bindings. For example,
`str = { check = x: true; };` defines `<module>.str.check`. Ordinary
attribute sets supply names without adding class nodes. Functions nested
in a lambda belong to that function, and repeated names in anonymous
scopes get a location suffix.

Haskell equations in the same binding group form a single function
spanning the adjacent type signature and all its clauses. Helpers in a
`where` or `let` belong to their enclosing function, so `total.go` and `count.go` remain separate.

Elixir functions use the enclosing module and declared arity. For example,
`Shapes.scale/1` and `Shapes.scale/2` share a lookup name, `scale`, and each
has its own span covering all clauses. Guarded and keyword-form definitions,
delegates and guard macros follow the same rule.

Haskell typeclass methods and Elixir protocol functions stay under their
own instances. For example, `Shape[Circle].area` (Haskell) and
`Shape.Circle.area/1` (Elixir) identify implementations for `Circle`.
An `IMPLEMENTS` edge links a local Haskell type to its typeclass or an
Elixir implementation module to its protocol when the two are present
in the same file.

The other languages here keep flat `<module>.<name>` names. The structural tier requires the `ast-grep`
extra (`pip install 'code-graph-rag[ast-grep]'`).

When an import identifies an indexed file, `IMPORTS` points to its
`Module`. Ruby uses `require_relative` and the `lib` load path, plus the
local `spec` or `test` root inside tests. Bash, Solidity and Nix resolve
relative paths from the importing file. A Nix directory names `default.nix`.

Haskell and Elixir use declared module names. Kotlin uses package and
declaration names, including overloads and wildcard imports. Swift targets
the files under `Sources/<Module>`. Missing and ambiguous targets stay
external. Use `cgr graph importers` with the target file's qualified name
to see each statement and its location.

A module's qualified name carries its extension: `app.rb` becomes
`<project>.app_rb`. Several of these languages accept two extensions, and a
`Module` is identified by its qualified name, so dropping the suffix would
merge `Main.kt` and `Main.kts` onto one node.

A graph built before either naming keeps the old names until its next sync.
That sync sees that the parser changed and re-parses every file once, so
`cgr start --update-graph` is all it takes. A saved query written against an
old name stops matching then, and one for a flat Nix name can match another
function: `lib_nix.check` may have been the `check` in `str` and be an outer
`check` now.

Do not rebuild with `--clean` for this. It deletes the whole database, every
other project in it included, and with it the Gloss notes, which exist only
in the graph and cannot be read again from the source. The sync keeps the
notes. One on a function it renamed follows the function and reads `MOVED`.
If the file was edited since the last sync and now holds more functions of
that name than the graph did, the note could belong to any of them: it reads
`AMBIGUOUS`, attached to none, with the candidates listed.

Haskell operator definitions keep their operator text as the stored name (for
example, `<+>` or `|*|`); backtick definitions use the bare name (`plus`).
Dots in operator names are stored as U+2024 (`․`) so the name remains one
leaf in `<module>.<name>`. Type signatures do not emit functions.

Without the `ast-grep` extra these files are still indexed, but only as
`File` nodes. A sync that meets any of them ends with one warning giving the
number of files per language and the install command; a repository with none
of them gets no warning. Whether the extra is installed is part of the parser
fingerprint, so the first sync after installing it re-parses those files
without `--clean`.

| Language | Extensions | Functions | Classes/Types | Imports |
|---|---|---|---|---|
| Ruby | .rb | methods, singleton methods | classes, modules | require, require_relative |
| Perl | .pl, .pm, .t, .psgi | named subs and methods with bodies | packages, classes | use, static require |
| Kotlin | .kt, .kts | functions incl. suspend/private/override, companion members, extension functions | classes, interfaces, data classes, objects, enums | import |
| Swift | .swift | functions, initializers, protocol requirements, extension members | classes, structs, enums, protocols | import |
| Elixir | .ex, .exs | def, defp, defmacro, defmacrop, defdelegate, defguard, defguardp incl. zero-arg and guarded | defmodule, defprotocol, defimpl | import, alias, require, use |
| Haskell | .hs | equations and nullary binds, including operators and backtick names | data, newtype, type, class | import |
| Solidity | .sol | functions, constructors, modifiers, `receive`/`fallback`, events, custom errors | contracts, interfaces, libraries, structs, enums, user-defined value types | import |
| Bash | .sh, .bash | all three `function`/`()` spellings | - | source, . |
| COBOL | .cob, .cbl, .cobol, .cpy, .copy | programs, sections, paragraphs | record groups | COPY |
| Fortran | .f, .for, .ftn, .f77, .f90, .f95, .f03, .f08, .f18 | programs, functions, subroutines | modules, derived types | USE, INCLUDE |
| PL/I | .pli, .pl1, .plinc, .inc | procedures | level-one structures | %INCLUDE, %XINCLUDE |
| RPG | .rpg, .rpgle, .sqlrpgle, .rpgleinc | procedures, subroutines | data structures | /COPY, /INCLUDE |
| Nix | .nix | lambda bindings | - | import |

![cgr start --update-graph on JakeWharton/timber, and cgr graph resolve plant returning Kotlin methods named Timber_kt.Timber.plant, with @line suffixes on the overloads](../assets/demos/language-support-ast-grep.gif)

*Recorded on JakeWharton/timber (Kotlin, ast-grep tier).*

To add another language, drop a YAML file into
`codebase_rag/parsers/ast_grep_patterns/`; see the
[README](https://github.com/vitali87/code-graph-rag/blob/main/codebase_rag/parsers/ast_grep_patterns/README.md)
there for the rule format. YAML alone works for grammars bundled with
ast-grep. Other grammars need an installed library and a registration step.

### COBOL, Fortran, PL/I and RPG

Install `code-graph-rag[ast-grep]` to index these languages. Their readers
share the structural tier's file names and definition scopes. They preserve
source spelling and match names without regard to case. They can follow
statically named calls. They do not provide ast-grep pattern search.

| Language | Definitions and calls | Imports |
|---|---|---|
| COBOL | `PROGRAM-ID`, sections, paragraphs, level-one record groups, `PERFORM` and literal `CALL` | `COPY` |
| Fortran | Programs, modules, derived types, subroutines, functions and direct `CALL` statements | `USE`, including `ONLY` and renames, and literal includes |
| PL/I | Procedures, nested procedures, level-one structures and named `CALL` statements | `%INCLUDE` and `%XINCLUDE` |
| RPG | Free-form procedures, data structures, subroutines, fixed RPG IV specifications, `CALLP` and `EXSR` | `/COPY` and `/INCLUDE` |

For `pay/pay.cbl` containing `PROGRAM-ID. PAYROLL.`, run
`cgr graph callees demo.pay.pay_cbl.PAYROLL -p demo` to follow a `PERFORM`
to its paragraph. Run `cgr graph importers demo.pay.card_cpy -p demo`
to see which programs copy `pay/card.cpy`.

Fortran uses [tree-sitter-fortran](https://pypi.org/project/tree-sitter-fortran/).
The other readers recognize statements and column layouts in text exports.
Convert EBCDIC source to UTF-8 before indexing. A shared `.inc` file needs
a PL/I declaration. Include members resolve beside the caller or by a
unique name in the same language. External procedures matched by name
alone have heuristic confidence. Tied names stay unresolved.

The readers do not expand macros or copybooks, run a precompiler, resolve
computed targets or interpret database statements. Fortran array references
can look like function invocations, so expression calls are omitted. Changes
to providers recheck files of the same language, including unchanged callers.

## Document Support (document tier)

Markdown files are parsed for **heading structure**. Each heading becomes a
`Section` node carrying its text, heading level (1-6) and line span, and
sections nest through `CONTAINS_SECTION` edges so a subheading hangs off the
heading above it; top-level headings hang off the file's `Module`.

A section's span runs from its heading to the line before the next heading at
the same or a shallower level, or to the end of the file. A deeper heading is
a child, so a parent's span contains its subsections.

| Format | Extensions | Nodes | Edges |
|---|---|---|---|
| Markdown | .md, .markdown | Section (per heading) | CONTAINS_SECTION, LINKS_TO |

Nesting follows heading **levels**, not the grammar's own `section` nodes:
ATX headings (`## Heading`) nest in the parse tree, but setext headings
(text underlined with `===` or `---`) are flat siblings, and only level
arithmetic treats both alike. A skipped level nests naturally — an `h3`
directly under an `h1` becomes that `h1`'s child.

Relative links become `LINKS_TO` edges, one per link: from the innermost
section the link sits in (or from the document's `Module` above its first
heading) to the heading its anchor names (`guide.md#setup`, or `#usage` in
the same document, matched the way GitHub renders heading anchors), or else
to the linked file. Each edge records where the link is (`line`, `col`,
`end_line`, `end_col`), its `text`, and its fragment as `anchor`. External
URLs, links that leave the repository and links to directories produce no
edge. A link whose path names nothing in the repository produces no edge
either; the document's `Module` lists it in `broken_links` instead, and the
sync logs how many there are. The
[graph schema](graph-schema.md#document-links) has the full rules.

YAML front matter becomes the document `Module`'s `front_matter` list of
`key=value` entries. A list value is one entry with its items
comma-joined: `tags: [a, b]`, or `- a` / `- b` lines beneath `tags:`, is
stored as `tags=a,b`. Nested maps, and lists whose items are themselves
structures, are skipped.

Documents have no functions, classes, or calls, so they get neither of the
code tiers above and are absent from call-graph analyses such as dead-code
detection. Markdown files still receive the `File` node every indexed file
gets, so a base install without the grammar simply indexes them as files.

A document's qualified name keeps its extension, so `docs/guide.md` becomes
`<project>.docs.guide_md`. The suffix is part of the name because both `.md`
and `.markdown` are handled here, and dropping it would merge `guide.md` and
`guide.markdown` onto one `Module` node along with any identically-named
sections. A graph indexed before document support existed holds no `Section`
nodes at all, and any document `Module` it holds carries an unsuffixed name,
so a saved query written against the old names stops matching once the graph
is rebuilt. An incremental sync will not move it: `.md` files were already
hashed before this tier existed, so `--update-graph` sees them unchanged and
skips them, leaving the graph exactly as it was. Rebuilding needs
`cgr start --clean --update-graph`: `--clean` on its own wipes the database,
clears the embeddings, drops the hash cache and returns without indexing
anything, so it would leave you with an empty graph rather than renamed
document modules. Both flags together wipe and then re-index in one pass —
and because the wipe drops the hash cache, the re-index treats every file as
new, which is what re-emits the documents under their suffixed names. Note
that the wipe clears **every** project in the shared graph, so run it only
when that graph holds just this repository.
Requires the `treesitter-full` extra.

The wipe is needed there because that case *renames* existing nodes: the old
unsuffixed document modules have to go, and re-parsing alone would not remove
them. A change that only *adds* edges does not need it. Enabling a capture
group is the common example -- `CGR_CAPTURE=io` on an indexed project: the
hash cache keys file contents and every file is unchanged, but the capture
selection is part of the parser fingerprint, so the next `--update-graph`
sees the mismatch, ignores the cache for that run, re-parses every eligible
file of this repository once (excluded and ignored files aside) and emits
the newly enabled edges, then rewrites the
`.cgr-hash-cache.json`, `.cgr-dir-mtimes.json` and `.cgr-parser-fingerprint`
stamps; every other project in the shared graph is untouched, and the run
after parses nothing again (issues #1630 and #1977). The warning it logs says
what such a re-parse cannot do: it removes only what a re-parsed module
DEFINES, so a change that renames nodes still needs the wipe above.

## Jupyter Notebooks

The code cells of a Python notebook (`.ipynb`) are indexed as one Python
module, so the functions and classes they define, and their imports and
calls, are in the graph as a `.py` file's would be. A notebook that imports
and calls `pkg.data.load` is one of the rows
`cgr graph callers <project>.pkg.data.load` answers with, and a private
helper that only a notebook calls is not reported by `cgr dead-code`.

- **Module name.** The module keeps its extension:
  `notebooks/analysis.ipynb` becomes `<project>.notebooks.analysis.ipynb`,
  and a function `summarize` defined in it becomes
  `<project>.notebooks.analysis.ipynb.summarize`. No import can load a
  notebook, so the bare name always belongs to `analysis.py` or the package
  `analysis/`, whether or not one exists beside the notebook.
- **Cells.** Code cells are read in order, the way they run from top to
  bottom. Markdown and raw cells are skipped, and outputs are never read, so
  printed results, tables and images add nothing to the graph. Statements at
  the top level of a cell are module-level code, as in a script: a call made
  there is a `CALLS` edge from the notebook's `Module`, which is an entry
  point for dead-code analysis.
- **Lines.** Recorded lines are lines of the `.ipynb` file itself. Jupyter
  writes each line of a cell's source as a separate JSON string on its own
  line, and a definition's `start_line`, a call site's `line`, and `cgr graph`
  output such as `analysis.ipynb:14` point at that line inside the cell.
  Columns are counted in the code line, not in the JSON text around it. A
  cell stored as one string, or a notebook written on a single line, is
  still indexed, but its lines are numbered on from the line where the
  cell's source starts, so they no longer match the file's lines exactly.
- **IPython syntax.** Before parsing, a line that starts a statement with a
  line magic (`%matplotlib inline`), a shell escape (`!pip install ...`,
  `files = !ls`) or a help request (`?obj`) is replaced with `pass`, so it
  hides nothing around it. The same text inside a string, inside brackets or
  after a backslash continuation is Python, as it is to IPython, and is
  parsed as written: a docstring line `%timeit f()` stays in the docstring,
  and a continuation line `%divisor()` stays a modulo and a call. A cell
  magic that runs its body as Python in the kernel (`%%time`, `%%timeit`,
  `%%capture`, `%%prun`, `%%debug`, `%%python`) keeps that body. Any other
  cell magic (`%%bash`, `%%html`, `%%sql`, `%%writefile`, ...) means the cell
  is not Python, and the cell is skipped.
- **Kernel language.** Only Python notebooks are parsed. The language comes
  from `metadata.language_info.name`, or from `metadata.kernelspec.language`
  when that is missing. A notebook that declares neither is read as Python,
  the language of Jupyter's default kernel. An R, Julia or other notebook
  keeps only its `File` node. So does a file that is not one valid nbformat
  4 JSON document: one with a missing `nbformat` or a version other than 4,
  or with anything but whitespace after the document (a merge-conflict
  marker, a second object). A warning names it.
- **Size and opting out.** Only the cells' `source` is decoded: outputs are
  skipped without being decoded, so large embedded images cost a scan of
  their bytes and nothing more. Jupyter's `.ipynb_checkpoints/` copies are
  never indexed. To leave notebooks out entirely, add `*.ipynb` to
  `.cgrignore`.
- **Sync.** A notebook is hashed and re-parsed like any other file, so the
  next `--update-graph` sync, the realtime watcher and the MCP `reingest`
  tool all re-index an edited notebook. On a graph built before notebooks
  were indexed, the first sync after upgrading re-parses every file once,
  because the parser changed, and that indexes the notebooks the graph
  already holds as files.
- **Not covered yet.** The refactoring commands (`cgr rename` and the other
  edit tools) do not rewrite notebook cells. The Jedi Python frontend
  (`PythonFrontend.JEDI`) does not read notebooks, so their calls are
  resolved by the tree-sitter rules.

## Language-Agnostic Design

All languages share a unified graph schema, meaning queries work the same way regardless of language. You can query across languages in the same knowledge graph when analysing polyglot repositories.

![cgr start --update-graph on GoogleCloudPlatform/microservices-demo loading the Python, Java, C#, Go and JavaScript grammars, then cgr graph resolve main and Check returning definitions from Bash, Go, JavaScript, Java, Python and C# files](../assets/demos/language-support.gif)

*Recorded on GoogleCloudPlatform/microservices-demo; the Go warning appears because the go/types frontend needs Go 1.26 and the recording machine has 1.24.*

## Adding New Languages

Code-Graph-RAG makes it easy to add support for any language that has a Tree-sitter grammar. See the [Adding Languages](../advanced/adding-languages.md) guide.

!!! tip
    While you can add languages yourself, we recommend waiting for official full support for optimal parsing quality and comprehensive feature coverage. [Submit a language request](https://github.com/vitali87/code-graph-rag/issues) if you need a specific language supported.
