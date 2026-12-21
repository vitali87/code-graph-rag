# ast-grep language patterns

Basic structural support for a language that has **no tree-sitter `LanguageSpec`**
in cgr can be added with a single YAML file here, instead of a hand-written
tree-sitter traversal. The `AstGrepTier` (`../ast_grep_tier.py`) loads every
`*.yaml` in this directory and, for files whose extension matches, emits
`Module`, `Function`, and `Class` nodes plus `DEFINES` and `IMPORTS`
relationships, using [ast-grep](https://ast-grep.github.io/) patterns.

Patterns emit flat names (`<module>.<name>`) unless a config sets
`scoped_names`. The tier requires the `ast-grep` extra. The COBOL, PL/I, RPG
and Fortran configs use `ast_grep_id` to select dedicated readers in
`../legacy/`. They share declaration placement and import resolution and
report a subset of named calls. Their IDs are excluded from pattern search
because ast-grep has no registered grammar for them.

## Config format

```yaml
language: ruby          # human-readable name, shown by `cgr language list-languages`
ast_grep_id: ruby       # ast-grep language id (see AST_GREP_LANGUAGES)
extensions:             # file extensions routed to this config
  - ".rb"
functions:              # patterns whose match becomes a Function node
  - "def self.$NAME"
  - "def $NAME"
classes:                # patterns whose match becomes a Class node
  - "class $NAME"
  - "module $NAME"
imports:                # patterns whose match becomes an IMPORTS edge
  - "require $PATH"
  - "require_relative $PATH"
```

`extensions` and `ast_grep_id` are required; the rule lists are optional.

## Scoped names

With flat names every definition is `<module>.<name>`, so two definitions of
one name in a file share one node. To keep the full source span of one
function across several matches, use `group_clauses`. The tier combines
matches within their immediate syntax parent before assigning scoped names.
Elixir also keys the group by arity.

`scoped_names: true` names each definition the way the tree-sitter tier names
the same shape, so a language keeps its qualified names if it later moves to
that tier:

| Shape | Qualified name | Defined by |
|---|---|---|
| function in a type | `<module>.<Type>.<name>` (a `Method`) | the type, `DEFINES_METHOD` |
| function or type in a function | `<module>.<function>.<name>` | the function, `DEFINES` |
| type in a type | `<module>.<Outer>.<Inner>` | the module, `DEFINES` |
| second definition of a qualified name | `<qn>@<line>` (`<qn>@<line>_<col>` for a same-line twin) | as above |

Two keys attach members to a type declared elsewhere, the way a Rust
`impl T` block or a Go receiver method does. Both need `scoped_names`:

```yaml
type_extensions:        # declarations that add members to the type they name
  - kind: class_declaration
    has_child: extension           # swift `extension T { }`
functions:
  - kind: function_declaration
    receiver_child: receiver_type  # kotlin `fun T.f()`
```

An extension emits no node of its own. Its members are `<module>.<T>.<name>`,
defined by T's `Class` when the file declares T and by the module otherwise.
Generic arguments and `?` are dropped from the type (`List<T>` -> `List`).

## Rule forms

Each entry in `functions`, `classes` and `imports` is either a **pattern**
(a plain string, as above) or a **kind rule** (a mapping). A rule must set
exactly one of `pattern` or `kind`.

```yaml
functions:
  - "def $NAME"                  # pattern rule
  - kind: function_declaration   # kind rule
```

Prefer a **kind rule** when modifiers or keywords can precede the construct.
A pattern is a fixed shape, so `fun $NAME` matches `fun f()` but *not*
`private suspend fun f()`; both are the same `function_declaration` node, so
one kind rule covers every modifier combination. Prefer a **pattern** when the
language has no dedicated node for the construct (Elixir imports are
generic `call` nodes) or when the value you want is a literal rather than an
identifier (a Solidity import path).

Kind rules take the name from the node's `name` field, falling back to its
first identifier-like child. Optional keys handle the rest:

| Key | Applies to | Effect |
|---|---|---|
| `name_child` | `kind` | take the name from this child kind instead of the default lookup |
| `name_paths` | `kind` | ordered `/`-separated direct-child kind paths, tried when `name_child` has no match; use the first leaf's text, replacing `.` with U+2024 (`․`); no match skips the definition without default lookup |
| `group_clauses` | functions | combine equations in one binding group into a single span |
| `definition_macros` | Elixir `kind: call` | take a name and arity from the first argument of one of these macros |
| `binding_scopes` | `kind` | include enclosing binding names (requires `name_child`, `has_child` and `scoped_names`) |
| `has_child` | `kind` | skip matches with no child of this kind |
| `name_head` | `pattern` | keep only the leading identifier of the capture |
| `receiver_child` | `kind` | name the declaration under the type this child names (needs `scoped_names`) |

`has_child` disambiguates a node type that covers several concepts. A Nix
`binding` is a function only when its value is a `function_expression`;
without the guard, every attribute in a set would be emitted as a Function.
Likewise a Haskell type signature (`speak :: a -> String`) parses as a
`function` node, so requiring a `match` child keeps the type variable `a`
out of the graph.

`name_head` trims a capture like `guarded(x) when is_integer(x)` down to
`guarded`. For Elixir, `definition_macros` reads the syntax of the head
directly, including guards, whether the body uses `do:` or a `do` block.

## Metavariable conventions

- Definition patterns (`functions`, `classes`) must capture the name as **`$NAME`**.
- Import patterns must capture the imported path as **`$PATH`** (surrounding
  quotes are stripped automatically).

## Ordering

Patterns are tried in order and **the first pattern to match a source line
claims it**. Put specific patterns before general ones so, for example,
`def self.$NAME` (captures `build`) wins over `def $NAME` (would capture `self`)
for `def self.build`.

## Testing a new language

Write patterns against a snippet first:

```python
from ast_grep_py import SgRoot

root = SgRoot(source, "ruby").root()
for node in root.find_all(pattern="def $NAME"):
    print(node.get_match("NAME").text(), node.range().start.line + 1)
```

Then add an end-to-end test mirroring `tests/test_ast_grep_tier.py`.
