# Rust Rewrite, Phase 4: Python

[RUST_REWRITE_PLAN.md](RUST_REWRITE_PLAN.md) names phase 4 in one line:
"The other languages, one release each: JS/TS, Python, Java, ... Families
move together (JS with TS, C with C++)." [PHASE4_JSTS.md](PHASE4_JSTS.md)
planned the first family. This document plans the second, Python. It
decides:

- where the line between Python and the later phases runs;
- how Python's types are read without a type checker, and what becomes of
  Jedi;
- how module resolution moves, and what it may no longer read of the
  interpreter cgr runs in;
- what phase 3 and the JS/TS port so far taught, and where it changes the
  plan;
- how the default moves and Python's code goes;
- the pull requests in order, and the numbers the default has to meet.

It was written against `main` at `e5d3e0bb8` (0.7.263, December 2026). At
that commit JS/TS's steps 4a to 5 were in review, stacked (#3989, #3990,
#3992, #3994, #4003, #4012). Phase 3's default move (#3970), pass 2 reading
no Go (#3975) and the faster sync (#3977) were open. Its structure follows
PHASE4_JSTS.md. Where this document is silent, that one's rules hold, and
[PHASE3_GO.md](PHASE3_GO.md)'s behind it.

"Python" here is the language cgr indexes: the `.py` and `.pyi` files of a
user's repository and the code cells of a Jupyter notebook. It is not the
language cgr is written in. Where the two meet (the `python` engine of
`CGR_INDEX_ENGINE`, the interpreter cgr runs in), the text says which.

## Where Python's port starts

- **Phase 3 and the first family.**
  - Go runs on Rust in every CI cell (#3966); its definition rows and facts
    come from the engine (#3971, #3972, #3974).
  - JS/TS's steps 0 to 2 are merged: the cache fix (#3979), the REFERENCES
    fix (#3980), the index sections and grammars (#3982), and zustand pinned
    (#3984).
  - JS/TS's steps 4a to 5 read, fold, write rows and facts, and resolve
    modules on the engine under the preview. They are open.
  - JS/TS's step 3, which moves the shared parts out of Go's engine, has not
    been done. The JS/TS engine calls Go's reading (`go::read_head`,
    `go::wide_source`) and Go's row types, and says so
    (`src/engine/js_ts/mod.rs`).
- **The crate.** `cgr-graph-rs` 0.1.52 on `main` is 53,568 lines of Rust:
  - the engine (`src/engine/`) is 38,343 of them;
  - Go's part (`src/engine/go/`) is 26,370: 7,922 in test files, 247
    `#[test]`s.

  On #4012's head the crate is 0.1.54, and JS/TS's part
  (`src/engine/js_ts/`) is 16,228 lines with 107 `#[test]`s, before its
  calls. No Python grammar is compiled in.
- **The grammar on Python's side.**
  - `tree-sitter-python` is a base dependency of cgr (`>=0.25.0`), so every
    install parses Python. `treesitter-full` asks for `>=0.23.6`. `uv.lock`
    holds 0.25.0.
  - The crate already depends on `tree-sitter-python = "=0.25.0"`, as a
    dev-dependency only, for the tests of `grammars/bounded_scanner.rs`.
  - That release depends on `tree-sitter-language` alone (`tree-sitter` is a
    dev dependency), so it needs no shim.
  - Its external scanner writes a 1,025th byte into the runtime's 1,024-byte
    serialization buffer when 511 indentation levels are open with a string
    open (#3831). The parser loader therefore hands py-tree-sitter a copy of
    the package's grammar whose `serialize` is bounded
    (`bounded_scanner_loader`, `cs.BOUNDED_SCANNER_LANGUAGES`).
  - The package's compiled parser is 0.59 MB uncompressed, against Go's
    0.30 MB.
- **What the crate already does for Python.** More than for any other
  language: the bridge's walks were written for Python first
  (INDEXER_RUST_PLAN.md, stages 2 and 4).
  - The scope walks of `py/ast_analyzer.py` (`trees/scopes.rs`:
    `scope_facts`, `inner_scope_only_names`, `names_bound_within`).
  - The local aliases of `py/variable_analyzer.py` (`trees/aliases.rs`).
  - The interface fingerprint's Python flavour and the callable-parameter
    scan (`trees/interface.rs`, `Flavor::Python`).
  - `anchor_hash` and `ast_fingerprint`, for any language.

  Each takes its node kinds from Python's constants (`ScopeRules`,
  `AliasRules`, `InterfaceRules`) and runs on py-tree-sitter's trees through
  `native_trees.py`. None runs on a Python tree of the engine's own yet.
- **What the merge already knows of Python.**
  - `__init__.py` and `__init__.pyi` take their folder's name.
  - A notebook claims a module only when it reads as Python (PHASE3_GO.md,
    section 4). Python's notebook reader decides that for the plan today
    (`_notebook_claims_module`).
  - A `.pyi` stub whose implementation is indexed gets no grammar at all
    (`_route`, `python_stub_has_implementation`, #2445), so it claims no
    module.
- **The selection.** `INDEX_ENGINE_DEFAULTS` holds `python` alone, on Python:
  Python is a family of one. Its name is also an engine's:
  - `CGR_INDEX_ENGINE=python` puts every language on the Python engine;
  - `python=rust` puts the Python language on Rust;
  - the way back, once the default moves, is `python=python`;
  - the preview is `--engine-preview python`.
- **Python on Python today**, measured on this commit:

  | Code | Lines | Functions | Role |
  |---|---:|---:|---|
  | `parsers/py/` (13 modules) | 9,308 | 506 | The type inference engine and its mixins. Scopes and bindings (`ast_analyzer.py`, 2,998). Variables, aliases and operators (`variable_analyzer.py`, 1,397). `with` targets (`with_analyzer.py`, 860). Calls and return types (`expression_analyzer.py`, 803). Flow-sensitive bindings (`flow_bindings.py`, 794). `typing.overload` folding (`overloads.py`, 550). Helpers and the standard library's classes (`utils.py`, 530). The engine (`type_inference.py`, 495). `self` rebinding (`receiver_rebinding.py`, 350). Class-body aliases (`class_aliases.py`, 220). The per-tree definition index (`definition_index.py`, 149). Forward references (72). `match` patterns (66) |
  | `parsers/py_frontend/`, `frontends/python.py` | 281 | 15 | The Jedi frontend |
  | `parsers/python_source_roots.py` | 256 | 15 | Source roots: `src` layouts, nested packages, `[tool.setuptools.package-dir]` |
  | `parsers/notebook.py` | 466 | 30 | A notebook's code cells as the module they make |
  | `dispatch_dependents.py` | 941 | 22 | Change detection's Python rule: the callers a changed class hierarchy rebinds (#3338) |
  | `parsers/handlers/python.py` | 24 | 1 | Decorators |
  | Python's functions in the shared processors | 3,110 | 179 | Imports, star imports and `__all__` (`import_processor.py`, 774). Calls (`call_processor.py` 606, `call_resolver.py` 261). Syntax helpers (`utils.py`, 235). Definition extras (enum members 151, fields 119, constants 83, parameters 74). PEP 263 decoding (`utils/source_encoding.py`, 148). Type facts (95). The updater's Python steps (`graph_updater.py`, 84). The standard library's paths (`stdlib_extractor.py`, 83). Parents (`class_ingest/`, 123). The interface fingerprint (58). Stubs (`path_utils.py`, 52). Then anchors, type inference, export detection and manifests |
  | Python's functions in the I/O group's passes | 1,757 | 99 | Flows (`flow_access/processor.py`, 1,184). I/O access (`io_access/extract.py` 248, `py_handles.py` 231 of its 463, `processor.py` 67, URL folding 27) |
  | Python in the edit tools | 2,841 | | `editing/pyi_stubs.py` (1,966), and the functions named for Python in `file_ops.py`, `move.py`, `rename.py`, `crud_shared.py`, `imports.py` and others (875) |
  | Python in the analyses | 2,322 | | `unresolved_references.py` (2,064), `structural_delta.py` (179), `trace/`, `dead_code.py`, `crash_correlation.py` |
  | Python's constants (`constants/ast_python.py`) | 745 | | Node kinds, field names, dunders, `typing` names |

  "Functions in the shared processors" counts the functions and classes
  named for Python, as PHASE4_JSTS.md counted JS/TS's: `py`, `python`,
  `pyi` or `jedi` as a word of the name, a nested one once. The count
  undercounts Python more than any other language. Python was cgr's first
  language, and much of the shared code with no language in its name is
  Python's path. Section 8 measures how much.
- **No type checker; Jedi optional and off by default.**
  - `PYTHON_FRONTEND` defaults to `heuristic`. `jedi` needs the
    `python-semantics` extra (`jedi>=0.19`; `uv.lock` holds 0.20.1).
  - With it on, `_run_python_frontend` runs Jedi in-process at stage 5. For
    each attribute call and each bare call an import binds, it asks
    `jedi.Script.infer`, with a 10 s budget per file.
  - It keeps two facts: the definition the call binds to, keyed by the
    name token's position (`python_call_sites`), and the call sites whose
    callee lies outside the repository (`python_external_sites`). Every other
    type the graph holds is read from the syntax (section 2).
  - The reference graphs, the recorded answers and `scripts/handoff.py`
    index with `PYTHON_FRONTEND=heuristic` (`constants/reference_graphs.py`),
    so nothing pinned covers Jedi.
- **The interpreter cgr runs in.** Python's import pass reads the Python
  that runs cgr. To decide whether `from pkg import name` names a module or
  something defined in one (`stdlib_extractor._extract_python_stdlib_path`),
  it reads:
  - `sys.stdlib_module_names`;
  - the standard library's sources under `sysconfig`'s paths;
  - the standard library's C extensions, which it loads to list their names;
  - the `site-packages` folders of cgr's own interpreter, and the user's
    site.

  Two more lookups run on the interpreter itself:
  - `external_class_members` and `external_stdlib_base_method_names` import
    standard-library modules and read `dir()` of their classes and of the
    builtins;
  - the answers are cached in `~/.cache/codebase_rag/stdlib_cache.json`,
    shared by every cgr process of the user for an hour
    (`IMPORT_CACHE_TTL`), whatever interpreter wrote them.

  So the graph depends on where cgr is installed. Indexed on this commit:

  | Import, written in the user's project | IMPORTS edge goes to | Because |
  |---|---|---|
  | `from loguru import logger` | `ExternalModule` `loguru` | loguru is installed beside cgr |
  | `from notinstalled_pkg import logger` | `ExternalModule` `notinstalled_pkg.logger` | The package is not installed, and a lower-case name is taken for a submodule |

  Python 3.12's standard library also lists 22 modules 3.13's does not
  (`cgi`, `pipes`, `telnetlib`, `lib2to3` and others), and 3.13's lists 12
  that 3.12's does not. By the code, an import from one of them is
  classified differently on the two. This was not run on 3.13 here.
- **Notebooks.**
  - A `.ipynb` file takes the `notebook` route. `notebook.py` turns its code
    cells into the Python module they make when run top to bottom, line for
    line against the file, magics blanked.
  - Pass 2 then parses that source as Python (`_process_notebook`).
  - A notebook with another kernel language, or one that does not read as
    nbformat 4, keeps its File node alone.
  - The module-name plan reads each notebook once to decide its claim. The
    MCP tools' source readers (`utils/source_extraction.py`,
    `utils/char_columns.py`) read notebooks again with the same reader.
- **PEP 263.** A Python file may declare its encoding
  (`# -*- coding: latin-1 -*-`). `grammar_bytes` decodes such a file with
  Python's `codecs` and hands tree-sitter UTF-8, so `def café():` is
  `café`. No other language does this. The JS/TS engine decodes UTF-16 and
  UTF-32 marks only.
- **Python's tests.** Python is the language most tests write.
  - 715 of the 1,655 test files hold Python: they write a `.py`, `.pyi` or
    `.ipynb` file, or name `SupportedLanguage.PYTHON`. They define 11,697
    test functions.
  - 3,092 test functions write Python source in their own body, 2,928 of
    them with no file of another language. JS/TS has 1,437 and Go 594.
  - 66 files are named for Python (882 tests).
  - About 210 test functions in 37 files name Python's own Python state.
    That is the modules under `parsers/py/`, the Jedi frontend, the source
    roots, the Python handler, the Python-named functions of the indexing
    passes, and the processors' Python tables (`python_module_all`,
    `python_call_sites`, ...). Most are in `test_python_source_roots_units.py`
    (48), `test_py_variable_analyzer_unit.py` (33),
    `test_py_variable_analyzer_integration.py` (26),
    `test_python_positional_parameters.py` (10), `test_handlers_unit.py` (8),
    `test_definition_processor.py` (7) and `test_symlink_policy.py` (7).
  - That count is a floor. Python's state is also the shared processors'
    state with no language in its name: 73 test functions that write Python
    reach into `updater.factory`.
- **The pinned repositories.** `pallets/itsdangerous` holds 15 Python files
  (a `src` layout), a 872-line graph and 52 recorded answers. cJSON adds two
  Python scripts.
  - itsdangerous has relative imports, nine `typing.overload` stubs, one
    `TYPE_CHECKING` block, and imports under `if` in a module `__getattr__`.
  - It has no `__all__`, no star import, no stub, no notebook and no
    declared encoding.
- **The evaluations.** Python has more than any other language. Each one
  exists and is type-checked in CI, and no job ran any of them before step 0:
  - L1 structure against a scope-aware `ast` oracle (`evals.cli`);
  - module-load calls (`evals.module_calls`);
  - static calls (`evals.static_calls`);
  - import resolution (`evals.import_resolution`);
  - inheritance and overrides (`evals.inheritance`);
  - instantiation (`evals.instantiation`);
  - cross-file call retrieval (`evals.retrieval`);
  - the L3 execution trace (`evals.l3`);
  - incremental against fresh (`evals.incremental`);
  - JARVIS's 138-program call-graph benchmark (`evals.jarvis_micro`, its
    dataset fetched at a pinned commit).

  Their default target is `codebase_rag`, this repository's own package:
  455 files, 12.5 MB. None took `--preview`.
- **Time** (section 9).
  - A fresh index of django 5.2 (2,818 Python files) takes 156 s, 80% of it
    in the call pass.
  - A sync after one edit of `django/utils/functional.py` takes 274 s:
    1.75 times a fresh index.
  - Jedi, when on, takes about six times as long as the whole index takes
    without it, on the two repositories measured.

## Lessons from phase 3 and the JS/TS port so far

PHASE4_JSTS.md built phase 3's seven lessons into its steps. They hold here
unchanged:

- the engine is the only reader of a file from the step that writes its
  rows;
- one read per file, checked by its digest;
- registration order crosses languages;
- once the analysis is fast, the shared sync is the cost;
- the order of ingestor calls is not the graph;
- a scheduled job may never run;
- stacked pull requests collide on the crate's version.

What follows is what the JS/TS port added while it was being built, and how
each lands on Python.

1. **Cycles and long chains are walked without recursion.**
   - The JS/TS engine walks re-exports on a stack of its own. It remembers a
     walk a cycle cut short only when that cycle stayed inside the walk, so
     converging `export *` paths above a cycle are walked once each, where
     Python's recursion walks them again on every path (06f386281).
   - Its resolver follows a tsconfig `extends` with cycle detection and stops
     past the root.
   - Python's own resolver raised `RecursionError` on an `exports` map nested
     about 1,000 deep, and every importer of the package lost its imports;
     #4012 fixed it in Python first.

   Python's analysis is full of recursion: return types across functions,
   the C3 linearisation, star imports through `__all__`, and alias chains
   (`_MAX_ALIAS_DEPTH = 32`). Two users' issues (#149, #1786) were Python
   recursion limits that stopped an index. On this commit, a chain of
   functions each returning the next one's call, 300 long, ending in `C()`,
   leaves `x = f0(); x.m()` with no CALLS edge. A chain of 100 resolves it
   to `C.m`. `build_local_variable_type_map` hits the interpreter's
   recursion limit and drops the caller's whole type map, logging it at
   debug level only. A Rust walk with its own stack would resolve it, and
   the comparison would report a difference that is Python's bug. So
   step 0 fixes Python first. Every walk of the Python engine keeps a stack
   of its own, from its first pull request.
2. **Memory stays bounded while every file is read.**
   - The JS/TS engine keeps at most one tree per worker alive, counts them
     (`LiveTrees`), and drops each file's bytes once read (78dadfa81,
     06f386281).
   - Python bounds its own AST cache to 1,000 trees and 500 MB of source
     (`BoundedASTCache`) after an index of microsoft/vscode ran out of
     memory at 11.5 GB (#2926).

   Python's call pass needs more than the caller's own tree. Its type
   inference reads other files' trees for what a callee returns, a class's
   members, `self` assignments and properties (`definition_index.py`,
   `_find_function_ast_node`), through that cache. django's 2,818 files pass
   the cache's 1,000 trees, so its call pass parses evicted files again. The
   engine must not hold every tree to answer those reads, nor parse the
   callee's file once per question. Section 3 puts what other files read
   into each file's summary instead.
3. **Large generated files make per-item scans quadratic.** Review of the
   JS/TS engine (e8915b46c) found five scans that cost the square of a
   count:
   - blank lines dropped one at a time from a doc comment (400,000 of them
     took a minute);
   - each object-literal member scanning its siblings;
   - each class reading every capture of the file;
   - each direct export looked up from the end;
   - each `require` re-reading its scope.

   Python has the same shapes, and generated Python is common: protocol
   buffer modules (`*_pb2.py`), Django migrations, vendored parsers, and
   `__all__` lists of thousands. Python's indexer has already met them:
   - #3823 indexed module suffixes;
   - #2919 found 28% of django's index in one namespace test;
   - `_python_dunder_all` keeps a one-slot memo because every definition of
     a file asked again.

   The engine reads each per-file table once, by name. The fuzz targets and
   the generated corpus include a file of each shape, timed.
4. **A file read twice is checked by its digest.**
   - Step 4b kept pass 2's rows for a JS/TS file the engine read with other
     bytes than pass 2 parsed.
   - Step 5 records the md5 of every `package.json` and tsconfig the
     resolver reads, and marks the run's JS/TS files to be read again when
     one changed after the walk hashed it.

   Python's resolver reads files outside the source set too:
   `pyproject.toml` for `package-dir`, `__init__.py` and `__init__.pyi` to
   tell a package, a stub's implementation. A notebook is read for the plan
   and again for pass 2. Each joins the digest check (section 4).
5. **A test that counts what a run did sees the comparison's runs.** Two
   JS/TS tests counted every read of Python's resolver during `run`.
   Under `both` with the preview, the comparison indexes the repository
   twice more inside `run`, and the count tripled (27 against 9, #4012).
   4f4614a58 and e107baaec kept each recorder to the test's own run. Python
   is likely to have more such tests than any other language, since most
   tests index Python. Step 10 finds them by running the preview in `both`,
   and fixes each recorder the same way.
6. **Stacked pull requests share one crate version, and two stacks still
   collide.** JS/TS's steps 4a to 5 were developed stacked from one commit.
   They kept the crate at 0.1.54 across their pull requests, merging `main`
   into each, as PHASE4_JSTS.md section 11 required. Phase 3's own stack
   took the same number independently: #3975 moved the crate to 0.1.53 and
   #3977 to 0.1.54. Whichever stack merges second re-bumps. Python's steps
   keep one number per stack. A step takes its number only when it is next
   to merge, whatever other stack is in review, as the rule already says.
7. **CI time and the API budget are shared.**
   - `both` indexes a repository twice more only when it holds a language
     on Rust (`codebase_rag/tests/engine_modes.py`). The Ubuntu 3.13 `both`
     cells took 26.2 and 28.9 minutes with Go compared (PHASE4_JSTS.md,
     section 7).
   - Python is in nearly every test's repository. Once Python is listed,
     the comparison reaches most of the suite, not the Go or JS/TS tests
     alone.
   - The agents that build the steps share the repository's API budget with
     CI. GraphQL is refused from their sessions, and REST calls count
     against what CI's own jobs need.

   So each step computes its preview count from a local run and posts it in
   its pull request, with the command that made it. A step never re-runs a
   CI job or polls one to read a number. Sections 7 and 10 say how the
   cells are sharded.

## The decisions

| Question | Decision | Instead of |
|---|---|---|
| Where Python ends in phase 4 | Everything that writes Python's definitions, imports, exports, types, inheritance, overrides and calls, notebooks' code cells included, in every capture group but `io` (section 1) | Porting the I/O group's Python flow walk, the deepest the indexer has, or the edit tools |
| Python's types | Ported as Python reads them, from the syntax; no type checker is added (section 2) | Running mypy or pyright while indexing |
| Jedi | Unchanged and off by default: Python runs it in-process at stage 5 and hands its facts to the engine, as the Go helper's facts are handed (section 2) | Porting Jedi, or dropping `PYTHON_FRONTEND=jedi` |
| The interpreter cgr runs in | Neither engine reads it. The standard library's modules, top-level names and class members come from a table generated from CPython releases and checked in; no `site-packages` is read; the shared cache file goes. Python's engine changes first (step 0) | The engine reading whatever Python is installed, or asking Python for each import |
| The grammar | `tree-sitter-python` 0.25.0 compiled into the crate, with #3831's bounded scanner applied to the compiled copy; the Python pins made exact in the base dependencies and in `treesitter-full` (section 3) | Floors that let the two engines parse with different grammars |
| Module resolution | Ported whole into the engine (section 4): relative imports, packages and stub-only packages, source roots, the project-named package, star imports and `__all__`, the module-or-name test | Python resolving imports for the engine past step 4a's bridge |
| The reads | The engine reads each Python file and notebook once, before change detection's dependents and pass 2. It is the only reader from step 4d: properties, rows, facts, the index and the interface fingerprint come from that read (section 3) | Pass 2 or change detection still parsing Python |
| Cross-file type inference | Each file's summary holds what other files' inference reads of it: its functions' return expressions, its classes' members and assignments, its properties. Stage 7 parses no file but the caller's (section 3) | Re-parsing a callee's file during the call pass, as Python's AST cache does |
| The index | Rust's merge holds Python's index and hands it into Python's registries after stage 6, as Go's and JS/TS's | Python's registries as the source |
| The writer | Rust builds the rows; today's ingestor writes them | Rust writing to the store |
| Incremental runs | The engine reads every walked Python file on every run. Nothing of Python is read back from the graph or re-parsed by Python. The dispatch-dependents rule (#3338) moves to the engine (section 5) | Porting the read-back, the import closure's re-parse and `scan_python_classes` on Python's `ast` |
| The I/O group meanwhile | Python's flow, I/O, endpoint and route passes keep running on Python files until phase 5, on py-tree-sitter trees of the crate's grammar, with each caller's facts from Rust (section 6) | Keeping Python's analysis alive for them |
| A production shadow | None. One release with Python on Rust by default and `python=python` as the way back, then the deletion (section 7) | Both engines in production |
| Internals tests | Pinned with `@pytest.mark.index_engine("python=python")`, then rewritten as graph-level tests on both engines or as Rust tests (section 7) | Kept as they are, or deleted |
| A second pinned repository | `python-attrs/attrs` at 25.3.0, recorded on Python first (section 7) | itsdangerous alone, which has no star import, `__all__` or stub |
| When Python's engine steps start | After JS/TS's step 3 has moved the shared engine out of Go's. Python's step 0 and step 2 run now, beside JS/TS's steps (section 11) | Building a third engine on Go's internals |

## 1. Where Python ends in phase 4

As for Go and JS/TS, "Python end to end" means the language's analysis.
That is what the default capture groups (`structure`, `calls`, `types`,
`imports`) and the definition extras (`parameters`, `fields`, `constants`,
`enum_variants`) hold for a Python file or a notebook. The `io` group is
phase 5's, the edit tools are phase 7's, and so are the analyses
(`unresolved_references.py`, `structural_delta.py`, the trace resolver).

| Python today | Phase 4 | Until |
|---|---|---|
| `parsers/py/` | Ported, then deleted, except what other passes import (below) | |
| `parsers/py_frontend/`, `frontends/python.py` | Kept: Jedi stays Python's (section 2) | Phase 8 |
| `parsers/python_source_roots.py` | Ported, then deleted; `unresolved_references.py` calls the engine's through the extension | Phase 7, for that caller |
| `parsers/notebook.py` | Ported for indexing; kept for the source readers (`utils/source_extraction.py`, `utils/char_columns.py`) | Phase 7 |
| `dispatch_dependents.py` | Ported, then deleted (section 5) | |
| `parsers/handlers/python.py` | Ported, then deleted | |
| Python's functions in the shared processors and the updater | Ported, then deleted | |
| The shared code Python files run, with no language in its name (function and class ingest, the generic call resolution, imports, docstrings, export detection, type facts, overrides) | Ported for Python. What Go's and JS/TS's engines port is reused (section 3). Python's copy stays for the languages still on it | Each language's move |
| `stdlib_extractor.py`'s Python part (lines 31 to 560, and `_extract_python_stdlib_path` and its helpers) | Replaced by the generated table in step 0 for both engines, then ported as a lookup | |
| `constants/ast_python.py` | Moved to Rust, each node kind and field checked against the compiled grammar | |
| Python's tables in the I/O group's passes (`flow_access`, `io_access/py_handles.py`, `endpoint_prefixes.py`, route decorators) | Kept; they read Python's facts from Rust (section 6) | Phase 5 |
| What the I/O group imports from `parsers/py/`: `under_type_checking` and `case_always_matches` (`flow_access/processor.py`) | Moved into `flow_access/` | Phase 5 |
| What the shared passes import from `parsers/py/`: `local_names`, `names_bound_within` (`interface_fingerprint.py`); `names_bound_more_than_once`, `own_scope_names` (`type_inference.py`) | Moved beside the fingerprint and the type inference, and kept while other languages' passes call them. Section 8 measures them: 610 lines of `parsers/py/` run for Go or JS/TS files | The last language that calls them |
| What the edit tools and analyses import: `overload_stub_names` (`editing/rename.py`), `_overload_stubs` (`editing/crud_shared.py`), `sole_bound_call` (`structural_delta.py`, 32 lines) | The first two through the extension, from the Rust port; `sole_bound_call` moved into `structural_delta.py` | Phase 7 |
| `[[string_calls]]` dispatchers on Python files (`string_call.py`) | As for Go: the engine's call pass reads the dispatchers' strings (`engine/string_calls.rs`, `go_engine.string_call_names`) and emits their edges | Phase 4, with the calls |
| `pyproject.toml`, `setup.py` and the requirements files as dependency manifests (the `manifest` route) | Unchanged | Phase 5, with the other manifests |
| `editing/pyi_stubs.py`, the Python edit tools, `unresolved_references.py`'s own Python readers | Unchanged: they parse with py-tree-sitter and read the graph | Phase 7 |

So no Python indexing is left in Python once phase 4 ends, except two
things. Jedi stays, as a frontend, as the Go type checker stayed a Go
program. A few scope helpers stay, moved out of `parsers/py/`, while other
languages' passes still call them. `parsers/py/` itself goes.

## 2. Python's types without a type checker

Nothing type-checks Python while indexing. What the graph holds of
Python's types is read from the source by `PythonTypeInferenceEngine` and
its mixins, the Python functions of `parsers/type_inference.py`,
`parsers/type_facts.py` and the call processor. The port reproduces them
rule for rule:

- **Annotations.**
  - Parameters, variables, class-body fields and returns.
  - Forward references read as the names they quote (`n: "Node"`,
    `forward_refs.py`, #2837).
  - `Optional[T]`, `Union[T, None]` and `T | None` reduced to `T`
    (`reduce_optional_annotation`).
  - Unions kept as their members (`python_union_members`).
  - `from __future__ import annotations` and `TYPE_CHECKING` blocks deferring
    what an annotation runs (`under_type_checking`,
    `unrun_annotation_spans`).
- **Values.**
  - Constructor calls and factory returns, through the callee's return
    statements (`_get_function_return_type_from_ast`,
    `_analyze_method_return_statements`).
  - Literals as their builtin types (`python_literal_text_type`: `"-".join`
    is `str.join`).
  - Container element types for `for` targets and comprehensions.
  - Operators through their dunders, `__radd__` included (`_DunderLookup`).
  - Properties as their getters' return types.
  - `with` targets as what `__enter__` returns, or what a `@contextmanager`
    yields (`with_analyzer.py`).
- **Scopes and bindings.**
  - The scope walks the bridge already runs (`python_scope_facts`).
  - Walrus targets, `match` captures and comprehension scopes.
  - Local aliases (`resolved = target or Path(x)`, `python_local_aliases`).
  - Flow-sensitive bindings per call, after JARVIS (`flow_bindings.py`): a
    rebinding on one path replaces an earlier one on that path, and paths
    join where control flow does.
  - `self` rebound in a method (`receiver_rebinding.py`, #2620).
  - Class-body aliases (`run = _plain`, `class_aliases.py`).
- **Classes.**
  - Instance attributes from `self.x = ...` in any method, and `__slots__`.
  - Constructor parameters of NamedTuple and dataclass bodies
    (`_ctor_params`, `record_callable_field_binding`).
  - The method resolution order: C3, with breadth-first order where C3
    refuses. There are two C3s, `CallResolver._c3_mro` (re-exports
    followed) and `PythonVariableAnalyzerMixin._get_c3_mro` (depth capped
    at 32). Each is kept where it is used, unless step 0 finds a reachable
    case where they differ.
  - Protocols and their structural conformers, and `self.M()` dispatched to
    subclass overrides (`protocol_dispatch_targets`, `self_dispatch_targets`:
    Python's alone).
- **The standard library.**
  - Builtin and standard-library classes' members, to tell an inherited
    attribute from a missing one (`external_class_members`).
  - The standard-library methods a subclass overrides
    (`external_stdlib_base_method_names`, for `is_external_override`).
  - Both come from the table below from step 0.
- **Type facts.** Each function's and method's annotation spans for RETURNS
  and ACCEPTS, with `typing`'s subscripts masked (`_extract_python_type_facts`,
  `_mask_python_special_subscripts`). Each parameter's and field's type for
  OF_TYPE, as #3974 did for Go.

Python's return-type inference is lazy and recursive. A caller's question
asks the callee's return statements, which may ask another callee, or the
class of a `self.x`, which asks what was assigned to it. The answers are
memoised per run. A cycle used to be cut by answering None for a question
already open, and an answer computed under a cut was memoised too, so in a
cycle of return types the answer depended on which function was asked first.
The engine resolves calls on many threads, each with its own caches, and must
answer as Python does. Step 0 settled the rule, in
`codebase_rag/parsers/py/answers.py`:

- A question in no cycle is answered from final answers alone.
- A cycle's questions are answered together, in rounds. In the first round
  none of them knows anything of the others. Each later round asks again those
  that asked for an answer which changed, until none does. An answer once
  given stays, and a table of types by name keeps each name it knows.
- Memoising only the answers whose walk met no open cycle, as the JS/TS
  re-export walk does, is not enough here. `def a(): return b() or C()` with
  `def b(): return a() or D()` still gives both functions the answer of the
  one asked first.
- Where an answer decides which question comes next (`x = a()`, then
  `x.b()`), the start can also decide what belongs to the cycle. So a cycle is
  always entered from its least question, by kind and then by name.
- Questions wait on a stack of their own. Past a dozen inside one another the
  next is put off, the interpreter's stack is unwound, and the ones that
  waited are asked again once it has its answer (lesson 1).

The engine follows the same rule with the same entry question.
`test_python_type_answers.py` asks generated cycles in many orders.

### Jedi

Jedi is a Python library: it needs an interpreter with the packages it
infers from, so it cannot move into the Rust program. The decision mirrors
the Go type checker's in phase 3: the analyser stays, its driver keeps its
protocol, and the engine joins its facts.

- **While Python is the shell** (until phase 8), Python runs Jedi as now:
  in-process, at stage 5, over the files the walk parsed, under the same
  per-file budget and the same resets. With Python on the engine, the files
  are those the engine read. The facts reach the engine before stage 7 as a
  `SemanticFacts`, keyed as the Go helper's are (file, line, byte column of
  the name token, name). The call pass takes the exact callee first, and an
  external site suppresses the name-trie fallback, as for Go.
- **Its cost.** Jedi is the index when it is on. On this commit it took
  4.97 s of itsdangerous's 5.8 s fresh index, against 0.75 s with it off,
  and 23.7 s of flask's 28.7 s, against 4.1 s. With Python's analysis in
  Rust it is nearly all of a Jedi index. It runs on Python's thread while
  the engine extracts on its pool without the GIL, as the Go helper runs
  beside the extraction.
- **The fingerprint.** With Jedi on, a changed Python file's callers
  re-parse whatever its interface fingerprint says
  (`_semantic_frontend_languages`), since Jedi infers from bodies the
  fingerprint leaves out. The engine keeps that rule.
- **Phase 8**, when the shell leaves Python, decides whether Jedi runs as a
  helper process where a Python interpreter is found, as
  RUST_REWRITE_PLAN.md's table says. Its facts' shape is the helper's
  protocol already, so the engine does not change then.
- **Gates.** The reference graphs and answers stay on `heuristic`. Jedi is
  compared live: `scripts/handoff.py compare` runs each pinned Python
  repository with `PYTHON_FRONTEND=jedi` on both selections, as it runs Go
  with the type checker (section 7).

### The interpreter cgr runs in

The Rust program has no interpreter to read, and the graph should not
depend on one anyway. The same repository gives a different graph:

- in a `uv tool` install and in a checkout with other packages beside cgr;
- on Python 3.12 and on 3.13;
- within an hour of another cgr process that cached other answers.

Step 0 changes Python's engine first, so the reference graphs and answers
record the new behaviour before any Python code moves.

- **The standard library becomes a table.** A script
  (`scripts/generate_python_stdlib.py`) generates it from each CPython
  release cgr supports and it is checked in
  (`codebase_rag/parsers/py_stdlib.txt`). Today that is 3.12, 3.13 and 3.14
  (`requires-python >=3.12`). It holds:
  - every module's name, C extensions and other platforms' modules
    included, and the few names a package binds to something else than its
    submodule (`unittest.main`). What a path names is its module when the
    table has it, else something its parent defines, so a module's other
    names need no line;
  - each builtin class and each class of a public module, private ones like
    `argparse._SubParsersAction` included: its bases, the names its body
    binds, and the other paths it is imported by.

  A module or class is in the table if any of those releases has it, a class
  with the bases of the newest that does and the names of all of them. Both
  engines read the same table. It is 367 KB, 82 KB compressed, and read in
  10 ms.
- **No `site-packages` is read.** A third-party import is classified by the
  rule an uninstalled one meets today: a name that starts upper-case is
  something its module defines; any other name is a submodule. That moves
  `from loguru import logger` from `loguru` to `loguru.logger` for a user
  who has loguru installed beside cgr. It is a graph change, announced in
  the release that makes it. A third-party package vendored into the
  repository is first-party and unaffected.
- **The cache file goes.** `~/.cache/codebase_rag/stdlib_cache.json` and
  `IMPORT_CACHE_TTL` are deleted with the lookups they cached.

Section 13 asks a maintainer to confirm the second point. It changes what
some users see, and the alternative keeps the graph dependent on the
installation.

## 3. The Rust Python engine, stage by stage

The engine runs Python's part of stages 2 to 8 of `GraphUpdater.run`, as
it does Go's and JS/TS's. Once `python` resolves to `rust`, `_route` sends
each Python file of the tree-sitter tier and each notebook to the engine.

| Stage | Python today | The Rust engine | Hands to the next |
|---|---|---|---|
| 2. Module resolution's inputs | `discover_python_source_roots`, `repo_is_package` and the project-named package, once per updater (`ImportProcessor.__init__`) | Read on every run before pass 2 (section 4) | The source roots and layout facts, with their digests |
| 3. The read | (none: pass 2 reads) | Every walked Python file and notebook read once on the pool, decoded as PEP 263 says, summarised, its tree dropped | One `FileSummary` per file, with its interface fingerprint |
| 3. Change detection, Python's part | The shared rules. The interface fingerprint of each changed file, parsed in Python (`_source_interface_fingerprint`). The dispatch dependents, from the changed files' bytes through the standard library's `ast` (`scan_python_classes`) and the old graph. The import closure re-parsed on a sync | The fingerprints and each changed file's classes from the read; no read-back (section 5) | The Python files to write rows for |
| 4. Extraction | `definition_processor.process_file` (notebooks through `_process_notebook`), `_reserve_python_class_qns`, `folded_overload_stubs`, `function_ingest`, `class_ingest`, `_parse_python_imports`, `export_detection` | Done at the read | (in the summary) |
| 4. Registration | Pass 2's walk-order loop | Each Python file registers at its own slot in pass 2's loop, from the engine's read | Python's names for the other languages' files, unchanged |
| 4. Merge | Registration as pass 2 walks | The walk-order fold, with Python's sections | Python's project index |
| 5. Jedi | `_run_python_frontend`, when on | Unchanged, Python's (section 2) | Exact and external call sites |
| 6. Deferred definitions | The deferred parent links (`resolve_deferred_parent_links`) | The same in the fold | The complete index; definition rows |
| 6. Overrides | `process_all_method_overrides`, with Python's MRO shadow overrides (`_process_mro_shadow_overrides`) and external standard-library bases | The same walk over Python's classes, which Python's pass then leaves alone | OVERRIDES rows |
| 6. Hand-back | (registries filled in place) | Python's index written into Python's registries and the import processor's Python tables | What Python's later passes and `index.txt` read |
| 7. Calls | `collect_callable_field_bindings` over every file, its finalize, then `process_calls_in_file` for each Python file | The pre-pass over every Python file, its finalize, then every re-parsed Python file on the pool against the read-only index | CALLS, INSTANTIATES and REFERENCES rows; deferred IMPORTS; the callers' facts for section 6 |
| 8. After calls | IMPORTS flush, unresolved references, the callable flow's finalize, `finalize_dispatch` | The same, for Python | Rows, Module properties |

### The grammar

The pins change as AGENTS.md's "Bumping a compiled grammar" asks:

- `tree-sitter-python = "=0.25.0"` moves from the crate's dev-dependencies
  to its dependencies, and joins the fuzz workspace;
- `GRAMMARS` gains `python`, with the crate's `HIGHLIGHTS_QUERY` and an entry
  point that returns the bounded copy;
- the Python pins become `tree-sitter-python==0.25.0`, in the base
  dependencies and in `treesitter-full`, which today ask for floors of
  0.25.0 and 0.23.6;
- `test_grammar_pins.py`'s `COMPILED` gains it.

The compiled grammar has the same scanner as the package's, so the engine
parses with the bounded copy `bounded_scanner.rs` makes, as the parser
loader does. Each of the two has a copy of its own, since a scanner's
`serialize` is not told which grammar it runs for. Under the preview the
loader hands py-tree-sitter the crate's grammar, as it does Go's and JS/TS's
(`crate_grammars.engine_languages`), which is the bounded copy already. The modifiers (`async`) and decorators are read with a highlights
query: the grammar's `HIGHLIGHTS_QUERY` and the repository's
`queries/highlights/python.scm`. For a language the engine indexes, the
first part already comes from the crate's copy (`_highlights_source`), so
both engines read one query.

### The read

- **Reading.** Every walked Python file and notebook is read once on the
  pool, with its md5 recorded beside its bytes for the digest check. A
  `.pyi` stub with an indexed implementation is not read, as `_route` gives
  it no grammar today. Each worker keeps one `tree_sitter::Parser`. A tree
  is dropped once its summary is made, and at most one per worker is alive
  (lesson 2). Parsing all of django's 2,818 files takes 2.16 s on one core
  with py-tree-sitter, 1.4% of its fresh index. RUST_REWRITE_PLAN.md
  measured django's 2,818 files at 1.75 s to parse in Rust on one core, and
  0.64 s to parse and visit every node on four Rust threads.
- **Decoding.** A file declaring a non-UTF-8 encoding (PEP 263) is decoded
  as `grammar_bytes` decodes it. A cookie is normalised as
  `_normalize_python_cookie` does, and a UTF-16 or UTF-32 cookie is refused
  as CPython refuses it. The engine needs:
  - each single-byte codec Python knows, as a 256-entry table generated from
    Python's `codecs` and checked in;
  - every other codec the reader accepts today, which is any that
    `codecs.lookup` resolves and that decodes ASCII as ASCII: Shift JIS,
    EUC-JP, GBK, GB18030, Big5, EUC-KR, CP932, CP949, CP950, Big5-HKSCS,
    EUC-JIS-2004, EUC-JISX0213, GB2312, Johab, the ISO-2022-JP family and
    the rest that check lets through. For these the I/O layer decodes the
    bytes with Python's own codec, under the GIL, once the pooled read has
    them, and hands the engine the text. So does a file its codec cannot
    decode, or a declaration the reader warns about.

  This plan first gave the common multi-byte codecs to `encoding_rs`. Step 3
  compared the two on every sequence of one and two bytes: only CP949 is the
  same. Shift JIS, EUC-JP, GB18030 and Big5 read bytes Python has a
  character for as another one (the wave dash is a full-width tilde there),
  and GBK and EUC-KR read thousands of sequences Python refuses. So the
  crate would add nothing.

  So every file the reader decodes today, the engine decodes the same, and
  none depends on the per-file fallback (below) for its rows when that
  fallback ends at step 4d. A test enumerates every codec that passes the
  reader's check and holds the engine's decoding of a sample to Python's.
  Latin-1 is decoded as Latin-1, never as windows-1252, which the WHATWG
  labels give it.
- **Notebooks.** `notebook.py`'s reader is ported. It skips outputs,
  attachments and metadata token by token without decoding them, blanks
  line magics and cell magics, keeps each code line on the line of the JSON
  string that holds it, and refuses a notebook of another kernel language.
  Its cases (`test_notebook_reader.py`, `test_jupyter_notebooks.py`) become
  Rust tests. The read decides the plan's notebook claims, so the plan no
  longer asks Python's reader.
- **What a summary holds**, in pass 2's order
  (`definition_processor._process_file`):
  - the Module with its docstring, and the module-level constants when
    their group is on (`python_declared_constants`);
  - every class's qualified name reserved before any function, so a
    function cannot take a class's plain name first
    (`_reserve_python_class_qns`, #2621);
  - the imports (section 4): plain, aliased, from-imports, relative
    imports, star imports, each with its site, its scope (function or
    `TYPE_CHECKING`) and whether it is conditional; the rebinds
    (`try: import tomllib` / `except ImportError: import tomli as
    tomllib`, #2360); the module's `__all__`; the binding order;
  - `typing.overload` stubs folded into the implementation that follows
    them (`folded_overload_stubs`, #2590);
  - every function, then every class with its methods, nested definitions
    included, as `_ingest_all_functions` and `_ingest_classes_and_methods`
    order them;
  - each definition with every property the graph holds for it:
    - name, positions and `name_start_*`;
    - `docstring`;
    - `is_exported` (`_python_exported`: a module-level or class member not
      nested in a function, a dunder, a public name, or a name `__all__`
      lists);
    - `modifiers` (the highlights query), `decorators`
      (`PythonHandler.extract_decorators`), `param_types`,
      `positional_params`, `return_type`;
    - `anchor_hash` and the AST fingerprints, from the existing Rust walks;
  - the Module's `interface_fingerprint`, from `trees/interface.rs` on the
    engine's own tree;
  - each class's bases as written, with their sites, and its class-body
    aliases and non-method members (`_python_member_aliases`,
    `_python_non_method_members`);
  - Python's enum members (`is_python_enum`), fields (`self` assignments,
    class-body annotations, `__slots__`) and parameters, when their groups
    are on;
  - the type facts and IMPORTS entries with their sites, as #3974 hands
    Go's;
  - what other files' inference reads of this one (below).
- **What other files read.** Python's type inference reads a callee's
  definition by name in the callee's file (`PythonDefinitionIndex`). So each
  summary carries, per function and method, what its return statements
  return. That is the expression's shape: a call with its callee's text, a
  name, an attribute chain, a literal's builtin, a constructed class. The
  summary also carries each class's `self` assignments and annotated
  members, and its properties' returns. All are recorded as the syntax
  gives them, not resolved. Stage 7 resolves them against the index, with
  the same memo and cycle rule as Python's (section 2), so it never parses
  another file. If a rule turns out to need more of a callee's body than
  the summary holds, the summary grows. Parsing callees during the call
  pass is not the fallback.
- **Constants.** `constants/ast_python.py` becomes Rust constants. A test
  asks the compiled grammar for each (`id_for_node_kind`,
  `field_id_for_name`), so a name the grammar lacks fails the build's tests
  instead of matching nothing.

### Registration and the merge

Each Python file registers at its own place in pass 2's loop, as Go's and
JS/TS's do, so a later file of another language takes the plain or `@line`
name it takes today. The fold fills the sections phase 3 filled for Go,
with Python's rules:

- **Classes before functions**, per file (above).
- **Folded overloads.** A stub folded into its implementation registers
  nothing. A Protocol's stubs, with no implementation, keep their nodes.
- **A stub-only module.** A `.pyi` with no implementation indexed is a
  module like any other. One beside an indexed implementation is not read.
- **Python's tables**, keyed by module and filled in walk order:
  - `python_module_all`;
  - `python_binding_order`;
  - `python_import_rebinds`;
  - `conditional_imports`;
  - the displaced eager imports;
  - the class-body aliases.

  A later file replaces an earlier one where Python's dicts do.
- **Held names.** The names other languages hold under a Python module's
  name are handed to the fold first (`Registry::hold`), as Go's and JS/TS's
  are.

### What Python reuses, and what is new

Python is the third language on the engine. It is the first that can be
built on shared parts rather than beside another language's:

| Piece | Built for | Python uses it |
|---|---|---|
| Reading on the pool, the md5 beside the bytes, `read_head`, the UTF-16 and UTF-32 marks | Go (`read_head` and `wide_source` on `main`, `go_read` in #3975), called by JS/TS | As `engine/read.rs` after JS/TS's step 3, plus PEP 263 decoding |
| The walk-order fold, the slot registration, `Registry::hold`, the hand-back | Go, extended by JS/TS for its twins and tables (#3992) | Unchanged, with Python's sections |
| The definition properties: docstrings' shared rules, modifiers from a highlights query, positional parameters, the fingerprint walks | Go (#3971), JS/TS (#3989) | With Python's rules; the fingerprint, scope and alias walks already exist for Python |
| The definition rows and their containment (`go::rows::Containers`, moved there for JS/TS by #3994), the rows gate (`GoRowsGate`; JS/TS needs none, as its pass 2 writes no row), the facts gate | Go (#3972, #3974), JS/TS (#3994, #4003) | The facts gate as it is; a rows gate only while pass 2 still writes Python's rows |
| The digest check of files read outside the source set | JS/TS (#4012, in review) | For `pyproject.toml`, package initialisers and stubs |
| Bridge, then port, for module resolution | JS/TS (step 4a's bridge, #3990; step 5's port, #4012) | No bridge: step 4a ports what the folders say of a name, and takes the source roots from Python until step 5 finds them |
| The call pass's skeleton: workers, per-worker caches, the site recorder, edge properties, the fan-out over one language's definitions, `last_resolution` | Go; JS/TS's step 3 makes it shared | Unchanged; Python adds its resolution |
| The callable flow's finalize and the sync's flow scan | Go (`calls/flow.rs`; the scan in #3977, in review), JS/TS's step 8 | For Python files |
| The I/O group's view (`engine_io_view.py`) | Go (#3965); JS/TS's step 9 keys it by language | Python's callers (section 6) |
| `--engine-preview`, `index_engine.PREVIEW`, `--preview` in the scripts and evaluations | Go (step 2 of phase 3) | `--engine-preview python` |
| The preview count, posted per pull request | JS/TS (lesson 6 of PHASE4_JSTS.md) | Unchanged |

New for Python:

- extraction for one grammar and notebooks;
- PEP 263 decoding;
- module resolution and the standard-library table;
- star imports through `__all__`;
- overload folding;
- the class-first reservation;
- Python's type inference and resolution: flow-sensitive bindings, the MRO,
  protocols and self-dispatch, `with`, operators, properties, decorators as
  module-load calls;
- the dispatch-dependents rule;
- the callable-field pre-pass for Python.

### Stage 7: calls

Each re-parsed Python file is parsed again on a worker and walked as
`process_calls_in_file` walks it, against the read-only index.

- **The pre-pass first.** `collect_callable_field_bindings` reads every
  construction site that binds a function to a NamedTuple or dataclass
  field, over every Python file of the run, then its finalize, before any
  file's calls resolve.
- **Type inference** (section 2) per caller, each worker with its own
  caches, and the cycle rule step 0 settles.
- **Resolution** (`call_processor.py`'s and `call_resolver.py`'s Python
  functions, and the shared path they fall back to):
  - Jedi's exact or external site first, when on;
  - names a caller binds itself shadowing imports (`python_shadowed_imports`,
    #1907, `python_local_names`, #2666);
  - untyped parameters typed by their name (#2608);
  - `self` and `cls` through the MRO, and dispatch to subclass overrides and
    Protocol conformers;
  - imports followed through re-exports and star imports;
  - module attributes, classes as INSTANTIATES;
  - functions as values (REFERENCES), first-class callables, chained calls,
    and union receivers' views (`_python_union_receiver_views`);
  - bare decorators as module-load CALLS (`_ingest_decorator_calls`), and
    property reads as calls to their getters;
  - context managers' `__enter__`/`__exit__`;
  - the dispatch registry (`HANDLERS = {"k": fn}`).
- **Edge properties.** `line`, `col`, `end_line`, `end_col`, `arg_count`,
  `kwarg_names`, `spread_args` and `resolution`, as the site recorder writes
  them (#1522).
- **After calls.** The deferred IMPORTS edges with their `import_scope`;
  each Module's `unresolved_references`; the callable flow's finalize.

### The rows

As for Go and JS/TS:

- Rust builds the rows. Python's ingestor writes them through the
  `FilteringIngestor` and the capture selection: the definition rows at
  stage 6, the call rows at stage 7.
- Tests that compare ingestor calls compare Python's as a multiset.
- A file whose extraction or resolution fails, by an error or a caught
  panic, is reported as a failing file is now (#3173), and the run goes on.
- A file the engine could not read, read other bytes of, or named otherwise
  than pass 2, keeps pass 2's rows until step 4d makes the engine the only
  reader (#3994's per-file fallback). A file in a codec the engine does not
  decode itself is not such a file: Python's codec decodes it for the
  engine (step 4, decoding), before and after step 4d.
- Every walk keeps a stack of its own, so deep nesting cannot overflow a
  worker's stack: 511 indentation levels, a long `elif` chain, a deeply
  nested expression.

## 4. Module resolution

Python's import resolution reads the disk beside the source set:
`pyproject.toml`, package initialisers, stubs. It also reads the
interpreter's environment, which step 0 removes (section 2). It moves whole,
held to Python's answers by a differential test: step 4a ports what a name
and the project's folders say, and step 5 the walk that finds the source
roots and everything asked once all files are read.

- **Absolute imports** (`_resolve_import_full_name`), first match wins:
  - a name under the project's own name;
  - with the project-named collision handled: django's checkout holds a
    `django/` package, so `django.http` needs the project prefix on top
    (`_project_named_package`);
  - a repository whose root is itself a package (`repo_is_package`), whose
    children import only under its name;
  - a top-level folder, `.py` or `.pyi` at the root (`_is_local_module`, a
    root-level stub counting, #2445);
  - a name a source root maps (below);
  - otherwise external.
- **Source roots** (`discover_python_source_roots`), by a walk of their own
  that prunes `cs.IGNORE_PATTERNS`, dot folders and names that are not
  UTF-8 (#3722):
  - a package whose parent is not one;
  - the children of a `src` folder, namespace packages without
    `__init__.py` included;
  - `[tool.setuptools.package-dir]` in any `pyproject.toml`, read as TOML
    with a BOM allowed, the default `""` remap included.

  Among several roots of one name, the one holding the submodule on disk
  wins, and a sole match is trusted. No `sys.path` change, `setup.py`,
  `setup.cfg` or `.pth` file is read today, and the port reads none.
- **Relative imports** (`_resolve_relative_import`): the dots climb from the
  module, one fewer inside a package's `__init__.py` or `__init__.pyi`
  (`_is_package_qn`, which asks the disk). A climb to the root resolves to
  the project.
- **From-imports.** `from pkg import name` binds `pkg.name`. Whether that is
  a module or a name defined in `pkg` decides the IMPORTS target:
  - the registry first;
  - then the standard library's table (section 2);
  - then the rule for anything else (`_python_unimportable_entity_path`,
    `_python_absolute_fallback`).
- **Star imports.** `from pkg import *` records `*pkg`. What it binds is
  `pkg`'s literal `__all__` when `pkg` has one, or every public name. Its
  place among the module's other bindings is the order they were last bound
  (`python_star_rules`, `python_binding_order`, #2928).
- **`__all__`.** Two readers, which answer two questions, and both are
  ported as they are:
  - `import_processor._python_dunder_all` reads what a star import binds. It
    gives None when the list is built in a way the source does not spell
    out, or changed in a def or lambda body, which may run after any later
    statement (`_LateDunderAll`).
  - `export_detection._python_dunder_all` reads what `is_exported` may
    list. It takes the union of what blocks may add, decodes string
    literals as Python does (`ast.literal_eval`: adjacent literals join,
    escapes decode, `\N{...}` names included), and keeps a one-slot memo.

  The port needs a decoder of Python string literals with Python's escape
  rules, the Unicode names table included. Whether the two readers ever
  disagree on a file both read is a question for step 2's sections, not a
  difference to remove.
- **Scopes of an import.** An import in a function body or under
  `if TYPE_CHECKING:` (typing's, `typing_extensions`', or a module's own
  `TYPE_CHECKING = False`) does not run at import time. Its IMPORTS edge
  says so (`import_scope`, #2685). A function-level import of a name a
  module-level import bound keeps the module-level edge too (the displaced
  eager imports).
- **Conditional imports.** An import under `if` or `try` binds its name on
  some paths only (`conditional_imports`); dead code reads it.
- **Stubs.**
  - A stub-only package (`__init__.pyi`) is a package.
  - A stub beside an indexed implementation shares its module's name and is
    not parsed (#2445). Change detection hands a module between a stub and
    its implementation when either is added or deleted (`_flux_stems_of`).
- **Dynamic imports.** `importlib.import_module("pkg.mod")` and
  `__import__` are calls to external functions today. They make no IMPORTS
  edge, checked on this commit, and the port adds none.

The crate has a TOML writer (`formats/toml.rs`, held to tomli-w) and no
reader. The engine reads `pyproject.toml` with a reader held to `tomllib`
by a differential test, as `state/json.rs` is held to `json.loads`: a file
`tomllib` refuses gives no remap, as it does today. Step 5 decides, by that
test, between the `toml` crate and a reader of the crate's own.

Each manifest and package initialiser the resolver asks about joins the
digest check. One edited between the run's walk and the engine's read marks
the run's Python files to be read again (lesson 4).

One difference was known before the port started, as JS/TS's tsconfig rules
were (#3983, #3985). Python computed these once per updater, when the
factory first built its `ImportProcessor`, and never cleared them:

- the source roots;
- `repo_is_package`;
- the project-named package;
- the `lru_cache`s of the local-module and source-root lookups.

The watcher and the MCP server hold one updater across runs, and kept their
first run's layout after a `src/newpkg/__init__.py`, a root `__init__.py` or
a `package-dir` entry was added. A new updater read the new layout, but its
sync differed from a fresh index too: the files whose imports the change
moves are unchanged, and no edge leads from them to what changed. Of 28
kinds of change tried, 15 left old edges on a new updater, and 25 on a held
one.

Step 0 settled it in Python (#4425), in `parsers/python_layout.py`:

- The layout is one value: whether the root is a package, whether it holds a
  folder with the project's name, the names the root answers for, and the
  source roots. Each run reads it again, and a re-ingest does when a Python
  file, a `pyproject.toml` or a folder at the root came or went.
- A run keeps the layout its graph was written by, in the checkout's state
  directory, one file per project. It is written after the graph is.
- A sync that finds another layout asks which import names moved, and
  re-parses the Python files whose text imports one. It asks the text and
  not the graph's edges, because an import that led to a module the project
  lacks has no edge.
- With no layout kept, or when the project's own name changed its meaning,
  every Python file is re-parsed.

The engine takes the same rule: its layout joins the index's sections, and
the names come from each file's own import section instead of its text.

Two differences between a sync and a fresh index are older than this and are
no matter of the layout. An import that names no module of the project still
finds the only one its path ends like (`_verify_internal_import_target`), and
a second such module, once added, does not make the first one's importers be
read again. And a re-ingest that deletes a package's last file leaves its
Package node until the next sync.

A differential test holds the port to Python while Python's exists. It runs
a generated corpus of layouts against requests from files at every depth:

- `src` folders with namespace children;
- nested packages;
- `package-dir` remaps, the default one included;
- a project-named package;
- a root `__init__.py`;
- stub-only packages;
- same-named roots;
- the requests: relative imports of every depth, absolute, from- and star
  imports, and `__all__` of every shape.

After the deletion its cases stay as Rust tests.

## 5. Change detection and incremental runs

- **No read-back.** On a sync, Python now:
  - reads the registry and class inheritance back from the graph
    (`_rehydrate_registry_from_graph`,
    `_rehydrate_class_inheritance_from_graph`);
  - re-parses the unchanged modules the re-parsed ones import, to restore
    their import maps (`_restore_import_closure`, `_restore_module_imports`);
  - re-reads unchanged callees' trees through the AST cache for their
    return types.

  With Python on the engine, the engine reads and extracts every walked
  Python file on every run, and writes rows for the re-parsed ones only.
  Its index on a sync is then the fresh index's by construction. Parsing
  django's 2,818 files and visiting every node took 0.64 s on four Rust
  threads (RUST_REWRITE_PLAN.md).
- **The interface fingerprint.** Today a changed Python file is parsed in
  Python at stage 3, before pass 2, to compare its fingerprint with the
  stored one (`_interface_stable_modules`). JS/TS files are too; Go has no
  fingerprint. The engine's read runs before that comparison and hands it
  the fingerprint from `trees/interface.rs`, so stage 3 parses no Python
  file. JS/TS's step 8 should do the same for its family; its plan does not
  say so. #3975, which stops pass 2 reading Go, leaves this parse as it is,
  since Go has no fingerprint.
- **The dispatch dependents (#3338).** Python's own rule. A new subclass
  override or Protocol conformer changes the dispatch targets of callers no
  edge connects it to. The updater:
  - scans the changed files' new bytes with the standard library's `ast`
    (`scan_python_classes`);
  - reads the old hierarchy and method sets from the graph;
  - re-parses the files holding CALLS into the targets gained or lost.

  It moves to the engine as Go's same-folder rule did. The new state comes
  from the engine's fresh index of every file, not a second parser. The
  rule's answers come back as `reparse` lines with reason `dependent`. The
  old state is still read from the graph, by the shared machinery that
  stays in Python until phase 5.
- **The shared rules stay in Python** until phase 5: the callers holding
  edges into re-parsed files, the subtree deletion, the capture and restore
  of inbound edges, the callable-flow closure. #3977's fixes apply to them.
  Section 9 measures what they cost on a django sync.
- **The watcher.** `reingest` calls the engine's entry with the changed
  set, as for Go and JS/TS.
- **Module names** are Rust's plan's already (#3973). Notebook claims come
  from the engine's read from step 4.

## 6. What the I/O group reads from Python until phase 5

Python's I/O group is the largest: Python keeps its original flow walk,
where every other language takes the lean one (`process_flow_for_caller`,
#714). With the `io` group on, the call pass runs the I/O access and flow
walks for each Python caller. They read the caller's tree, its local
variable types, its class context, its positional parameter slots, whether
it defers annotations, and the callee `resolve_function_call` binds each
call under it to. The I/O group also reads:

- the route decorators pass 2 queued (`pending_endpoints`);
- every Python module's tree, from which `_emit_pending_endpoints` composes
  router mount prefixes (`endpoint_prefixes.py`, FastAPI's `APIRouter`,
  Flask's `Blueprint`).

Once Python's analysis is Rust's:

- **Trees.** Python parses the Python files these passes need with the
  crate's grammar, through the bounded copy, only with the `io` group on.
- **Callers.** The engine lists each Python caller as it lists a JS/TS one
  (`SpanCaller`): its node's kind and byte span, its qualified name and
  label, and the resolved callee of each call under it, by the call's span.
  `engine_io_view.py` finds the caller by its span in Python's tree of the
  same bytes, and answers `resolve_function_call` for a call of it from that
  table. The walks read the parameters off the tree, and ask of the local
  types and the class only to resolve a call, so neither is handed over.
- **Endpoints.** The engine hands back the pending endpoints in pass 2's
  order. The router modules' trees are parsed by Python for
  `endpoint_prefixes.py`, as now.
- **Dispatchers.** What a module registers for a dispatcher by a string, and
  what it starts by one (`DispatchRegistryProcessor`), is read off the same
  tree, before its callers are walked.
- **Registries.** The hand-back gives them the rest.

Phase 5 removes this view with the I/O group's move.

## 7. Parity, the switch, and the deletion

### The comparisons

- **The `both` cells** compare the file plan, the project index and the
  stored graph on every test whose repository holds Python, once Python is
  in `rust_engine_languages()`. They do so fresh and, through phase 3's
  incremental comparison, after an edit.
- **`index.txt` format version 4** adds Python's sections. Python writes
  them from its tables and Rust from its index:
  - `py_all` (module, the names its `__all__` lists). `__all__ = []` gets an
    empty list, since it exports nothing. A computed `__all__` gets no line,
    as a module without one: both export every public name;
  - `py_binding_order` (module, the names it imports in the order it binds
    them last, a star import as `*<module>`). The star sources are read off
    it, so they need no section of their own;
  - `py_rebind` (module, name, targets);
  - `py_import_scope` (module, name, `function` or `type_checking`);
  - `py_conditional` (module, names);
  - `py_runtime` (module, what its namespace holds once it has run, for each
    way through its branches). The table came after this plan
    (`python_runtime_exports.py`), and what a star import or a re-export
    hands on is read from it;
  - `py_overload` (module, the start bytes of the stubs folded);
  - `py_class_alias` (class, alias, members);
  - `py_non_method` (class, the members its body binds to what is no method),
    which decides whether a call reaches a base's method;
  - `py_source_root` (name, the folders asked for it, in order);
  - `py_stub` (stub, the implementation it yields to).
- **The `rust` cells** (Windows and macOS, 3.13) run Python on Rust with
  every check strict. That exercises case-insensitive file systems (an
  import of `Pkg` finding `pkg/`), Windows paths in source roots and
  `package-dir`, and notebooks with CRLF line ends.
- **The pinned repositories.** `scripts/reference_graphs.py check
  --index-engine rust`, with Python listed, must give itsdangerous's,
  attrs's and cJSON's recorded graphs and answers. `scripts/handoff.py
  compare --engines python,python=rust` must find no difference, with
  `PYTHON_FRONTEND=heuristic` and again with `jedi`.
- **A second pinned repository**, `python-attrs/attrs` at 25.3.0
  (`3dca08ce5bbe673d7df25f44f3dda92505d1043d`): 62 files, 52 `.py` and
  10 `.pyi`.
  - It has two packages in a `src` layout.
  - It has star imports across packages (`attrs.setters` from
    `from attr.setters import *`) into modules with `__all__`, and
    `__all__` in six modules.
  - Nine stubs sit beside their implementations, and one
    (`_typing_compat.pyi`) stands alone.
  - It has decorators and class-body fields throughout, and imports under
    `if` (`if PY_3_14_PLUS: import annotationlib`) and in function bodies.
  - Its graph has 2,132 nodes and 5,633 relationships.

  It covers what itsdangerous does not, and is recorded on Python, after
  step 0's interpreter change, before any Python code moves. It has no
  `TYPE_CHECKING` block, notebook or declared encoding. The tests carry
  those.
- **The preview count.** No nightly job. From step 4, each step's pull
  request runs the preview over every test file that holds Python, with
  Python forced on Rust in `both` mode. It posts the number of differing
  tests and lines, with the command. The number may only fall.

### Python-first fixes the comparison is likely to need

Each lands in Python first, in its own pull request, with a test that fails
first. Four are known before any engine code exists; step 0 lands them.

| Found | What Python does | Why the comparison would find it |
|---|---|---|
| Section 2 | Reads the interpreter it runs in: its standard library, its `site-packages` and an hour-long cache shared across processes | The engine has no interpreter, and the same repository gives different graphs on two installations |
| Lesson 1 | Drops a caller's whole type map when return-type inference passes the recursion limit (a chain of 300 functions on this commit) | The engine's own stack resolves what Python gives up on |
| Section 2 | Memoises return types computed under a cut cycle | The engine's per-worker caches ask in another order |
| Section 4 | Kept a held updater's source roots, package flags and lookups for its life | Python reads them on every run since #4425, and the engine does |

Others are likely:

- the two C3 linearisations disagreeing on a hierarchy only one follows
  re-exports through, or one deeper than 32;
- `__all__` read differently by its two readers where a module mutates it
  in a block;
- iteration orders of sets reaching the graph, which `PYTHONHASHSEED` runs
  already catch for the pinned repositories but not for the tests' snippets.

Each is classed in section 12's table as a Python bug, a port bug or an
accident of Python's.

### Joining `rust_engine_languages()`

`Engine.languages()` names `python` in one pull request, once the preview
count is zero. Every test that reads Python's Python state is marked
`@pytest.mark.index_engine("python=python")` in that pull request, and the
list of marked tests is the work left.

The `both` cells will compare most of the suite, where Go's and JS/TS's
comparisons reached a fraction of it (lesson 7). The pull request measures
the Ubuntu 3.13 `both` cells with Python listed. It shards them so that
none passes 35 minutes, the rule PHASE1_SEAMS.md set, and lists the times.
If JS/TS has split them into three already, Python's step takes them
further.

### The internals tests, rewritten

| Tests | Rewritten as | Against |
|---|---|---|
| The pure functions of `parsers/py/`, the source roots and the notebook reader (`test_python_source_roots_units.py`, `test_py_variable_analyzer_unit.py`, `test_python_definition_index.py`, `test_python_scope_bound_names.py`, `test_py_typing_overload_stubs.py`, `test_notebook_reader.py`, `test_handlers_unit.py`'s Python cases) | Rust `#[test]`s, case for case | The ported functions |
| Module resolution (`test_python_source_root_imports.py`, `test_python_standard_library_imports.py`, `test_stdlib_extractor.py`'s Python cases, `test_python_stubs_and_encodings.py`, the source-root cases in `test_symlink_policy.py`) | Rust tests, and the differential corpus of section 4 | The engine's resolver |
| Tests that read the type inference engine's or the processors' Python state (`test_py_variable_analyzer_integration.py`, `test_python_positional_parameters.py`, `test_python_return_type_inference.py`, `test_python_flow_bindings.py`, `test_definition_processor.py`'s Python cases) | Graph-level tests: index the snippet and assert the CALLS, REFERENCES, IMPORTS, INHERITS or OVERRIDES the graph holds | Both engines, in the `both` cells |
| `test_python_frontend.py` | Unchanged where it tests Jedi; through the engine's entry where it tests the join | Python's Jedi driver, the engine's join |
| Tests that count ingestor calls or Python's reads where Rust's stream differs | The same assertion on the stored graph | Both engines |
| Tests that read the shared registries after indexing Python | Unchanged | The hand-back fills the registries |

Each removed test gets its entry in `removed_tests.toml` naming its
replacements. None uses `obsolete`.

### The gates for moving the default

Python's entry in `INDEX_ENGINE_DEFAULTS` turns to `rust` when all of these
hold:

1. The `both` cells are clean on every test that indexes Python, fresh and
   incremental, and the `rust` cells pass.
2. No test is marked to run Python on Python, but those that look inside
   Python's type inference (step 11), each with its counterpart.
3. The reference graphs and recorded answers of itsdangerous, attrs and
   cJSON are unchanged with `--index-engine rust`. That is three runs, the
   later two at another path under another hash seed.
4. `scripts/handoff.py compare` finds no difference on the two Python
   repositories, with Jedi off and on.
5. The Python evaluations score the same on Rust as on Python, run in
   Toolchain Tests, with the score files in the pull request:
   - the L1 structure, module calls, static calls, import resolution,
     inheritance, instantiation and retrieval evaluations, on the pinned
     checkouts and on `codebase_rag`;
   - `evals.jarvis_micro` on its 138 programs;
   - `evals.incremental` on `codebase_rag`.
6. The engine's output is identical on 1, 2 and every thread, at another
   path and under another hash seed, on the pinned repositories and on
   django.
7. No pinned repository indexes slower on Rust, fresh or after an edit.
   django meets the targets in section 9, on the embedded store.
8. The digest check has never fired on any of the runs above with no edit
   in between.
9. JS/TS's default has been out for a release with no open report of a
   JS/TS difference.

### No production shadow

As for Go and JS/TS: the analysis is nearly all of the index (section 9), so
a shadow would double exactly what this phase makes fast. The release that
moves the default keeps the Python engine one release, with
`CGR_INDEX_ENGINE=python=python` as the way back. It is announced under
breaking changes, with the one re-parse on the first sync that the
fingerprint records.

### The deletion

Once that release is published and no report of a Python difference is
open, one pull request deletes section 1's code and the markers left.
`tree-sitter-python` stays a base dependency, with its exact pin, until
phase 5 removes the grammar packages: the edit tools, the analyses, the I/O
group and the tests load it. After the deletion, `python=python` warns once
and runs Python on Rust, as `go=python` does after phase 3's.

## 8. What the port reaches

The inventory at the top counts the code named for Python. What a Python
index runs is wider. Four Python repositories were indexed on Python under
coverage, with every capture group on: itsdangerous, click 8.2.1, flask
3.1.1 and attrs 25.3.0, 221 Python files between them. A repository holding
only a README and a text file was indexed the same way. Lines of
`codebase_rag` that ran for the Python repositories and not for that one:

| Area | Lines |
|---|---:|
| Python's own modules (`parsers/py/`, `python_source_roots.py`; the notebook reader, the dispatch dependents and Jedi did not run) | 3,548 |
| The shared processors (the rest of `parsers/`, the I/O group and the Markdown tier apart) | 9,301 |
| The I/O group's passes (`io_access/`, `flow_access/`, routes, endpoints) | 1,932 |
| `graph_updater.py` | 211 |
| Everything else (registries, the parser loader, the Markdown tier, the writer) | 955 |
| Total | 15,947 |

The largest shares of the shared processors are:

- `call_processor.py` (2,810) and `call_resolver.py` (1,656);
- `class_ingest/` (847) and `import_processor.py` (668);
- `utils.py` (600) and `type_facts.py` (388);
- `stdlib_extractor.py` (287) and `interface_fingerprint.py` (284);
- `function_ingest.py` (268) and `definition_processor.py` (243).

Python's own modules reach far further here than JS/TS's did. The four
repositories ran 3,489 of the 4,305 statements of `parsers/py/`, 81%,
where four JS/TS repositories reached a third of JS/TS's own code. So for
every line of Python's own code a Python index runs, it runs 2.6 of shared
code, against about five for Go and JS/TS.

The same measurement over uuid and afero (Go) and over body-parser, ky and
zustand (JS/TS), on Python, says how much of the shared path the earlier
ports meet:

- 5,776 of the 9,301 shared lines (62%) also run for Go or JS/TS files;
- 4,844 run for Go and 5,662 for JS/TS;
- the other 3,525 are new to the engine.

The newest of them are the parts no other language reaches:

- the standard library's paths (`stdlib_extractor.py`: 287 lines run for
  Python, 15 for the others);
- enum members (104, none for the others);
- constants (105, 7 for the others);
- Python's import resolution (668 lines of `import_processor.py`, 293 for
  the others).

Of `parsers/py/`, 610 lines also run for Go or JS/TS files: the scope and
expression helpers the shared passes call (section 1's table).

These figures are a floor. Four repositories reach 81% of `parsers/py/`, and
the tests reach further: notebooks, stubs, dispatch dependents and
Jedi.

## 9. Performance

Measured on a 4-core x86_64 Linux container, Python 3.12, this commit:
`GraphUpdater.run` on the embedded store, no embeddings, the default
capture groups, `PYTHON_FRONTEND=heuristic`.

- Fresh indexes are the median of three; django's is one run, repeated once
  as a check (155.6 s against 156.2 s).
- The sync appends one function to one file and syncs, then syncs with
  nothing changed.
- Another session's test run, at a lower priority, shared the machine. The
  process time of each run was within 3% of its wall time, and within 9%
  for the two runs with Jedi.
- Stage times come from timers wrapped round `GraphUpdater`'s methods. The
  scripts are outside the repository.

| | itsdangerous | attrs | flask | click | django |
|---|---:|---:|---:|---:|---:|
| Python files, bytes | 15, 0.06 MB | 62, 0.53 MB | 83, 0.57 MB | 61, 0.61 MB | 2,818, 17.9 MB |
| Functions and methods registered | 107 | 1,051 | 1,411 | 1,327 | 30,533 |
| Rows written (nodes, relationships) | 340, 644 | 2,452, 4,973 | 2,714, 5,525 | 2,267, 6,959 | 60,402, 241,312 |
| Fresh | 0.75 s | 3.69 s | 4.11 s | 4.77 s | 156.2 s |
| Pass 2, definitions (with change detection) | 0.26 s | 1.08 s | 0.81 s | 1.10 s | 23.0 s |
| Pass 3, calls | 0.23 s | 2.23 s | 2.82 s | 3.14 s | 125.4 s |
| The orphan prune | 0.20 s | 0.18 s | 0.20 s | 0.20 s | 0.76 s |
| Sync after one edit | 0.67 s | 4.21 s | 4.50 s | 5.48 s | 273.6 s |
| Files that sync re-parsed | 7 | 29 | 42 | 45 | 1,587 |
| of which change detection and pass 2 | 0.17 s | 1.56 s | 1.52 s | 1.97 s | 142.6 s |
| of those, the subtree deletes | 0.04 s | 0.20 s | 0.26 s | 0.29 s | 15.8 s |
| of which pass 3 | 0.19 s | 2.13 s | 2.26 s | 3.02 s | 120.6 s |
| Sync with nothing changed | 0.08 s | 0.09 s | 0.09 s | 0.09 s | 0.74 s |
| Parsing every Python file, one core | 0.007 s | 0.061 s | 0.062 s | 0.077 s | 2.16 s |
| Fresh, with Jedi | 5.8 s | not run | 28.7 s | not run | not run |
| of which Jedi | 4.97 s | | 23.7 s | | |

The repositories are:

| Repository | Release | Commit | Edited in |
|---|---|---|---|
| `django/django` | 5.2 | `9e7cc2b628fe8fd3895986af9b7fc9525034c1b0` | `django/utils/functional.py` |
| `pallets/click` | 8.2.1 | `fd183b2ced1cb5857784fe7fb22f4982f671f098` | `src/click/utils.py` |
| `pallets/flask` | 3.1.1 | `7fff56f5172c48b6f3aedf17ee14ef5c2533dfd1` | `src/flask/helpers.py` |
| attrs | 25.3.0 | above | `src/attr/_make.py` |
| itsdangerous | the pinned commit | | `src/itsdangerous/signer.py` |

django's checkout also holds 47 JavaScript files, which index on Python in
every run here.

What the numbers say:

- **Python's Python analysis is the index.** Passes 2 and 3 are 95% of a
  fresh django index, the call pass alone 80%. Parsing is 1.4% of it.
- **A one-line edit costs 1.75 times a fresh index.** Editing
  `django/utils/functional.py` re-parses 1,587 of the 2,818 files and takes
  274 s, against 156 s from scratch. A second, instrumented run of that
  sync took 272 s. Of its 142 s of change detection and pass 2:
  - the callable-flow closure took 57.8 s;
  - the subtree deletes took 16.5 s;
  - pass 2's re-parse of the 1,587 files took 16.1 s;
  - the dispatch dependents (#3338, Python's own rule) took 10.8 s;
  - the changed file's pre-parse took 2.6 s;
  - about 37 s is not broken down here.

  Reading the registry back from the graph took 2.0 s after it, and the
  call pass 120.7 s. The closure and the deletes are the shared
  machinery #3977 works on for Go: it changes `callable_flow_scope.py`'s
  settle and how the flow's reads are made. The dispatch dependents and
  pass 2 move to the engine.
- **The small repositories are fixed costs.** The orphan prune alone is
  0.2 s of every one, a quarter of itsdangerous's index.
- **Jedi dominates when on.** On flask it takes 23.7 s, 5.8 times the
  4.1 s the whole index takes without it. With the analysis in Rust it is
  nearly all of a Jedi index, and no target below holds with it on.
- **Memory.** Python's django index held about 1.4 GB resident during its
  call pass, read from `ps`, not a measured peak.

### Recorded again after step 0

The same runs once #4422, #4424, #4425 and #4426 are in, which is the Python
the port is measured against. Medians of three; django's two runs are both
given. The machine ran other work of this project's beside some of them.

| | itsdangerous | attrs | flask | click | django |
|---|---:|---:|---:|---:|---:|
| Fresh | 0.80 s | 4.76 s | 6.07 s | 5.91 s | 187.6 s, 191.5 s |
| of which pass 2 | 0.20 s | 0.90 s | 0.82 s | 0.88 s | 20.5 s, 20.3 s |
| of which pass 3 | 0.33 s | 3.50 s | 4.85 s | 4.60 s | 161.0 s, 165.0 s |
| Sync after one edit | 0.82 s | 5.00 s | 6.20 s | 6.62 s | 208.6 s, 213.2 s |
| of which change detection and pass 2 | 0.20 s | 1.15 s | 1.23 s | 1.37 s | 45.7 s, 46.3 s |
| of which pass 3 | 0.32 s | 3.41 s | 4.54 s | 4.75 s | 155.7 s, 159.9 s |
| Sync with nothing changed | 0.09 s | 0.10 s | 0.10 s | 0.10 s | 0.25 s, 0.21 s |
| Peak resident memory | 187 MB | 274 MB | 286 MB | 298 MB | 1,430 MB |

- **django's sync lost a quarter of its time**, 274 s to about 211 s: change
  detection and pass 2 take a third of what they took. #3977's changes to the
  shared incremental machinery came in between.
- **Pass 3 takes longer than in the first table**, on every repository. It is
  not step 0's doing: on flask, `main` without step 0 takes 5.9 s and 6.5 s
  fresh, #4422 6.5 s and 6.0 s, and #4424 6.0 s and 6.3 s. Whether an earlier
  commit of `main` or the machine is behind it was not looked into. The gate
  compares the two engines side by side, so it does not depend on it.

The gates and the targets, on that baseline:

- **Gate** (section 7): no pinned repository and no run type slower on
  Rust.
- **Target, fresh:** django under 30 s on this container, about 6 times
  faster.
  - The writer stays Python's ingestor at about 30 µs a row
    (PHASE2_FRAME.md, section 9). That is about 9 s of django's 301,714
    rows, the largest part of what is left besides the analysis in Rust.
  - Parsing on four cores is about 0.6 s.
- **Target, sync:** django after the `functional.py` edit under 45 s, about
  5 times faster. Re-reading every Python file is about a second on four
  cores. What bounds the sync is the shared incremental machinery that
  stays in Python until phase 5. With #3977's fixes in, change detection and
  pass 2 together still take 46 s, part of which moves to the engine. If what
  stays passes the target on django, step 8 revisits the target with a
  profile. It does not port phase 5's machinery early to meet it.
- **Medium repositories** (click, flask, attrs): under a second fresh and
  after an edit.
- **Small repositories** keep their fixed costs: start-up, the frame and
  the orphan prune.
- **With Jedi** the gate is only that Rust is not slower; Jedi's own time
  is unchanged.

## 10. CI and fuzzing

No new gating job:

- **Rust Graph Core** runs the Python engine's `cargo test`: the module
  resolution corpus, the notebook reader's cases, the codec tables and the
  grammar checks among them.
- **Wheels** carry one more grammar, about 0.6 MB uncompressed as the
  Python package builds it. `scripts/smoke_wheel.py` gains a check that the
  installed extension parses Python with the bounded scanner, deep
  indentation included.
- **The unit cells.** The Ubuntu 3.13 `both` cells are sharded further in
  the step that lists Python, by their measured time (section 7).
- **Reference Graphs** gains attrs: one more repository in each of its
  checks. `scripts/handoff.py compare` runs the Python repositories with
  Jedi too; the job installs the `python-semantics` extra for it.
- **Toolchain Tests** gains the Python evaluations from step 7, each on
  Python and on Rust, with `--preview` added to them as Go's have it. They
  run on the pinned checkouts and on `codebase_rag`, and the scores are
  diffed. `evals.jarvis_micro` fetches its dataset at the pinned commit,
  through the job's cache.
- **Fuzzing.** Four cargo-fuzz targets join `fuzz_targets/` and the Rust
  job's budget. Each gets a row in `CONTRIBUTING.md`'s table and a seed
  corpus from the Python tests' snippets and the generated shapes of
  lesson 3.
  - `python_extract`: any bytes as a `.py` file. No panic, and the same
    summary on one thread and on four.
  - `python_module_resolution`: any layout of folders, initialisers and
    `pyproject.toml` bytes, and a request. An answer or none, in bounded
    time.
  - `python_notebook`: any bytes as a notebook. A module source or a
    refusal, its lines on the notebook's lines.
  - `python_source_decode`: any bytes with any coding cookie. The
    declaration is the one Python finds, and a decoded text has one
    character for each byte, an ASCII byte its own.
- **Toolchains.** At most one new crate besides the grammar: a TOML reader,
  if step 5 takes the `toml` crate rather than writing one. It would enter
  the licences (`scripts/generate_rust_licenses.py`). Whether it needs a
  newer Rust than `RUST_TOOLCHAIN` is checked in the step that adds it; this
  plan expects not.

## 11. The steps

Each is one pull request unless it names several. Each keeps the whole of
CI green, and none removes, skips or marks a test as expected to fail,
except the rewritten internals tests of step 11, each with its entry in
`removed_tests.toml`. Until step 10 nothing a user or a gating cell runs
indexes Python on Rust: the engine runs only under `--engine-preview
python`.

Every step that changes `rust/cgr_graph_rs/` bumps the crate's version and
the `cgr-graph-rs` floor, as CI requires. A step takes its patch number
only when it is next to merge, in a commit of its own on top. Stacked steps
keep one number between them (lesson 6).

Steps 0 to 2 run now, beside JS/TS's steps. Step 3 waits for JS/TS's step
3. Step 7 waits for JS/TS's step 7, whose call pass it shares.

0. **Python first**, several pull requests.
   - attrs pinned: its entry in `repos.json`, its graph and its recorded
     answers, recorded on Python after the interpreter change below.
     *Worked when:* the reference-graphs job passes three runs alike, with
     no other fixture changed. Done in #4426.
   - The interpreter (section 2). Adds:
     - the standard library's table, generated from CPython 3.12, 3.13 and
       3.14 by a script, checked in, with a test that regenerates it and
       compares;
     - `stdlib_extractor.py`, `external_class_members` and
       `external_stdlib_base_method_names` reading only the table;
     - no `site-packages` read;
     - the cache file and its TTL deleted;
     - a breaking-change note.

     Done in #4422.

     *Tests:* one snippet importing a module only 3.12 has, one only 3.13
     has, and an installed third-party package. Each gives the same graph
     in the 3.12 and 3.13 cells, and with the package installed or not.
     The reference graphs recorded again if they change, with why.
   - Return-type inference without recursion and with the cycle rule
     (section 2), done in #4424. *Tests:* the 300-long chain resolves; a
     cycle's members asked in two orders give one answer.
   - The held updater's layout (section 4) settled with a held-updater
     test and a sync test, Python fixed where they differed. Done in #4425.
   - The Python evaluations take `--preview` and a target, and run in
     Toolchain Tests on Python on the pinned checkouts, numbers recorded.
     Done in #4426: one command (`evals.python_suite`) runs them on one
     index, and `fixtures/python_evaluations` holds the scores CI compares.
     `codebase_rag` itself joins that job once Python is on Rust: with its
     tests it is 2,022 files, which take Python 11 minutes. Its scores then
     were: nodes 37,292 found, 6 too many and 8 missed; module calls 0.928
     precision; static calls 0.999, traced calls 0.972 and overrides 1.0
     recall; imports 0.9999 and instantiations 0.994 both ways.
   - The baselines of section 9 recorded again on the commit those land
     on, so the port is measured against an honest one. Done in #4426.
   - Throughout the phase, a difference the comparison traces to a Python
     bug is fixed in Python first, in its own pull request, with a test
     that fails first.
1. **This document.**
2. **Python's index sections and the grammar pin.**
   - Adds:
     - `index.txt` format version 4 with the `py_*` sections, written by
       Python;
     - the exact pin of `tree-sitter-python` in the base dependencies and
       `treesitter-full`;
     - the crate in `Cargo.toml`'s dependencies and in `fuzz/Cargo.toml`
       (`cargo update -p` in both);
     - an entry in `GRAMMARS` and `COMPILED`;
     - the bounded scanner applied to the compiled grammar;
     - the licences regenerated (`scripts/generate_rust_licenses.py`).
   - Tests:
     - the sections on fixtures: a star import through `__all__`, a
       `try`/`except ImportError` rebind, a `TYPE_CHECKING` import, a `src`
       layout with a namespace child, an overload set, a stub beside its
       implementation;
     - `test_grammar_pins.py` on Python;
     - #3831's 511-level case parsed by the compiled copy;
     - the same bytes at another path under another seed.
   - Worked when: the hand-off check passes on itsdangerous, attrs and
     cJSON, and the reference graphs are unchanged.
   - Done in #4428. Go's recorded answers leave out the file's header, so
     the next version of the format does not touch them.
3. **What Python adds to the shared engine**, after JS/TS's step 3 has
   moved reading, the fold, the properties, the rows and the call
   skeleton out of Go's engine.
   - Adds: PEP 263 decoding in `engine/read.rs`, with the generated codec
     tables; the `python_source_decode` fuzz target. The tables are the ones
     the XML reader already has (`formats/charsets.rs`). Python's own reader
     asks the engine first, so every Python file is read this way at once.
   - Tests: every byte sequence of the single-byte codecs against Python's
     `codecs`; the multi-byte codecs on a corpus;
     `test_python_declared_encoding_readers.py` and
     `test_python_stubs_and_encodings.py` through the engine's decoding.
   - Done in #4441.
4. **Reading, definitions and the merge**, in four pull requests, each
   under the preview, as JS/TS's step 4:
   - 4a, the read and the fold:
     - `src/engine/py/` (`engine/python.rs` is the crate's Python API) with
       reading on the pool and the digest, and the notebook reader;
     - Python's constants checked against the compiled grammar;
     - the extraction with every property computed, the Python sections of
       the fold, and the class-first reservation;
     - what other files read of each file, in its summary;
     - Rust's `index.txt`, and the `python_extract` and `python_notebook`
       fuzz targets.

     Nothing is written from it yet. A bridge was planned for what an
     import means, with Python's import processor resolving each one as in
     JS/TS's step 4a. None was needed: a name and the project's folders
     answer it, so the engine does. It asks Python only where the source
     roots are (`PythonLayout`), which a run finds once, until step 5 ports
     that walk.

     *Tests:* a property test like #3989's
     `test_js_ts_engine_definition_props.py` holds every value to Python's,
     key for key, on 1, 2 and every thread.
     It runs over every Python snippet the tests write, every notebook,
     and a generated corpus that includes lesson 3's shapes. The preview
     count for `definition`, `simple_name`, `module`, `imports`, `inherits`
     and the `py_*` sections falls to zero.

     It lands in slices. The first (#4443) is the read, the Module, the
     functions and the classes with their methods, each with its properties
     and its name: `test_python_engine_definition_props.py` finds no
     difference, and neither does a comparison on 900 files of the standard library and
     installed packages, on 900 of them damaged at random and on 2,000
     generated ones.

     The second (#4444) is the names `__all__` lists and each import
     statement as written: where it stands, its dots, module, names and
     aliases, whether it runs when the module is imported and whether an
     `if` or a `try` decides if it does. `test_python_engine_import_facts.py` finds no
     difference from the functions of Python's import pass, and neither does
     a comparison on 5,900 files of the standard library and installed
     packages, on as many damaged at random and on 110,000 generated ones.
     Only what the tree alone answers is read.

     The third (#4445) is what each import means and what a file's imports
     bind: the target of each name, the order the names were bound in, the
     names bound apart or under an `if` or a `try` alone, and the IMPORTS
     edges with their sites. `test_python_engine_import_tables.py` finds no
     difference from the import processor's tables on projects with source
     roots, moved packages, namesakes of the project and relative imports
     past the root, and neither does a comparison on 58,000 generated files
     and on 18,000 real ones, read as the repositories they are in: django,
     pandas, Superset's Python, this repository, the standard library and an
     environment's installed packages.

     The fourth (#4448) is what a module's names hold once it has run: the
     engine follows its statements in order, each way through the branches,
     loops, `try`s, `with`s and `match`es by itself, as
     `parsers/python_runtime_exports.py` does, star imports and the names
     they may have taken included. `test_python_engine_runtime_exports.py`
     finds no difference from it, and neither does a comparison on 270,000
     generated modules, on 16,000 real files and on 4,500 of them damaged at
     random. Two things changed in both on the way: `type f = ...` and `case
     ... as f` now leave `f` unknown. A loop in a loop is followed once for
     all the rounds that reach it alike: Python takes 30 seconds for 20
     `for`s in each other, in 486 bytes, and twice as long with each more,
     the engine under 0.01.

     The fifth (#4450) is the fold of the names: each file's module is named
     from the claims of the run's whole walk, and the definitions of every
     file are registered in one registry in that order, around the names
     another language or a notebook holds. So a second file of one module
     name, a class kept its name beside a `def`, and a definition that
     shares its name with one of another file are told apart as pass 2 tells
     them apart. A file that cannot be read claims no module, and the ones
     that move up for it are read again under their new names.
     `test_python_engine_fold.py` finds no difference from the run's own
     registry on repositories crowded with such names.

     The sixth (#4451) is where an imported name leads. Once every file is
     named, each import is pointed at a module Python can load, as stage 6 does
     first (`engine::own_language`, one rule for JS/TS and Python), and a name
     is followed through the modules that re-export it, star imports and
     `__all__` included (`py::reexports`), by either of the two rules Python's
     passes ask by: what the imports bind, or what the names hold once the
     module has run. `PythonIndexParts.linked` answers it, and the bases, the
     types and the calls will read it in the engine.
     `test_python_engine_reexports.py` finds no difference from
     `follow_reexports` on 120 generated packages that star-import one another,
     and none was found on the 240,000 names of django, pandas, Superset, the
     standard library and this repository. Python's walk goes through a name
     again for each way that reaches it where star imports run in a circle,
     which doubles with every module of the circle, and stops at the recursion
     limit: the engine gives up after 200,000 names or 330 star imports in one
     another, and the name stays as it is written.

     The seventh (#4453) is the notebook reader: the engine lays a notebook's
     code cells out as `notebook.py` does (`py::notebook`) and reads them as
     any other file, so its names are the engine's own and no longer handed in
     with another language's. `test_python_engine_notebook.py` holds the reader
     to Python's on generated and damaged notebooks, and the tests of the
     definitions, the names and where they lead have notebooks among their
     files. None of 385,000 generated notebooks nor of 181 real ones was read
     differently. The `python_notebook` fuzz target holds each line of code to
     the line it is written on.

     The eighth (#4454) is the classes' bases (`py::bases`), named twice as
     Python names them: by what is registered so far, as pass 2 does
     (`_resolve_python_base_head`), and again once every file is read, as stage
     6 does (`resolve_deferred_inherits`), which gives the INHERITS edges. The
     search of the registry is one for JS/TS and Python
     (`engine::base_search`). `test_python_engine_bases.py` holds both names,
     the order, the edges and their sites to Python's on generated packages
     with star imports, source folders, notebooks and other languages' files.
     24,000 bases of django, pandas, Superset, the standard library and this
     repository, the files of django and Superset damaged at random too, and
     112,000 generated ones had no difference. Only a full index is compared by
     the first name: a sync's pass 2 parses the changed files alone and finds
     more registered while it does, and which name a base keeps without an edge
     can differ then.

     The ninth (#4455) is what a method's row says by more than its file
     (`py::methods`): that it overrides one of a standard library class its own
     extends, which pass 2 marks by the names the bases have then, and that a
     decorator makes it an attribute, which stage 6 finds once every file is
     read (`resolve_python_properties`). The engine reads the library's classes
     from the same `py_stdlib.txt` (`py::stdlib`).
     `test_python_engine_methods.py` holds both marks to Python's on 250
     classes of the library and on generated packages. 380 overrides and 2,500
     properties of django, pandas, Superset, the standard library and this
     repository, the files of django and Superset damaged at random too, and
     4,800 generated ones had no difference.

     Still Python's: where the source roots are, which step 5 moves. The
     engine writes no `index.txt` of its own for Python: the tests above hold
     each of its sections to Python's one by one.
   - 4b (#4459), what contains each Module and definition (`py::rows`):
     CONTAINS_MODULE, DEFINES and DEFINES_METHOD. Stage 6 finds the function
     around a definition by the name that function asked for, which another
     `def` or another language may hold, so the engine builds them once every
     file has registered. With `CAPTURE_FUNCTION_LOCAL_DEFINITIONS=false` the
     methods of a function's classes are left out. *Tests:*
     `test_python_engine_rows.py` counts each such call of a run and holds the
     rows to them, on a fresh index and on a sync. No difference was found in
     185,000 edges of django, pandas, Superset, the standard library and this
     repository, the files of django and Superset damaged at random too, nor
     in 153,000 generated ones.

     Nothing is written from the rows yet. #3994 wrote JS/TS's at this step
     and held pass 2's back in a gate until then, and the gate went two steps
     later, when pass 2 parsed no JS/TS any more. Python's rows are compared
     here and in 4c, and written from 4d on, so they need none.
   - 4c (#4460), what pass 2 holds and writes of each definition besides its
     node (`py::facts`): the type facts of the functions and methods, each
     annotation with the type parameters around it blanked in place, in quotes
     too; the declared types of the parameters, fields and constants; the
     IMPORTS edges; and, for the capture groups that are on, the Parameter,
     Field, EnumVariant and Constant rows with the edges that declare them. The
     rows are built by what builds JS/TS's (`js_ts::facts::Owner`). Whether a
     class is an enum goes by the name pass 2 gives its bases, as in Python's.
     *Tests:* `test_python_engine_facts.py` indexes written and generated
     repositories with the four groups on and holds the engine's lists to the
     run's as the passes after stage 6 read them, entry for entry and in
     order, and each member and edge to the one pass 2 writes. 586,000 entries
     and members of django, pandas, Superset, the standard library and this
     repository, the files of django and Superset damaged at random too, and
     207,000 of generated files had no difference.
   - 4d, in two parts. The first (#4461) fills the run's own tables of its
     Python files from the fold (`python_hand_back.py`), which pass 2 fills
     while it parses and every later pass still on Python reads: the modules,
     the registry's definitions with their marks, where each function starts,
     the import tables, the folded overloads, the parameters a body calls, the
     classes' bases and the route handlers. Step 6 had planned that for the
     import processor. Nothing calls it yet. *Tests:*
     `test_python_engine_hand_back.py` indexes written and generated
     repositories, keeps what pass 2 has filled when the fold is made, fills a
     fresh updater's tables from the fold and holds the two to each other,
     table by table and in order where a table is read in one. 923,000 entries
     of django, pandas, Superset, the standard library and this repository,
     the files of django and Superset damaged at random too, and 336,000 of
     generated files had no difference. Filling django's takes 1.5 seconds.
   - The second part of 4d (#4462): pass 2 parses no Python file under the
     preview, and the run writes the engine's rows and facts. The engine reads
     the files ahead of pass 2, those the run re-parses from the bytes it
     hashed, and pass 2 registers each at its place in the walk from that
     read, as #3975 does for Go, so a file of another language walked after it
     takes the names it takes beside Python's. Stage 6 folds the read, fills
     the run's tables and writes the rows; a run stopped before that writes
     them on its way out. A file the engine could not read, or read other
     bytes of than the run judged it by, is the next run's. The passes that
     still walk a Python tree parse the file when they reach it, from the
     bytes the run hashed. Comparing syncs found two places where filling the
     tables for every module said more than pass 2 does for the ones a run
     leaves alone: a name such a module re-exports looked written past its
     IMPORTS edges, which the run does not write, and a module that is gone
     from the graph came back into the run's.
     *Tests:* `test_python_engine_reads.py` holds the file plan, the project
     index and the graph to Python's line for line, on a fresh index of a
     repository of every kind of file, and on a sync and a re-ingest after
     each of 19 edits, with a new updater and a held one; it counts what pass
     2 parses, holds what it registers to what parsing registers, and edits,
     hides and interrupts between the reads. The suite's own tests of syncs
     and notebooks, compared through `--engine-mode both --engine-preview
     python`, show no other difference. By hand, the fresh graphs of itsdangerous,
     attrs, Superset (43,215 lines) and django (259,690) are the same.
   - What 4d leaves for step 8: change detection parses the files a sync
     re-parses for their interface fingerprint, as it does JS/TS's, and a
     re-ingest is Python's pass 2.
5. **Module resolution.**
   - Adds: what step 4a left of section 4, which is the source roots' walk
     and what is asked once every file is read, the digest of every manifest
     and initialiser asked about, and the `python_module_resolution` fuzz
     target. Python's layout is no longer handed over.
   - Tests: the differential corpus against Python's resolver; Python's
     resolution tests through the preview; django's, attrs's and
     `codebase_rag`'s resolutions equal, by hand, with the times in the
     pull request.
6. **Overrides and the hand-back.**
   - Adds:
     - the override walk over Python's classes, with the MRO shadow
       overrides and the external bases from the table;
     - the dispatch-dependents rule's new half.
   - Tests: OVERRIDES and the `py_*` sections through the preview, at
     zero; `test_dispatch_dependents.py`'s cases through the engine.
7. **Calls**, in four pull requests by resolution family, each with the
   preview count falling:
   - type inference and the local type map;
   - imports, re-exports and star imports;
   - `self`, `super`, the MRO, protocols and dispatch;
   - decorators, properties, context managers, callable fields and the
     dispatch registry.

   With the last: Jedi's facts joined, the call rows, IMPORTS and
   unresolved references, the callable flow's finalize, and the Python
   evaluations on both engines in Toolchain Tests.

   The first comes ahead of steps 5 and 6, which it does not read:
   - Type inference (#4463): the types a caller's variables hold
     (`TypeInferenceEngine.build_local_variable_type_map`), from parameters,
     annotations, assignments, loops, comprehensions, `with`, patterns,
     fixtures and the returns of what the caller calls, with the narrowing of
     guards and the cycle rule step 0 settled. The engine holds a fold with
     the files it read (`PythonLinked`), keeps the trees it parses while it
     answers, and answers the callers of each file on its pool
     (`Engine.python_local_types`). Nothing calls it yet: the resolution
     families that follow do, inside the engine.
     *Tests:* `test_python_engine_types.py` records what Python answers for
     each caller while it indexes and asks the engine the same, on written
     sources whose types are spelled out, the snippets of the suite, generated
     classes that hold, make and return one another, and damaged ones, on any
     number of threads and in any order of asking. A new fuzz target,
     `python_types`, reads, folds and types any bytes. By hand, the types of
     django (32,064 callers), Superset (6,631), attrs, itsdangerous, asyncio,
     rtoml and open-location-code are the same, name by name; django's take
     5.5 seconds on four cores. Comparing found four faults in Python's own
     answers, fixed there first: two classes of one name were asked in an
     order that changed from run to run, a context manager under a star import
     was looked up without the module's rules for stars, one byte that is not
     UTF-8 lost a function all its types, and so did a comma too many in its
     type parameters.
   - What a name means where it stands (#4464): which import binds it there
     (`CallResolver._py_scope_visible_import`), which definitions it may be
     where no one import does for sure (`_py_possible_import_targets`), and
     where an imported name leads (`_resolve_python_direct_target`). Python
     reads this off `ast`'s nodes. The engine has no CPython to parse with, so
     it makes its own nodes from cgr's grammar (`engine::py::statements`), and
     Python now makes the same ones for a file `ast.parse` refuses: in Python
     2 code, a notebook and a file being edited, an import counts from where it
     stands, which until now only a file Python could parse had. The engine
     finds the statements that bind a name by the name, and not by walking the
     module for each call (`engine::py::visible`, asked through
     `Engine.python_imports`). Nothing calls it yet but the tests.
     *Tests:* `test_python_grammar_ast.py` holds the nodes made from the
     grammar to those of `ast`, on each kind of statement and on cgr's own
     files. `test_python_engine_imports.py` asks the engine what the call pass
     asked while Python indexed, and about names drawn at random places, on
     written sources whose answers are spelled out, the snippets of the suite,
     generated files that import, bind and drop a few names over and over, and
     damaged ones. The `python_types` fuzz target asks about the names of any
     bytes. By hand, the answers are the same on django (253,000 questions),
     Superset (75,000), attrs and itsdangerous, and on damaged copies of the
     last three; django's take 2.1 seconds on four cores and 32 in Python.
   - What the name of a call leads to (#4465): `CallResolver`'s rules for a
     Python call (`resolve_function_call`), in their order, with what
     `CallProcessor` records of the caller before (`engine::py::calls`, asked
     through `Engine.python_callees`). This is the second family and the
     third together, and of the fourth what one call's name needs: a
     decorator, a property and a variable that holds something callable. Each
     answer says how sure it is, as the edge will. Nothing calls it yet but
     the tests.
     *Tests:* `test_python_engine_callees.py` asks the engine what the call
     pass asked while Python indexed, in the same order, on written sources
     whose answers are spelled out, the snippets of the suite, generated files
     that call a small library in every way the rules tell apart
     (`python_calls_corpus.py`), and damaged ones. The `python_types` fuzz
     target asks it about any bytes. By hand, the answers are the same on
     django (332,205 calls), Superset (83,808), attrs, itsdangerous, and a
     damaged copy of attrs. Comparing found two faults in Python, fixed there:
     a definition that took a second qualified name was not found by its name
     when that had been searched for before, and a C++ `typedef` gave its name
     to the Python classes beside it.
   - Which definitions a call can reach (#4468): what `_ingest_named_call`
     decides before anything is written (`engine::py::calls::reached`, asked
     through `Engine.python_reached`). The type the receiver has where the
     call stands comes first (a test, a cast, an item, a name a comprehension
     or a lambda binds, `self` given another value), then the values of the
     caller's own variable that reach the call, each member of a union, and
     either of two conditional imports. Only then comes what the call's name
     leads to, with a second name for a function, `cls()`, a method called by
     its class's body, an enum's member and an element of a container around
     it. Each answer also says which receivers lack the member and whose
     result is called, which the callable flow needs. What a type checker
     says of a call goes in with the question. The rules that read type texts
     (`engine::generics`) are now one for JavaScript, TypeScript and Python.
     Nothing calls it yet but the tests.
     *Tests:* `test_python_engine_reached.py` holds it to the call pass for
     every call, on the same kinds of sources as the part before, and the
     `python_types` fuzz target asks it about any bytes. By hand, the answers
     are the same on django (169,381 calls), Superset (39,680), attrs,
     itsdangerous, 17,500 calls of generated files, and damaged copies of
     attrs and of generated files.
   - The edges a caller writes (#4469): what a def, a class or a module
     writes once it is known what its calls can reach (`engine::py::calls`,
     asked through `Engine.python_edges`), with each edge's properties: where
     what writes it stands, what it passes, and how sure its target is. In
     Python's order:
     - its properties (`properties.rs`): an attribute that is one runs its
       getter, its setter or its deleter, by what its place does to it;
     - its operators (`operators.rs`): an operator, a subscript, a comparison,
       a loop, `len()` and a test of a value run the method of the operand's
       class that Python names for them;
     - what it hands on without calling it (`references.rs`): a REFERENCES to
       the function or the class that an assignment stores, a parameter
       defaults to, a `return` gives back, a list or a dictionary holds, or a
       call is given;
     - its calls (`edges.rs`, `dispatch.rs`): a class that is called gets an
       INSTANTIATES and its `__init__` a CALLS, on every way through the file
       that defines it, and `cls()` those of the classes below. `self.run()`
       reaches the methods of the classes below, a `Protocol`'s method those
       of the classes that have all it asks for, a name of a class's body each
       method it stands for, and a name that an import may fail to bind the
       module's own function too;
     - its `with` statements (`managers.rs`), which run their manager's two
       methods.

     Which callers a file has, and what it writes outside of them (its
     decorators, its module's tables), comes with the next part. Nothing calls
     it yet but the tests.
     *Tests:* `test_python_engine_edges.py` holds every caller's edges, with
     all of their properties, to those the call pass writes, on the same kinds
     of sources as the parts before. `test_python_engine_operators.py` and
     `test_python_engine_references.py` spell out the edges of a corner for
     each of their rules, and the `python_types` fuzz target asks for the edges
     of any bytes. By hand, they are the same on django (136,953 edges),
     Superset (6,984), attrs, itsdangerous, generated files, and
     damaged copies of attrs and of generated files.

   - A whole file at once (#4470): the edges that the call pass writes for
     a file, without being told its callers (`engine::py::calls::file`, asked
     through `Engine.python_file_edges`). In the pass's order:
     - its functions, by the name the definition pass gave each where it
       stands; a call belongs to the function whose body it is in, so one in a
       default or a decorator to the function around, and one in the
       annotation of a function's variable to nobody;
     - what the module does when it is loaded: it refers to what its tables
       and its classes' tables hold, calls its decorators, and refers to the
       methods that a class names again;
     - each class's methods, with the functions in them;
     - the module itself.

     A caller's variables have the types of part 1, then those that the
     functions around it lend, one that they bind more than once excepted, and
     a type that names a class of a function around it is that class. A
     fixture that pytest gives a caller is a call of it.

     The port found six faults of Python's own pass, which both engines no
     longer have: a decorator was looked up by another language's rules and
     always called sure; a file without a call wrote its methods' edges only
     where some other file has a property; a function in a method of a class
     in a function did not see its class; a name that a star import binds after
     another import led to that import; a method that an unclosed bracket
     leaves out of its class's body wrote nothing; and one broken byte in an
     attribute lost all of the file's calls.

     *Tests:* `test_python_engine_files.py` holds every edge of every file,
     with its caller and its properties, to what the call pass writes, on
     corners of each rule and on the same kinds of sources as the parts
     before, and the `python_types` fuzz target asks for the files of any
     bytes. By hand, they are the same on django (138,233 edges), Superset
     (7,041), attrs, itsdangerous, generated files, and damaged
     copies of attrs and of generated files.

   - What follows from the functions that one file hands to another (#4471),
     which takes every file's calls (`finalize_callable_param_flow`): a
     function that calls its parameter calls what any call gives it, also
     through functions that only hand it on; a call of what another function
     returned calls that; and a class that keeps what its constructor is given
     calls it where its attribute is called. Each caller notes what it hands
     on as its edges are written (`engine::py::calls::callbacks`), the fold
     keeps what each constructor does with its parameters
     (`engine::py::constructors`), and the following itself is the one that Go
     and JS/TS have (`engine::callable_flow`), which now also takes an
     argument given by name, a call of a call's result, and a function that
     returns what another call does. `Engine.python_file_edges` hands each
     file's rows over while the next ones are read, as JS/TS's does, and keeps
     what the files handed on for the next run, which reads only some of them.

     The port found a fault of Python's pass that both engines no longer have:
     the constructor of a class named like the imported class it extends
     counted as the base's, which then kept nothing of what it is given.

     As in JS/TS's port, each language follows its own functions: one that
     Python hands to another language's function is not followed there.
     *Tests:* `test_python_engine_callbacks.py` spells out the edges of a
     corner for each rule, holds generated files, whole and damaged, to
     Python's, and asks for some files with what the run before kept of the
     others. `test_python_engine_files.py` compares these edges on every
     Python source the tests write, with each file's own. By hand, they are
     the same, with each file's, on django (139,664 edges), Superset (7,096)
     and 124 generated repositories, half of them damaged.

   - The switch (#4473): on the preview, stage 7 asks the engine for what
     every Python file of the run writes
     (`GraphUpdater._run_python_calls_on_the_engine`), and Python's call pass
     walks and parses none of them. With each file's rows come what the run
     keeps of it for the next one: the names a file added later may define (a
     fixture, a class's `__call__`), which attribute calls led nowhere, and
     what its constructors keep and are made with, which pass 2 and the
     following read as they read what Python's pass leaves. The engine is told
     what Python's pass is: the calls by name that `.cgr.toml` declares, and
     what Jedi says of a call, by the place and the spelling of the name
     called.

     It reads a file again only as the index was made of it: one that changed
     in between writes nothing, and the next run reads it. Python's pass
     stays for the I/O group, which reads its walk until step 9, and for a
     re-ingest, until step 8.

     *Tests:* `test_python_engine_call_pass.py` says which pass takes which
     files, what goes to the engine beside them and what it leaves for the
     next run; `test_python_engine_files.py` holds what each file keeps to
     Python's, beside its edges; `test_python_engine_reads.py` compares whole
     runs, syncs and re-ingests, now with the calls on the engine; and the
     whole suite was run with `--engine-mode both --engine-preview python`.
     By hand, whole runs are the same line for line, graph, index and file
     plans, on attrs, itsdangerous, rtoml, open-location-code and, one run
     each on a machine busy with other work:

     | | lines of the graph | on Python | on the preview |
     |---|---:|---:|---:|
     | django, 2,789 files | 259,680 | 271 s | 77 s |
     | Python 3.12's library, 570 files | 106,267 | 92 s | 25 s |
     | Superset, 1,176 files | 43,215 | 61 s | 24 s |

   *Tests of the whole step:* itsdangerous's,
   attrs's and cJSON's graphs and answers on the preview equal the
   recorded ones, with Jedi off; `compare` with Jedi on; the preview count
   posted.
8. **Incremental runs and the watcher.**
   - Adds: no read-back for Python; the `reingest` entry; the interface
     fingerprints change detection asks for, from the engine; the
     callable-flow scan of Python files on the engine; `both`'s incremental
     comparison for Python.
   - Tests: every test that syncs after an edit, on the preview, compared;
     a sync of django after the `functional.py` edit timed against
     Python's.
   - First part (#4477): a re-ingest and a run of a single file read and
     fold their Python files on the engine, as JS/TS's do, and write its rows,
     its facts and its calls. A re-ingest folds the files it re-parses and
     those the graph holds, or the updater has registered; a single file's run
     folds its target alone. What the two judge by before they write is read
     on the engine too: which files an edit's callbacks concern
     (`engine::py::flow_scan`, `Engine.python_flow_scans`), the fingerprint
     of what a file shows to its callers (`Engine.python_interfaces`), and,
     for a sync too, the names an edited file takes from unchanged ones
     (`_probe_held_names`, which asks `python_read_ahead`).

     *Tests:* `test_python_engine_reingest.py` holds the graph after each
     re-ingest and each single file's run to Python's and to a fresh index;
     `test_python_engine_sync_reads.py` holds both reads to what
     py-tree-sitter's trees say, field for field, on corners, on generated and
     damaged files and on every Python source the tests write. By hand, a
     sync of django after the `functional.py` edit, which re-parses 1,752
     files, takes 88 seconds on the preview and 490 on Python, on a machine
     busy with other work. Real code was edited at random too, in nine
     packages of attrs, itsdangerous, django and Python's own library: 305
     edits that rename, drop and wrap functions, add and remove files and
     change imports and bases, each synced by both engines, with a new updater
     and a held one, or re-ingested. Held to a fresh index of the edited tree,
     the preview's graph has no line wrong that Python's has right. A sync of
     Python's is at times the one that is wrong: of django's 1,752 files,
     about 80 lines.
   - What it leaves: no read-back for Python, and the files a class of
     another file dispatches to, which Python's trees still say.
9. **The I/O group's view.**
   - Adds: py-tree-sitter takes Python's grammar from the crate; the
     callers' facts and pending endpoints for Python;
     `resolve_function_call` answered from them. `under_type_checking` and
     `case_always_matches` move into `flow_access/` with the deletion
     (step 13), as other passes of Python's read them until then.
   - Tests: the Python tests of the `io` group on the preview, compared:
     `test_flow_edges.py`, `test_io_access_edges.py`,
     `test_flow_switch_branches.py`, `test_flow_python_transforms.py`,
     `test_route_call_endpoints.py`'s Flask and FastAPI cases, and the
     endpoint prefix tests. `evals.flow_ground_truth`'s Python corpus
     scores the same.
   - Done in #4478. With the group on, the walk of a file also lists its
     callers (`engine::py::calls::io`), each with what every call under it
     leads to, asked as the flow walk asks: by the whole text of what is
     called, and without where it stands. The view itself is JS/TS's:
     `engine_io_view.py` tells the two apart by nothing. What a dispatcher is
     told by a string, which Python's pass read before its callers, is read
     where the view opens the file's tree, and a notebook's tree is that of its
     code.

     *Tests:* `test_python_engine_io_view.py` holds whole graphs, with every
     group on, to Python's: on 14 corners of how a value gets from a read to a
     write, on generated files, after a sync and a re-ingest, and where a file
     is edited between the engine's read and the walks'. IOSUITE
     By hand, whole graphs with every group on are the same line for line on
     networkx (82,837 lines, 149 s on Python and 65 s on the preview), mcp,
     filelock, typer, httpx2, virtualenv, starlette, urllib3, httpcore,
     pre-commit, requests and tiktoken, 154,000 lines together, and the
     Python corpus of `evals.flow_ground_truth`, which now takes `--preview`,
     scores the same: every flow found and none too many.
10. **Python joins the Rust engine's languages.**
    - Adds: `Engine.languages()` naming `python`; every test that reads
      Python's Python state marked; the Ubuntu 3.13 `both` cells sharded by
      their measured time.
    - Worked when: every cell passes; the pull request lists the marked
      tests and the cells' times.
    - Done in #4479. `CGR_INDEX_ENGINE=python=rust`, or `rust` alone, puts a
      user's Python files on the engine from here on; the default stays. With
      it py-tree-sitter takes Python's grammar from the crate in every
      process, and CI gains three checks beside the unit cells, each until
      Python's engine goes: the evaluations held to one set of scores on
      both engines, `scripts.handoff compare` over the pinned repositories,
      and the reference graphs with `--index-engine rust`, which ran Python's
      on Python before. The marks were put there by the steps before, each
      with the tests it met: 53 in 34 test files. The Ubuntu 3.13 cells run
      in eighths.
11. **The internals tests, rewritten**, in two pull requests:
    - **11a. The tests of shared code**, which only happened to use Python
      files. Done in #4480. 65 tests ran on Python's engine by their mark;
      seven do now.
      - 41 passed on the engine as they were. They had the mark because they
        count what one run does, to which the comparison of `--engine-mode
        both` adds its own runs: they are left out of it instead
        (`@not_compared()`), and run on the mode's engine.
      - 17 needed a change. Most look at what Python's passes do with a file
        they parse: their files are Java or Lua now, which Python still
        parses.
      - The seven left look inside Python's type inference, and go with it in
        step 13. What each holds the graph to is held on both engines by
        another test:

        | On Python's engine | On both |
        |---|---|
        | `test_classes_of_one_name_in_a_module_keep_their_own_members` | `test_classes_of_one_name_in_a_module_call_what_their_own_members_hold` |
        | `test_a_module_that_is_one_class_is_not_taken_for_it` | `test_a_class_that_is_its_whole_module_types_its_members_by_itself` |
        | `test_clear_python_inference_caches_clears_enum_members` | `test_a_held_updater_reads_an_edited_enum_again` |
        | `test_the_enum_cache_holds_no_tree_the_ast_cache_evicted`, `test_type_inference_holds_the_trees_of_a_few_files_only`, `test_nothing_kept_between_tests_holds_a_syntax_node`: memory alone | the peak memory of django's index, in step 12's numbers |
    - **11b. The tests that call Python's functions**: the pure functions',
      module resolution's, and the tables' and type inference's, each as Rust
      tests, entries of the corpus or tests on the graph. No run of them
      depends on the engine, so they bear no mark, and nothing before the
      deletion needs them: they go with step 13's pull requests, each test
      with the code it calls.

    *Worked when:* every marked test has its counterpart.
12. **The default moves**, in two pull requests:
    - **12a. A large project's time.** Done in #PSPEED. A profile of the
      engine's call pass on django showed work done many times over, which
      small repositories hide:
      - a file is read for the calls of thirteen others, and each reader
        built its own tables of the whole file: 28,129 tables of every node's
        parent for 2,967 files. `Source` holds them now, beside the tree, and
        each is built once (`types/files.rs`);
      - `Node::kind` measures the grammar's C string and checks that it is
        UTF-8 each time. `kind_of` looks the name up by the kind's number;
      - whether a body binds `self` to something else was worked out for
        every place that asks. It is kept for each function;
      - the last binding of each name, and the names of inner scopes, were
        read where a function has neither a `match` nor a lambda or
        comprehension to ask for them.

      The call pass takes 42% less CPU time on django, and the graphs of 15
      projects are the same line for line. On four quiet cores a fresh index
      of django takes 28 to 29 seconds (36 before), and a sync after an edit
      of `functional.py`, which re-reads 1,752 files, 39 seconds (52 before).
      Gate 7 asks for less than 30 and 45.
    - **12b. The switch.** Adds: Python's `INDEX_ENGINE_DEFAULTS` entry turned
      to `rust`, and the breaking-change note: what changed, `python=python`
      for one release, a re-parse on the first sync.

    *Worked when:* the gates of section 7 hold, each with its numbers in the
    pull request.
13. **The deletion.**
    - Adds:
      - section 1's deletions;
      - `editing/rename.py`, `editing/crud_shared.py` and
        `unresolved_references.py` call the extension for overload stubs and
        source roots;
      - `sole_bound_call` moved;
      - `python=python` warns once and runs Python on Rust.
    - Worked when: `scripts/test_removals.py check` passes, no file is left
      under `parsers/py/`, the reference graphs and answers are unchanged,
      and no test is marked.

### Exit criteria

Phase 4's Python is done when all of these hold:

- Python files and notebooks index on Rust by default, fresh and
  incremental, on every platform the wheels cover, with Jedi as an option.
- The gates of section 7 held when the default moved.
- No Python indexing is left in Python but Jedi's driver. What the I/O
  group, the edit tools and the analyses still read of Python comes from
  the engine or their own code.
- No graph depends on the interpreter cgr runs in.
- Every removed test has its entry in `removed_tests.toml`.
- The porting rate (section 12) is recorded, and the next language's order
  is set from it.

## 12. Size and rate

By the count PHASE3_GO.md section 11 used, Python and JS/TS are the two
largest bodies of language-specific code. That count gave Python 14,693
lines, against JS/TS's 13,955. This document's count, on today's `main`,
gives:

- 11,276 lines of Python's own modules: `parsers/py/`, the Jedi frontend,
  the source roots, the notebook reader, the dispatch dependents and the
  handler;
- 3,110 lines named for Python in the shared processors;
- 14,386 in all, against JS/TS's 14,360.

By what an index runs (section 8), Python's shared path is no larger than
JS/TS's. 62% of it is already met by the earlier ports, and half of
JS/TS's shared path was new to the engine.

Phase 3 ported Go at about 2.8 lines of Rust per line of Python. At that
rate Python is about 40,000 lines of Rust, as JS/TS is. JS/TS's engine
holds 16,228 lines on #4012's head, through its step 5, before its calls.
Its rate is not known until its steps merge. Python's is sized from it
then.

Each step records, in a table appended here by its pull request:

- the Python lines it ports;
- the Rust lines it adds, code and tests apart;
- its time from first commit to merge, and its review rounds;
- every difference the preview or `both` found, classed as a Python bug, a
  port bug, or an accident of Python's (an iteration order, a reused
  updater's state, the interpreter it ran in).

## 13. Risks and open questions

- **Python is in every test.** Listing it turns most of the suite into
  parity tests. That is the point, and it is also CI's largest single
  increase. *Recommendation:* shard by measured time in step 10, and
  compute every count locally before that (lesson 7).
- **The type inference is lazy, recursive and cross-file.** Python answers
  a question when the call pass first asks it, memoised for the run, and
  reads other files' bodies to answer it. *Recommendation:* step 0's two
  fixes before the port; summaries that carry what other files read; a
  stack of the engine's own in every walk.
- **The interpreter change moves graphs.** Users whose code imports
  packages installed beside cgr see those imports' targets change once.
  *Recommendation:* make it in Python first, announce it, record the
  reference graphs again; the alternative keeps the graph dependent on the
  installation.
- **PEP 263 needs Python's codecs.** A file in a codec the engine lacks
  would lose its definitions once step 4d ends the per-file fallback.
  *Recommendation:* generated single-byte tables, checked against Python's
  `codecs`, and Python's own codec, called by the
  I/O layer, for every other codec the reader accepts, so no file needs
  the fallback for its encoding. A test enumerates the codecs the reader
  accepts and fails on one the engine decodes otherwise. Phase 8, which
  moves the shell off Python, ports the codecs still decoded this way.
  None of the five repositories measured here declares an encoding at
  all, so the risk is in older code the tests carry.
- **Generated Python.** Protocol buffer modules, migrations and vendored
  parsers make large files of one shape. *Recommendation:* lesson 3's
  shapes in the corpus and the fuzz seeds, timed.
- **The way back's spelling.** `python=python` reads oddly beside
  `CGR_INDEX_ENGINE=python`, which puts every language on Python.
  *Recommendation:* keep both and spell the difference in the breaking
  note; renaming the engine values would be an interface change, which
  waits until after the rewrite.
- **Jedi's cost.** With Jedi on, the index stays as slow as Jedi.
  *Recommendation:* leave it; it is off by default, and phase 8 decides how
  it runs.
- **Rust's grammar changes what py-tree-sitter parses with.** From step 9
  the I/O group's walks parse Python with the crate's grammar under the
  preview, and every edit tool and analysis does once the language is on
  Rust by default. *Recommendation:* as for Go and JS/TS; the exact pins
  hold them to one release, `test_grammar_pins.py` compares fingerprints and
  parses samples with both, and the bounded copy is applied on both sides.

### For a maintainer to decide

1. **Whether to read the interpreter at all.** This plan stops both engines
   reading the interpreter cgr runs in. Its `site-packages` and its
   standard library give way to a generated table. *Recommendation:* yes, in
   step 0, announced as a graph change. The alternative is an engine that
   finds a Python on `PATH` and reads it, which keeps the graph dependent on
   the machine and adds a runtime dependency the rewrite exists to remove.
2. **Which CPython releases the table holds.** *Recommendation:* every
   release cgr supports, a module present if any has it.
3. **Jedi's future.** *Recommendation:* unchanged in phase 4; phase 8
   decides between a helper process and dropping it, with JARVIS's scores
   on both engines as the evidence.
4. **The second pinned repository.** attrs adds star imports, `__all__`,
   stubs and conditional imports in 62 files. `TYPE_CHECKING` and notebooks
   are still not pinned. *Recommendation:* attrs now. Add click (61 files,
   ten of them with `TYPE_CHECKING`, and the platform-conditional imports
   the code's comments cite) only if the reference-graphs job has time to
   spare.
5. **When Python starts.** *Recommendation:* steps 0 to 2 now; step 3 after
   JS/TS's step 3; step 7 after JS/TS's step 7, so the call skeleton is
   shared before a third language adds to it.
6. **Whether the default move waits for JS/TS's.** *Recommendation:* yes
   (gate 9); one engine change per release is easier to place.
7. **The timing repository.** django 5.2 measures gate 7 by hand in the
   pull requests, as zod and nest do for JS/TS. *Recommendation:* pin
   neither django nor `codebase_rag` in CI; one django index on Python
   takes longer than the reference-graphs job can spare.
