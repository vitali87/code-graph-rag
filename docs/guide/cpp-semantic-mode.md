---
description: "Enable compiler-backed C and C++ facts with libclang and a compilation database."
---

# C/C++ Semantic Mode

The C/C++ frontend has three modes, selected with the `CPP_FRONTEND` environment variable. The default is `hybrid`.

| Mode | What runs | What you get |
|---|---|---|
| `treesitter` | Tree-sitter only | Definitions, calls, classes for every `.c`/`.cpp`/`.h` file. No preprocessor awareness. |
| `hybrid` (default) | Tree-sitter backbone plus libclang | Everything above, plus macro `Function` nodes, macro-expansion `CALLS` edges, `#include` `IMPORTS` edges, and `using`/`typedef` alias `Type` nodes. Nothing is skipped when libclang cannot parse a file; tree-sitter still covers it. |
| `libclang` | libclang only | Compiler-accurate parsing of the translation units listed in the compile database; files outside it are not covered. |

## Requirements for `hybrid` and `libclang`

Both semantic modes need these two things, and most projects the third:

1. **The libclang bindings.** They ship as an optional extra:

    ```bash
    pip install "code-graph-rag[cpp]"
    ```

    Without them the frontend automatically falls back to tree-sitter and logs a warning naming this extra.

2. **A `compile_commands.json`.** libclang parses translation units with the flags your build uses that affect parsing (include paths, macro definitions, language and standard, target, `-f` and `-W` options), discovered from a compile database in the indexed directory, any ancestor, or a conventional `build/` subdirectory beside either. Options that make the compiler write or load files, such as `-o`, dependency-file options (`-MD`, `-MF`, `-Wp,...`), `-Xclang` pass-throughs and `-fplugin=`, are dropped, so indexing never writes your build's outputs. Generate one with:

    ```bash
    cmake -DCMAKE_EXPORT_COMPILE_COMMANDS=ON -B build
    # or, for non-CMake builds:
    bear -- make
    ```

    Without it the frontend falls back to tree-sitter and logs a warning with these commands.

3. **An installed clang.** The libclang package has no `stdarg.h`, `stddef.h` or other compiler headers. CGR asks the `clang` on `PATH` for its own (`clang -print-resource-dir`). Without them, a file that includes most of the standard library has unknown types, and its calls fall back to their names. A compile command with its own `-resource-dir`, `-nostdinc` or `-nobuiltininc` is left as it is.

Install the project's dependencies too: a test file whose `gtest/gtest.h` is missing keeps `heuristic` edges.

A repository with no C/C++ files skips all of this silently; the warnings only fire when there is C/C++ source to lose fidelity on.

## Staleness

The parser fingerprint records the resolved mode and whether a compile database is discoverable, not just the configured setting: a graph indexed while libclang was missing reads as stale after you install the `cpp` extra, and one indexed before you generated `compile_commands.json` reads as stale after you do. Installing clang has the same effect, so the next `--update-graph` rebuilds with the hybrid facts included.

![cgr start --update-graph on leethomason/tinyxml2 warning that no compile_commands.json exists, cmake generating one, the next sync re-parsing as stale, and cgr graph resolve then finding the TIXMLASSERT macro Function node](../assets/demos/cpp-semantic-mode.gif)

*Recorded on leethomason/tinyxml2 in the default `hybrid` mode.*
