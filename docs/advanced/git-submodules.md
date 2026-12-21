---
description: "How Code-Graph-RAG indexes repositories containing Git submodules, and how to exclude or scope them."
---

# Git Submodules

Code-Graph-RAG has no special handling for Git submodules. A submodule is an
ordinary directory on disk, so its files are walked and indexed exactly like
the rest of the repository.

That is usually not what you want, and this page describes what actually
happens so you can decide.

## Submodule files become part of the parent project

Indexing a repository whose `sub/` directory is a submodule produces module
nodes for the submodule's files, qualified under the **parent** project:

```text
MODULE nodes: testproj.parentmod
              testproj.sub.childmod
```

There is no separate project, and nothing marks those nodes as belonging to
another repository. Calls, imports and inheritance across the boundary
resolve as if the submodule's code were first-party.

![cgr start --update-graph on a repository with pallets/markupsafe as a submodule under libs/markupsafe, and cgr graph resolve escape returning the submodule's functions under the parent project](../assets/demos/git-submodules.gif)

*Recorded on a small `webapp` repository with pallets/markupsafe added as a submodule at `libs/markupsafe`.*

The consequence to be aware of: dead-code and duplicate reports cover
submodule code too, and a `1.0` precision figure measured over such a
repository was measured over vendored code as well as your own.

## Ignore rules inside a submodule

CGR reads a checked-out submodule's `.gitignore` in that directory's scope.
For example, `artifacts/` in `sub/.gitignore` excludes
`sub/artifacts/gen.py` while keeping `sub/childmod.py`. A sibling project's
`artifacts/` directory is unaffected by that rule.

The parent project's `.cgrignore` and the [default exclusions](ignore-patterns.md#default-exclusions)
still apply. Only the project root supplies `.cgrignore` and Git's private
`info/exclude`.

## Excluding a submodule

Put the rule in the **parent** repository's `.cgrignore`. Root-level rules do
reach into submodule directories:

```gitignore
# .cgrignore in the parent repository root
sub/
```

To keep the submodule but drop its generated output, name the path from the
parent root:

```gitignore
sub/artifacts/
```

Both rules apply because the walk treats the submodule as an ordinary subdirectory.

![A parent .cgrignore excluding libs/markupsafe/, a cgr start --update-graph sync, and cgr graph resolve no longer finding the submodule's escape function while the parent's own code remains](../assets/demos/git-submodules-exclude.gif)

## Indexing a submodule as its own project

If you want the submodule analysed separately, index it as its own
repository, pointing at the submodule directory. It is a working tree with
its own history. Its own `.cgrignore` and Git’s private excludes then apply.

![cgr start --update-graph run inside the libs/markupsafe submodule, and cgr graph resolve escape returning it under its own markupsafe project](../assets/demos/git-submodules-own-project.gif)

For querying both together, see [Multi-Project](../guide/multi-project.md).

## Summary

| Question | Answer |
|---|---|
| Are submodule files indexed? | Yes, as part of the parent project |
| Are they marked as external? | No |
| Is the submodule's `.gitignore` read? | Yes, within that submodule |
| Do default exclusions apply inside it? | Yes |
| Do parent-root `.cgrignore` rules apply inside it? | Yes |
| Is `.gitmodules` parsed? | No |
