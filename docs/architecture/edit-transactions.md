---
description: "How cgr applies multi-file edits atomically: stage in an overlay, verify, then commit or roll back, with a recorded history for show and undo."
---

# Edit Transactions

An edit-algebra operation (a rename, a signature change, a move) touches
many files at once. Those files must land completely or not at all, and a
bad batch must be reversible. `codebase_rag.editing.EditTransaction` is the
primitive every such operation goes through (issue #1528); agents do not
drive it directly.

## Lifecycle

```python
from codebase_rag.editing import EditTransaction, VerificationResult

tx = EditTransaction(repo_root)
tx.stage("pkg/models.py", new_models_source)  # full content, str or bytes
tx.stage("pkg/old_helper.py", None)  # delete
tx.stage("pkg/new_helper.py", helper_source)  # create


def verify(tree):
    # `tree.read(rel)` answers from the overlay first, the disk second;
    # `tree.root` is a materialised copy for tools that need real files.
    return VerificationResult(ok=parses(tree.read("pkg/models.py")), message="")


outcome = tx.commit(verify)
outcome.applied  # True only if every file was written
outcome.diff  # the combined unified diff (a/ b/ style, /dev/null for create and delete)
outcome.files  # repo-relative paths, sorted
```

- **Stage** collects the new content per file in an in-memory overlay keyed
  by repo-relative path; the working tree is untouched. Staging the current
  content is a no-op, a later stage of the same path wins, and the baseline
  (`before`) is captured from disk at first stage. Paths that resolve outside
  the repo are refused.
- **Verify** runs the caller's callback against a `StagedTree`. Most checks
  only need `read`/`exists`; a check that runs a real tool asks for `root`,
  which copies the tree once (ignored directories and cgr state files
  excluded, symlinks pointing outside the repo dropped, in-repo symlinks
  copied as the files they point at) and writes the overlay on top, so
  nothing a verifier writes under `root` can reach the working tree. A
  verifier that returns `False`, returns a failing `VerificationResult`, or
  raises rejects the transaction.
- **Commit** first refuses (`TransactionConflict`) if any staged file no
  longer holds the bytes it was staged on, then writes each file through a
  temp sibling and `os.replace` and records the history entry, holding the
  originals so a failure anywhere after the first write (a later file, the
  history record) restores what already landed. Commits to one repo
  serialise on an OS-level lock (`.cgr-edit-lock` in the checkout's state
  directory), so a `cgr edits undo` in another process queues behind an
  agent's commit. While a `.cgr-edit-lock` an older cgr left in the
  checkout root is there, it is taken as well, so an older cgr still
  running against the tree is excluded too. An older cgr that creates that
  file while a commit verifies is waited for before the commit writes, and
  the commit refuses (`TransactionConflict`) if it changed a staged file.
  On a rejected verification the working tree is byte-identical to before.
- **Rollback** discards the overlay. `with transaction(root) as tx:` rolls
  back on an exception.

## History, show and undo

Every applied transaction is appended to `.cgr-edit-history.json` in the
checkout's state directory under `CGR_HOME`, outside the working tree (see
[cgr's own state](../advanced/ignore-patterns.md#cgrs-own-state)): the id,
timestamp, each file's before/after bytes and the verification outcome.
The file keeps the last 50 transactions. An older cgr still running records
its edits in a history at the checkout root instead; the next sync or edit
adds those entries to this one, so `cgr edits undo` reverses them too, and
an edit refuses to commit while they cannot be added, so that its entry
never goes before theirs.

An edit of several files is recorded before the first one is replaced, and
marked as being applied until the last one is. If the process is killed in
between, `cgr edits show` lists the edit as interrupted and `cgr edits undo`
puts back the files it had changed, leaving the ones it had not reached. An
undo that is killed part way is finished by the next one in the same way.

```bash
cgr edits show            # newest first; --diff prints each patch set
cgr edits undo            # reverse the latest transaction
cgr edits undo -n 3       # reverse the latest three, newest first
```

![cgr edits show listing three rename transactions, cgr edits undo -n 3 reversing them and re-ingesting the restored files, and the history left empty](../assets/demos/edit-transactions.gif)

![cgr edits show --diff printing the patch set of a rename of clamp to bound](../assets/demos/edit-transactions-diff.gif)

An undo is itself a transaction staging `after -> before`. It refuses, and
stops the run, when a file no longer holds what the transaction wrote, so an
undo never clobbers a later hand edit; the entry stays in the history until
it is undone. History paths are validated against the repo root before they
are staged (the file is data on disk, not a trusted instruction), and a
reversal whose history update fails is put back so tree and history agree.

![cgr edits undo refusing with exit code 1 because pkg/util.py was edited by hand after the rename](../assets/demos/edit-transactions-refused.gif)

`cgr edits undo` then re-ingests every file it restored (a file the edit
created and the undo removed drops out of the graph), the same scoped
re-ingest `cgr rename` runs on the files it rewrites, so the graph matches
the working tree when the command returns. A run stopped part way by a
refused step still re-ingests what the earlier steps restored. The project
defaults to the one recorded on the transaction (or the one derived from
`--repo-path` for older entries) unless `--project` names another; a
project that is not in the graph is left alone. When the graph cannot be
updated (Memgraph unreachable, a failed re-ingest) the undo still stands and
exits 0, and a warning names the command that resyncs the graph:
`cgr start --repo-path <repo> --update-graph`.
