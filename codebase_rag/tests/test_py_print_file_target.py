"""Python `print(..., file=...)` writes where its `file=` says.

The registry declared `print` an unconditional STDOUT write, so
`print(msg, file=sys.stderr)` was a STDOUT write and `print(token, file=f)`
with `f` from `open("/tmp/token.txt", "w")` recorded a STDOUT write and an
`ENV -> STDOUT` leak that does not exist, while the real `ENV -> FILE`
flow was missing (issue #2776).
"""

from __future__ import annotations

from pathlib import Path
from unittest.mock import MagicMock

from codebase_rag.capture import resolve_capture
from codebase_rag.graph_updater import GraphUpdater
from codebase_rag.parser_loader import load_parsers

_STDOUT = "resource::STDOUT::<dynamic>"
_STDERR = "resource::STDERR::<dynamic>"
_TOKEN_FILE = "resource::FILE::/tmp/token.txt"
_ENV = "resource::ENV::REPORT_TOKEN"

_REPORT = """\
import os
import sys
from sys import stderr


def warn(msg):
    print(msg, file=sys.stderr)


def warn_imported(msg):
    print(msg, file=stderr)


def save_token():
    token = os.getenv("REPORT_TOKEN")
    with open("/tmp/token.txt", "w") as f:
        print(token, file=f)


def leak_to_stderr():
    print(os.getenv("REPORT_TOKEN"), file=sys.stderr)


def shout():
    print("hello")


def shout_explicitly():
    print("hello", file=sys.stdout)


def leak_to_stdout():
    print(os.getenv("REPORT_TOKEN"))


def to_somewhere(stream):
    print(os.getenv("REPORT_TOKEN"), file=stream)


def to_none():
    print("hello", file=None)


class Journal:
    def __init__(self):
        self.log = open("/tmp/journal.log", "a")

    def note(self, msg):
        print(msg, file=self.log)
"""

# The secret reaches a file and stderr, never stdout.
_NO_STDOUT_LEAK = """\
import os
import sys


def save_token():
    token = os.getenv("REPORT_TOKEN")
    f = open("/tmp/token.txt", "w")
    print(token, file=f)
    f = open("/tmp/later.txt", "w")


def leak_to_stderr():
    print(os.getenv("REPORT_TOKEN"), file=sys.stderr)


def to_somewhere(stream):
    print(os.getenv("REPORT_TOKEN"), file=stream)


def log_started():
    log = open(os.getenv("LOG_PATH"), "w")
    print("started", file=log)
"""

# Where `file=` points after a branch, a rebind to None, or a local that
# shadows an imported stream.
_REBOUND = """\
import os
from sys import stderr as err


def branches(cond):
    f = open("/tmp/a.txt", "w")
    if cond:
        f = open("/tmp/b.txt", "w")
    else:
        print(os.getenv("BRANCH"), file=f)


def cleared():
    g = open("/tmp/c.txt", "w")
    g = None
    print(os.getenv("CLEARED"), file=g)


def shadowed():
    err = open("/tmp/log.txt", "w")
    print(os.getenv("SHADOWED"), file=err)
"""


def _edges(tmp_path: Path, source: str = _REPORT) -> set[tuple[str, str, str]]:
    root = tmp_path / "report"
    root.mkdir()
    (root / "report.py").write_text(source, encoding="utf-8")
    parsers, queries = load_parsers()
    mock = MagicMock()
    GraphUpdater(
        ingestor=mock,
        repo_path=root,
        parsers=parsers,
        queries=queries,
        project_name="report",
        capture=resolve_capture(["io"]),
    ).run(force=True)
    return {
        (str(c.args[0][2]).rsplit(".", 1)[-1], str(c.args[1]), str(c.args[2][2]))
        for c in mock.ensure_relationship_batch.call_args_list
        if str(c.args[1]) in ("WRITES_TO", "FLOWS_TO")
    }


def _writes(edges: set[tuple[str, str, str]], caller: str) -> set[str]:
    return {dst for src, rel, dst in edges if src == caller and rel == "WRITES_TO"}


def test_print_writes_and_flows_follow_file_target(tmp_path: Path) -> None:
    edges = _edges(tmp_path)
    assert _writes(edges, "warn") == {_STDERR}, edges
    assert _writes(edges, "warn_imported") == {_STDERR}, edges
    assert _writes(edges, "save_token") == {_TOKEN_FILE}, edges
    assert _writes(edges, "note") == {"resource::FILE::/tmp/journal.log"}, edges
    assert _writes(edges, "shout") == {_STDOUT}, edges
    assert _writes(edges, "shout_explicitly") == {_STDOUT}, edges
    assert _writes(edges, "to_none") == {_STDOUT}, edges
    assert _STDOUT not in _writes(edges, "to_somewhere"), edges
    flows = {(src, dst) for src, rel, dst in edges if rel == "FLOWS_TO"}
    assert (_ENV, _TOKEN_FILE) in flows, flows
    assert (_ENV, _STDERR) in flows, flows
    assert (_ENV, _STDOUT) in flows, flows


def test_print_target_respects_flow_rebinds_and_never_leaks_to_stdout(
    tmp_path: Path,
) -> None:
    no_leak = tmp_path / "no_leak"
    no_leak.mkdir()
    flows = {
        (src, dst)
        for src, rel, dst in _edges(no_leak, _NO_STDOUT_LEAK)
        if rel == "FLOWS_TO"
    }
    assert (_ENV, _TOKEN_FILE) in flows, flows
    assert (_ENV, _STDERR) in flows, flows
    assert (_ENV, _STDOUT) not in flows, flows
    assert (_ENV, "resource::FILE::/tmp/later.txt") not in flows, flows
    assert not any(src == dst for src, dst in flows), flows

    rebound = tmp_path / "rebound"
    rebound.mkdir()
    edges = _edges(rebound, _REBOUND)
    rebound_flows = {(src, dst) for src, rel, dst in edges if rel == "FLOWS_TO"}
    assert ("resource::ENV::BRANCH", "resource::FILE::/tmp/a.txt") in rebound_flows
    assert ("resource::ENV::BRANCH", "resource::FILE::/tmp/b.txt") not in rebound_flows
    assert ("resource::ENV::CLEARED", _STDOUT) in rebound_flows
    assert ("resource::ENV::CLEARED", "resource::FILE::/tmp/c.txt") not in rebound_flows
    assert _STDOUT in _writes(edges, "cleared"), edges
    assert ("resource::ENV::SHADOWED", "resource::FILE::/tmp/log.txt") in rebound_flows
    assert _STDERR not in _writes(edges, "shadowed"), edges


def test_print_preserves_all_inherited_and_branched_destinations(
    tmp_path: Path,
) -> None:
    # CodeRabbit Minor, PR #4045: inherited module-level and conditionally
    # rebound stream handles must retain every possible destination.
    source = """\
import os

flag = False
f = open("/tmp/old", "w")
if flag:
    f = open("/tmp/new", "w")


def nested_print():
    print(os.getenv("INHERITED_SECRET"), file=f)


def local_branch_print(cond):
    out = open("/tmp/local_old", "w")
    if cond:
        out = open("/tmp/local_new", "w")
    print(os.getenv("LOCAL_SECRET"), file=out)


def inside_branch_print(cond):
    out = open("/tmp/branch_old", "w")
    if cond:
        out = open("/tmp/branch_new", "w")
        print(os.getenv("INSIDE_SECRET"), file=out)
"""
    edges = _edges(tmp_path, source)
    flows = {(src, dst) for src, rel, dst in edges if rel == "FLOWS_TO"}

    assert _writes(edges, "nested_print") == {
        "resource::FILE::/tmp/old",
        "resource::FILE::/tmp/new",
    }, edges
    assert ("resource::ENV::INHERITED_SECRET", "resource::FILE::/tmp/old") in flows
    assert ("resource::ENV::INHERITED_SECRET", "resource::FILE::/tmp/new") in flows

    assert _writes(edges, "local_branch_print") == {
        "resource::FILE::/tmp/local_old",
        "resource::FILE::/tmp/local_new",
    }, edges
    assert ("resource::ENV::LOCAL_SECRET", "resource::FILE::/tmp/local_old") in flows
    assert ("resource::ENV::LOCAL_SECRET", "resource::FILE::/tmp/local_new") in flows

    assert ("resource::ENV::INSIDE_SECRET", "resource::FILE::/tmp/branch_new") in flows
    assert (
        "resource::ENV::INSIDE_SECRET",
        "resource::FILE::/tmp/branch_old",
    ) not in flows


def test_print_drops_replaced_file_when_all_branches_rebind(tmp_path: Path) -> None:
    # Greptile P1, PR #4045: when both `if` and `else` replace `f`, `/tmp/old`
    # cannot be written by `print(..., file=f)` and must not receive a FLOWS_TO
    # or WRITES_TO edge from `print`.
    source = """\
import os

f = open("/tmp/old", "w")


def both_branches_replace(cond):
    g = open("/tmp/old_local", "w")
    if cond:
        g = open("/tmp/a", "w")
    else:
        g = open("/tmp/b", "w")
    print(os.getenv("BOTH_SECRET"), file=g)


def both_branches_replace_inherited(cond):
    if cond:
        h = open("/tmp/a2", "w")
    else:
        h = open("/tmp/b2", "w")
    print(os.getenv("BOTH_INHERITED"), file=h)


def partial_branch_keeps_old(cond):
    g = open("/tmp/keep_old", "w")
    if cond:
        g = open("/tmp/maybe_new", "w")
    print(os.getenv("PARTIAL_SECRET"), file=g)


def match_all_cases_replace(mode):
    g = open("/tmp/match_old", "w")
    match mode:
        case 1:
            g = open("/tmp/match_a", "w")
        case _:
            g = open("/tmp/match_b", "w")
    print(os.getenv("MATCH_SECRET"), file=g)
"""
    edges = _edges(tmp_path, source)
    flows = {(src, dst) for src, rel, dst in edges if rel == "FLOWS_TO"}

    assert ("resource::ENV::BOTH_SECRET", "resource::FILE::/tmp/a") in flows
    assert ("resource::ENV::BOTH_SECRET", "resource::FILE::/tmp/b") in flows
    assert (
        "resource::ENV::BOTH_SECRET",
        "resource::FILE::/tmp/old_local",
    ) not in flows

    assert ("resource::ENV::BOTH_INHERITED", "resource::FILE::/tmp/a2") in flows
    assert ("resource::ENV::BOTH_INHERITED", "resource::FILE::/tmp/b2") in flows

    assert ("resource::ENV::PARTIAL_SECRET", "resource::FILE::/tmp/keep_old") in flows
    assert ("resource::ENV::PARTIAL_SECRET", "resource::FILE::/tmp/maybe_new") in flows

    assert ("resource::ENV::MATCH_SECRET", "resource::FILE::/tmp/match_a") in flows
    assert ("resource::ENV::MATCH_SECRET", "resource::FILE::/tmp/match_b") in flows
    assert (
        "resource::ENV::MATCH_SECRET",
        "resource::FILE::/tmp/match_old",
    ) not in flows


def test_print_preserves_mid_try_except_group_and_loop_break_paths(
    tmp_path: Path,
) -> None:
    # Greptile P1s, PR #4045:
    # 1) Intermediate assignments before a raising call inside `try` must reach
    #    both an `except` handler and code after a completed `try`/`except`.
    # 2) A later `except*` handler must see bindings from earlier `except*` arms.
    # 3) A loop `break` skips `else`, so its handle bindings must not be
    #    overwritten by the loop's `else` clause.
    source = """\
import os


def mid_try_in_handler():
    f = open("/tmp/pre", "w")
    try:
        f = open("/tmp/middle", "w")
        work()
        f = open("/tmp/last", "w")
    except Exception:
        print(os.getenv("MID_IN_HANDLER"), file=f)


def mid_try_after_stmt():
    f = open("/tmp/pre2", "w")
    try:
        f = open("/tmp/middle2", "w")
        work()
        f = open("/tmp/last2", "w")
    except Exception:
        pass
    print(os.getenv("MID_AFTER"), file=f)


def later_except_star():
    f = open("/tmp/star_old", "w")
    try:
        work()
    except* ValueError:
        f = open("/tmp/star_new", "w")
    except* TypeError:
        print(os.getenv("STAR_SECRET"), file=f)


def loop_break_skips_else(items):
    f = open("/tmp/loop_old", "w")
    for _ in items:
        f = open("/tmp/loop_body", "w")
        break
    else:
        f = open("/tmp/loop_else", "w")
    print(os.getenv("LOOP_BREAK"), file=f)


def conditional_break_before_rebind(items, cond):
    f = open("/tmp/cbreak_old", "w")
    for _ in items:
        if cond:
            f = open("/tmp/cbreak_hit", "w")
            break
        f = open("/tmp/cbreak_cont", "w")
    else:
        f = open("/tmp/cbreak_else", "w")
    print(os.getenv("CBREAK_SECRET"), file=f)
"""
    edges = _edges(tmp_path, source)
    flows = {(src, dst) for src, rel, dst in edges if rel == "FLOWS_TO"}

    assert ("resource::ENV::MID_IN_HANDLER", "resource::FILE::/tmp/pre") in flows
    assert ("resource::ENV::MID_IN_HANDLER", "resource::FILE::/tmp/middle") in flows
    assert ("resource::ENV::MID_IN_HANDLER", "resource::FILE::/tmp/last") in flows

    assert ("resource::ENV::MID_AFTER", "resource::FILE::/tmp/pre2") in flows
    assert ("resource::ENV::MID_AFTER", "resource::FILE::/tmp/middle2") in flows
    assert ("resource::ENV::MID_AFTER", "resource::FILE::/tmp/last2") in flows

    assert ("resource::ENV::STAR_SECRET", "resource::FILE::/tmp/star_old") in flows
    assert ("resource::ENV::STAR_SECRET", "resource::FILE::/tmp/star_new") in flows

    assert ("resource::ENV::LOOP_BREAK", "resource::FILE::/tmp/loop_body") in flows
    assert ("resource::ENV::LOOP_BREAK", "resource::FILE::/tmp/loop_else") in flows
    assert (
        "resource::ENV::LOOP_BREAK",
        "resource::FILE::/tmp/loop_old",
    ) not in flows

    assert ("resource::ENV::CBREAK_SECRET", "resource::FILE::/tmp/cbreak_hit") in flows
    assert ("resource::ENV::CBREAK_SECRET", "resource::FILE::/tmp/cbreak_else") in flows
    assert (
        "resource::ENV::CBREAK_SECRET",
        "resource::FILE::/tmp/cbreak_old",
    ) not in flows
    assert (
        "resource::ENV::CBREAK_SECRET",
        "resource::FILE::/tmp/cbreak_cont",
    ) not in flows


def test_print_isolates_break_snapshots_handles_walrus_rebinds_and_loop_backedges(
    tmp_path: Path,
) -> None:
    source = """\
import os


def break_snapshot_isolated(items, cond):
    for _ in items:
        f = open("/tmp/before_if", "w")
        if cond:
            break
        else:
            f = open("/tmp/sibling_else", "w")
    else:
        f = open("/tmp/loop_else", "w")
    print(os.getenv("BREAK_ISOLATED"), file=f)


def walrus_rebind_to_none():
    f = open("/tmp/walrus_old", "w")
    _ = (f := None)
    print(os.getenv("WALRUS_NONE"), file=f)


def skippable_walrus_rebind_to_none(cond):
    f = open("/tmp/walrus_skip_old", "w")
    _ = cond and (f := None)
    print(os.getenv("WALRUS_SKIP_NONE"), file=f)


def walrus_rebind_to_non_handle(other):
    f = open("/tmp/walrus_other_old", "w")
    _ = (f := other)
    print(os.getenv("WALRUS_OTHER"), file=f)


def loop_rebind_after_print(items):
    f = open("/tmp/iter_first", "w")
    for _ in items:
        print(os.getenv("LOOP_BACKEDGE"), file=f)
        f = open("/tmp/iter_next", "w")


def while_rebind_after_print(flag):
    f = open("/tmp/while_first", "w")
    while flag:
        print(os.getenv("WHILE_BACKEDGE"), file=f)
        f = open("/tmp/while_next", "w")


def for_iterable_does_not_see_body():
    f = open("/tmp/iter_header", "w")
    for _ in [print(os.getenv("FOR_HEADER"), file=f)]:
        f = open("/tmp/iter_body_only", "w")
"""
    edges = _edges(tmp_path, source)
    flows = {(src, dst) for src, rel, dst in edges if rel == "FLOWS_TO"}

    assert ("resource::ENV::BREAK_ISOLATED", "resource::FILE::/tmp/before_if") in flows
    assert ("resource::ENV::BREAK_ISOLATED", "resource::FILE::/tmp/loop_else") in flows
    assert (
        "resource::ENV::BREAK_ISOLATED",
        "resource::FILE::/tmp/sibling_else",
    ) not in flows

    assert ("resource::ENV::WALRUS_NONE", _STDOUT) in flows
    assert (
        "resource::ENV::WALRUS_NONE",
        "resource::FILE::/tmp/walrus_old",
    ) not in flows

    assert ("resource::ENV::WALRUS_SKIP_NONE", _STDOUT) in flows
    assert (
        "resource::ENV::WALRUS_SKIP_NONE",
        "resource::FILE::/tmp/walrus_skip_old",
    ) in flows

    assert (
        "resource::ENV::WALRUS_OTHER",
        "resource::FILE::/tmp/walrus_other_old",
    ) not in flows
    assert ("resource::ENV::WALRUS_OTHER", _STDOUT) not in flows

    assert ("resource::ENV::LOOP_BACKEDGE", "resource::FILE::/tmp/iter_first") in flows
    assert ("resource::ENV::LOOP_BACKEDGE", "resource::FILE::/tmp/iter_next") in flows

    assert (
        "resource::ENV::WHILE_BACKEDGE",
        "resource::FILE::/tmp/while_first",
    ) in flows
    assert ("resource::ENV::WHILE_BACKEDGE", "resource::FILE::/tmp/while_next") in flows

    assert ("resource::ENV::FOR_HEADER", "resource::FILE::/tmp/iter_header") in flows
    assert (
        "resource::ENV::FOR_HEADER",
        "resource::FILE::/tmp/iter_body_only",
    ) not in flows
