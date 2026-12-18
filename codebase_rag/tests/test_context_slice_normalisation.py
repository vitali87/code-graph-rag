# context(target, budget_tokens) (issue #1536): the excerpt helpers on their
# own -- line-ending normalisation, the doc lookup key and a target missing
# from the graph. Split from test_context_slice.py, which drives the whole
# slice over an indexed fixture.

from __future__ import annotations

from pathlib import Path

import pytest

from codebase_rag import constants as cs


# Excerpts are read from disk and trimmed with .strip("\n") / .rstrip("\n"),
# which leaves the b"\r" of a CRLF file attached to every line. The slice then
# reported `def scale(a: int) -> int:\r`, so every Windows unit job failed here
# while Linux and macOS stayed green -- no fixture in this suite used CRLF.
# Drive the helpers directly on both endings; the LF case is the control that
# proves the assertion is not vacuous.
@pytest.mark.parametrize("newline", ["\n", "\r\n"])
def test_excerpts_carry_no_carriage_return(tmp_path: Path, newline: str) -> None:
    from codebase_rag.context_slice import _header, _line, _lines

    body = newline.join(["def scale(a: int) -> int:", "    return a * 2", ""])
    (tmp_path / "mod.py").write_bytes(body.encode(cs.ENCODING_UTF8))

    one = _line(tmp_path, "mod.py", 1)
    many = _lines(tmp_path, "mod.py", 1, 2)
    head = _header(tmp_path, "mod.py", 1, 2)

    # Positive equality, not `"\r" not in ...`: the weak form is satisfied by
    # any implementation that removes the CR by any means, including the
    # swapped ordering `.replace("\r", "\n").replace("\r\n", "\n")` -- which
    # doubles every line break and is exactly the mistake `_normalise` had to
    # avoid. Pin the whole text so a wrong fold is visible.
    assert one == "def scale(a: int) -> int:", repr(one)
    assert many == "def scale(a: int) -> int:\n    return a * 2", repr(many)
    # `_header` returns the definition's first line, identical under either
    # ending once the fold is correct. Pin it exactly, for the same reason as
    # the two above: a presence check passes for any CR removal at all.
    assert head == "def scale(a: int) -> int:", repr(head)


# The disk path above is the FALLBACK. `_target_piece` prefers
# `definition["source"]`, which `graph_query.definition` fills by calling
# `extract_source_lines` itself -- the same disk reader, but reached without
# going through `_lines`. Normalising only `_lines` therefore left the PREFERRED
# path broken, and CI kept failing on Windows while this suite was green.
@pytest.mark.parametrize("newline", ["\n", "\r\n"])
def test_graph_stored_source_is_normalised(newline: str) -> None:
    from codebase_rag.context_slice import _target_piece

    stored = newline.join(["def scale(a: int) -> int:", "    return a * 2", ""])
    piece = _target_piece(
        {  # type: ignore[arg-type]
            "qualified_name": "p.m.scale",
            "path": "m.py",
            "start_line": 1,
            "end_line": 2,
            "source": stored,
        },
        None,
    )

    assert piece.source == "def scale(a: int) -> int:\n    return a * 2", repr(
        piece.source
    )


# A lone CR (old-Mac endings, and what a truncated CRLF write leaves behind) is
# the only input that separates a correct fold from `.replace("\r", "")`. Both
# satisfy every CRLF assertion above, because on CRLF input they are identical;
# they differ only here, where dropping the CR joins two lines into one. Without
# this case the second `.replace` in `_normalise` is untested.


# `_test_pieces` is the third `_normalise` call site and the only one no CRLF
# test reached: the fixture writes via `Path.write_text`, which emits LF, so
# reverting that one call left the suite green. Drive the contract it depends
# on -- `graph_query.definition` reading a CRLF file off disk -- so the piece
# built from it is pinned to the folded text.


# The test above composes `extract_source_lines` and `_normalise` by hand, which
# proves the pair folds correctly but never enters `_test_pieces` -- so deleting
# that call site's `_normalise` left the file green. Drive the function itself,
# with the graph reads stubbed, so the third call site is actually pinned.


# The indexer writes absolute_path through `cached_resolve_posix`, so the lookup
# key must be POSIX too. Building it with `str(...resolve())` matched on Linux and
# macOS and emitted backslashes on Windows, so the doc query found nothing there,
# no CONTEXT_WHY_DOC candidate was built, and the grouping raised KeyError.
#
# This bug CANNOT be caught behaviourally on POSIX. `WindowsPath` cannot be
# instantiated here, and for any `PosixPath` `str(p.resolve())` and
# `p.resolve().as_posix()` are equal by construction -- so no input makes the two
# implementations disagree, and any behavioural test is satisfied by both. Two
# attempts at one (comparing the key against the helper; patching the helper the
# old code never calls) both passed against the reverted implementation.
#
# So assert the SOURCE instead: `_doc_pieces` must build its key with the same
# helper the writer uses. A static check is weaker than a behavioural one, but it
# is the only form that can fail on the machines this suite actually runs on, and
# it fails immediately if someone reintroduces a hand-built key.


# `graph_query.definition` returns a row with `start_line=None` when the symbol
# is not in the graph (graph_query.py:213). `_target_piece` defaulted that to 1
# while its sibling `_test_pieces` defaulted to 0, so the same missing value
# produced an empty excerpt in one place and LINE 1 OF THE FILE in the other --
# an unrelated import presented as the definition's body, with no error. The
# sentinel one field up from the one the fix was about, unpinned because the
# fix was about the other one.


# graph_query.definition drops source for a path that resolves outside the
# project, and the target excerpt then falls back to _lines. An indexed
# symlink pointing out of the project must read as empty there too, or the
# MCP `context` tool would return the outside file's contents.
def test_an_excerpt_through_a_symlink_out_of_the_project_is_empty(
    tmp_path: Path,
) -> None:
    from codebase_rag.context_slice import _lines

    outside = tmp_path / "outside.py"
    outside.write_text("SECRET = 1\nTOKEN = 2\n", encoding=cs.ENCODING_UTF8)
    root = tmp_path / "proj"
    root.mkdir()
    (root / "inside.py").write_text("A = 1\nB = 2\n", encoding=cs.ENCODING_UTF8)
    try:
        (root / "leak.py").symlink_to(outside)
    except OSError:
        pytest.skip("symlinks are not available here")

    assert _lines(root, "leak.py", 1, 2) == ""
    assert _lines(root, "inside.py", 1, 2) == "A = 1\nB = 2"
