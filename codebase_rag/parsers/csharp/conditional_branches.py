"""Every branch of a C# file's conditionals, read.

tree-sitter-c-sharp reads the first branch of an `#if` and makes one token of
everything from its `#elif` or `#else` to the `#endif`. A member declared under
`#else` is as much part of the file as the one under `#if`, and which of them a
build compiles is not known here, so the directives of such a conditional are
blanked and the file is parsed again.
"""

from __future__ import annotations

import re
from collections.abc import Iterator
from typing import NamedTuple

from tree_sitter import Node, Parser, Tree

from ... import constants as cs
from ..utils import syntax_faults

_ALTERNATIVE = re.compile(rb"#[ \t]*el")
_DIRECTIVE = re.compile(rb"^[ \t]*#[ \t]*(if|elif|else|endif)\b[^\r\n]*", re.MULTILINE)


class _Directive(NamedTuple):
    word: bytes
    start: int
    end: int
    # The `#` of a directive the grammar reads, or the token of the branches
    # it skips, for the directives in that.
    node: Node


type _Group = list[_Directive]


def with_every_branch(parser: Parser, tree: Tree, source: bytes) -> tuple[Tree, bytes]:
    """The tree and the source it was read from, all of its branches in both.

    Each round uncovers the conditionals nested in the branches of the last
    one. A conditional whose branches do not parse side by side keeps the
    first alone.
    """
    if _ALTERNATIVE.search(source) is None:
        return tree, source
    faults = len(syntax_faults(tree.root_node))
    refused: set[int] = set()
    while groups := _unread_groups(tree.root_node, source, refused):
        pending = [groups]
        while pending:
            batch = pending.pop()
            joined = _without_directives(source, batch)
            retry = parser.parse(joined)
            found = len(syntax_faults(retry.root_node))
            if found <= faults:
                tree, source, faults = retry, joined, found
            elif len(batch) == 1:
                refused.add(batch[0][0].start)
            else:
                half = len(batch) // 2
                pending += [batch[:half], batch[half:]]
    return tree, source


def _unread_groups(root: Node, source: bytes, refused: set[int]) -> list[_Group]:
    groups: list[_Group] = []
    opened: list[_Group] = []
    for directive in _directives(root, source):
        if directive.word == b"if":
            opened.append([directive])
        elif opened:
            opened[-1].append(directive)
            if directive.word == b"endif":
                group = opened.pop()
                if group[0].start not in refused and _holds_whole_branches(group):
                    groups.append(group)
    return groups


def _directives(root: Node, source: bytes) -> Iterator[_Directive]:
    for found in _DIRECTIVE.finditer(source):
        start = source.index(b"#", found.start())
        node = root.descendant_for_byte_range(start, start + 1)
        # A line of a string or a comment is no directive.
        if node is not None and node.type in cs.CSHARP_DIRECTIVE_NODES:
            yield _Directive(found.group(1), start, found.end(), node)


def _holds_whole_branches(group: _Group) -> bool:
    """Whether a branch is skipped that can be read beside the first one.

    The directives of such a conditional all stand in one list of members or
    statements, each branch holding whole ones. The two bodies of `void M()
    #if A => X(); #else => Y(); #endif` are alternatives for one place.
    """
    first, second, last = group[0], group[1], group[-1]
    if (
        second.node.type != cs.TS_CSHARP_PREPROC_ELSE
        or second.node.start_byte != second.start
    ):
        return False
    return _list_of(first, first) == _list_of(second, first) == _list_of(last, first)


def _list_of(directive: _Directive, opening: _Directive) -> Node | None:
    # What stands at the end of a file is outside the file-scoped namespace
    # the rest of it is in. An `#if` around the `namespace N;` itself does
    # hold alternatives for one place.
    holder = directive.node.parent
    if (
        holder is not None
        and holder.type == cs.TS_CSHARP_FILE_SCOPED_NAMESPACE_DECLARATION
        and holder.start_byte < opening.start
    ):
        return holder.parent
    return holder


def _without_directives(source: bytes, groups: list[_Group]) -> bytes:
    # Spaces for the directives, so that no offset or line moves.
    joined = bytearray(source)
    for group in groups:
        for _word, start, end, _node in group:
            joined[start:end] = b" " * (end - start)
    return bytes(joined)
