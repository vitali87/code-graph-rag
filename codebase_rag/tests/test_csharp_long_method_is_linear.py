"""A call in a long C# method costs no more to resolve than one in a short one.

Generated C# (an Entity Framework compiled model, say) declares thousands of
locals and lambdas in one method. Each call used to read all of them again:
the block's declarations, the method's binders, and the scope of every lambda
whose parameter has the same name.
"""

from __future__ import annotations

import sys
from collections.abc import Callable
from pathlib import Path
from types import FrameType
from unittest.mock import MagicMock

import pytest
from tree_sitter import Node

from codebase_rag.parser_loader import load_parsers
from codebase_rag.parsers.csharp import utils as csharp_utils
from codebase_rag.tests.conftest import get_relationships, run_updater

SKIP = "c_sharp"
_CSHARP_PARSERS = str(Path(csharp_utils.__file__).parent)

_TYPES = """
namespace N {
  public class Left { public void Go() {} }
  public class Right { public void Go() {} }
"""


def _method(body: str, members: str = "") -> str:
    return (
        f"{_TYPES}  public class Model {{\n{members}\n"
        "    public Left Make() { return new Left(); }\n"
        "    public void Use(System.Action<Left> use) {}\n"
        f"    public void Build() {{\n{body}\n    }}\n  }}\n}}\n"
    )


def _index(project: Path, ingestor: MagicMock, source: str) -> set[tuple[str, str]]:
    project.mkdir(exist_ok=True)
    # Bytes, so the line ends and every offset are the same on Windows.
    (project / "Model.cs").write_bytes(source.encode())
    ingestor.reset_mock()
    run_updater(project, ingestor, skip_if_missing=SKIP)
    return {
        (str(call.args[0][2]), str(call.args[2][2]))
        for call in get_relationships(ingestor, "CALLS")
    }


def _callees(edges: set[tuple[str, str]], caller: str = ".Model.Build") -> set[str]:
    return {
        ".".join(callee.split("(")[0].split(".")[-2:])
        for source, callee in edges
        if source.endswith(caller)
    }


def _work(project: Path, ingestor: MagicMock, source: str) -> int:
    """Calls made to and from the C# resolver while `source` is indexed."""
    made = 0

    def count(frame: FrameType, event: str, _arg: str | None) -> None:
        nonlocal made
        if event in ("call", "c_call") and frame.f_code.co_filename.startswith(
            _CSHARP_PARSERS
        ):
            made += 1

    project.mkdir(exist_ok=True)
    before = sys.getprofile()
    sys.setprofile(count)
    try:
        edges = _index(project, ingestor, source)
    finally:
        sys.setprofile(before)
    assert _callees(edges) >= {"Left.Go"}, "fixture guard: no call was resolved"
    return made


def _typed_locals(count: int) -> str:
    return _method(
        "\n".join(f"      var p{i} = Make(); p{i}.Go();" for i in range(count))
    )


def _unread_locals(count: int) -> str:
    # What `Outside.Get()` returns is not known, so the name is looked for in
    # the block to tell it from a type.
    return _method(
        "      new Left().Go();\n"
        + "\n".join(f"      var u{i} = Outside.Get(); u{i}.Go();" for i in range(count))
    )


def _lambdas(count: int) -> str:
    return _method("\n".join("      Use((Left it) => it.Go());" for _ in range(count)))


@pytest.mark.parametrize("source", [_typed_locals, _unread_locals, _lambdas])
def test_twice_the_method_is_not_four_times_the_work(
    temp_repo: Path, mock_ingestor: MagicMock, source: Callable[[int], str]
) -> None:
    short = _work(temp_repo / "short", mock_ingestor, source(150))
    long = _work(temp_repo / "long", mock_ingestor, source(300))

    assert long < short * 2.3, (
        f"{short} calls for 150 statements and {long} for 300: linear is about "
        f"{short * 2}"
    )


def test_a_lambda_parameter_takes_the_type_of_its_own_lambda(
    temp_repo: Path, mock_ingestor: MagicMock
) -> None:
    body = "\n".join(
        [
            "      Use((Left it) => it.OnlyLeft());",
            "      Use((Right it) => it.OnlyRight());",
        ]
        * 3
    )
    source = _method(body).replace(
        "class Left {", "class Left { public void OnlyLeft() {} "
    )
    source = source.replace(
        "class Right {", "class Right { public void OnlyRight() {} "
    )

    callees = _callees(_index(temp_repo / "own", mock_ingestor, source))

    assert "Left.OnlyLeft" in callees
    assert "Right.OnlyRight" in callees


def test_a_lambda_parameter_does_not_reach_past_its_lambda(
    temp_repo: Path, mock_ingestor: MagicMock
) -> None:
    """Between and after the lambdas, `it` is the field of that name."""
    source = _method(
        "      Use((Left it) => {});\n      it.Go();\n      Use((Left it) => {});",
        members="    private Right it;",
    )

    callees = _callees(_index(temp_repo / "past", mock_ingestor, source))

    assert "Right.Go" in callees
    assert "Left.Go" not in callees


def test_a_name_is_a_local_here_and_a_lambda_parameter_there(
    temp_repo: Path, mock_ingestor: MagicMock
) -> None:
    source = _method(
        "      { Right it = Outside.Get(); it.Go(); }\n      Use((Left it) => it.Go());"
    )

    callees = _callees(_index(temp_repo / "both", mock_ingestor, source))

    assert callees >= {"Left.Go", "Right.Go"}


_OVERLOADS = """    public void Pick(Left left) {}
    public void Pick(Right right) {}
    public void Pick(object other) {}"""


def _picked(edges: set[tuple[str, str]]) -> set[str]:
    return {callee.rsplit("(")[-1] for _, callee in edges if ".Pick(" in callee}


def test_blocks_side_by_side_keep_their_own_locals(
    temp_repo: Path, mock_ingestor: MagicMock
) -> None:
    left = "      { Left one = Outside.Get(); Pick(one); }\n"
    right = "      { Right one = Outside.Get(); Pick(one); }\n"

    both = _index(
        temp_repo / "both", mock_ingestor, _method(left + right, members=_OVERLOADS)
    )
    one = _index(temp_repo / "one", mock_ingestor, _method(right, members=_OVERLOADS))

    assert _picked(both) == {"Left)", "Right)"}
    assert _picked(one) == {"Right)"}


def test_of_a_name_declared_twice_the_first_is_read(
    temp_repo: Path, mock_ingestor: MagicMock
) -> None:
    """Both branches of an `#if` stand in the tree, so a name can have two."""
    source = _method(
        "      Left one = Outside.Get();\n      Right one = Outside.Get();\n"
        "      Pick(one);",
        members=_OVERLOADS,
    )

    assert _picked(_index(temp_repo / "twice", mock_ingestor, source)) == {"Left)"}


def test_an_edit_that_moves_nothing_is_read_again(
    temp_repo: Path, mock_ingestor: MagicMock
) -> None:
    project = temp_repo / "edited"
    lines = "      Use((Left_ it) => it.Go());\n      Left_ one = null; one.Go();"

    first = _index(project, mock_ingestor, _method(lines.replace("Left_", "Left ")))
    second = _index(project, mock_ingestor, _method(lines.replace("Left_", "Right")))

    assert "Left.Go" in _callees(first)
    assert "Right.Go" in _callees(second)
    assert "Left.Go" not in _callees(second)


def _tree(source: str) -> Node:
    parsers, _ = load_parsers()
    if SKIP not in parsers:
        pytest.skip("the C# grammar is not installed")
    return parsers[SKIP].parse(source.encode()).root_node


def _identifiers(root: Node) -> list[Node]:
    found, stack = [], [root]
    while stack:
        node = stack.pop()
        stack.extend(node.children)
        if node.type == "identifier" and node.text:
            found.append(node)
    return sorted(found, key=lambda node: node.start_byte)


def test_only_binders_a_type_map_does_not_model_are_past_it() -> None:
    root = _tree("class C { void M() { { T it = F(); G(it); } H((U it) => K(it)); } }")
    in_block = next(n for n in _identifiers(root) if n.parent.type == "argument")
    in_lambda = [n for n in _identifiers(root) if n.text == b"it"][-1]

    assert csharp_utils.binders_past_the_map_at(in_block) == {}
    past = csharp_utils.binders_past_the_map_at(in_lambda)
    assert [node.parent.type for node in past.values()] == ["parameter"]


def _scopes(*spans: tuple[int, int]) -> csharp_utils._NestedScopes:
    labels = _identifiers(_tree(f"class C {{ int {', '.join('abcdef')}; }}"))[1:]
    return csharp_utils._NestedScopes.of(
        csharp_utils._Binder(label, *span)
        for label, span in zip(labels, spans, strict=False)
    )


def test_each_scope_knows_the_one_around_it() -> None:
    nested = _scopes((0, 90), (10, 80), (10, 40), (50, 60))

    assert nested.around == (None, 0, 1, 1)


def test_scopes_side_by_side_do_not_lead_to_each_other() -> None:
    """A site past thousands of lambdas would otherwise try each of them."""
    apart = _scopes((0, 10), (20, 30), (40, 50))

    assert apart.around == (None, None, None)


def test_of_two_scopes_that_start_together_the_smaller_is_nearer() -> None:
    root = _tree("class C { int abc; }")
    site = _identifiers(root)[1]
    start, end = site.start_byte, site.end_byte
    for spans in (((start, end), (start, end + 9)), ((start, end + 9), (start, end))):
        scopes = _scopes(*spans)
        nearest = scopes.nearest(site)
        assert nearest == next(b.node for b in scopes.binders if b.end == end)


def test_a_site_outside_every_scope_has_no_binder() -> None:
    site = _identifiers(_tree("class C { int abc; }"))[1]
    before, after = (0, site.start_byte), (site.end_byte, site.end_byte + 9)
    short = (site.start_byte, site.end_byte - 1)

    assert _scopes(before, after, short).nearest(site) is None
    assert _scopes().nearest(site) is None


_EVERY_BINDER = """
class C {
  int M(int x, object[] xs) {
    foreach (var y in xs) { F(y); foreach (var z in xs) { F(z, y); } F(y); }
    if (x is int y) { F(y); }
    lock (xs) { if (G(out var y)) F(y); }
    var (a, b) = H(a: x);
    try { F(a, b); } catch (E e) when (e.Bad) { F(e); }
    try { F(x); } catch (E e) { K((e) => F(e), e); F(e); }
    K((q) => K((q) => F(q), q), (q) => { F(q); }, q => q + 1);
    switch (x) { case int n when n > 1: F(n); break; case long n: F(n); break; }
    var r = from q in q.All() let w = q join j in js on q equals j.K into g
            where g.Any(q => q > w) select q into q orderby q select F(q);
    int Inner(int x) { return F(x, a); }
    return Inner(x) + F(y);
  }
  int P { get { var x = 1; return x; } }
}
"""


def test_the_nearest_scope_is_the_one_a_look_at_every_scope_finds() -> None:
    sites = _identifiers(_tree(_EVERY_BINDER))
    found = {name: 0 for name in ("x", "y", "q", "e", "n")}

    for site in sites:
        member = csharp_utils._value_member(site)
        if member is None:
            continue
        for name, binders in csharp_utils._member_binders(member).items():
            nearest = None
            for scope in sorted(
                (b for b in binders if b.start <= site.start_byte <= b.end),
                key=lambda b: b.start - b.end,
            ):
                nearest = scope if site.end_byte <= scope.end else nearest
            expected = nearest.node if nearest is not None else None
            assert csharp_utils.value_binder_at(site, name) == expected
            if expected is not None and name in found:
                found[name] += 1

    assert all(found.values()), f"fixture guard: a name was never in scope: {found}"
