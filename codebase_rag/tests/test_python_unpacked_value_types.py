"""A target of a literal-sequence unpacking takes the type of the value in its
position, and `self.<name>` attributes written in one unpacking take theirs
from position too (issue #4369). Before the fix, `r, w = Reader(), Writer()`
and `self.r, self.w = Reader(), Writer()` left every target untyped, so calls
on them were not linked when more than one class answered for the method."""

from __future__ import annotations

from collections.abc import Iterator
from pathlib import Path
from unittest.mock import MagicMock

import pytest
from tree_sitter import Node

from codebase_rag import constants as cs
from codebase_rag.graph_updater import GraphUpdater
from codebase_rag.parser_loader import load_parsers
from codebase_rag.parsers.py import ast_analyzer
from codebase_rag.tests.conftest import get_relationships, run_updater
from evals.cgr_graph import _StatefulIngestor

_SOURCE = """class Reader:
    def close(self):
        return "reader"


class Writer:
    def close(self):
        return "writer"


def pair():
    r, w = Reader(), Writer()
    return r.close() + " " + w.close()


def apart():
    r = Reader()
    w = Writer()
    return r.close() + " " + w.close()


class Pipe:
    def __init__(self):
        self.r, self.w = Reader(), Writer()

    def stop(self):
        return self.w.close()

    def close(self):
        return self.r.close()
"""


def _calls(
    temp_repo: Path, mock_ingestor: MagicMock, source: str
) -> set[tuple[str, str]]:
    (temp_repo / "main.py").write_text(source, encoding="utf-8")
    run_updater(temp_repo, mock_ingestor)
    prefix = f"{temp_repo.name}."
    return {
        (
            str(c.args[0][2]).removeprefix(prefix),
            str(c.args[2][2]).removeprefix(prefix),
        )
        for c in get_relationships(mock_ingestor, "CALLS")
    }


def _functions(node: Node) -> Iterator[Node]:
    for child in node.children:
        if child.type == "function_definition":
            yield child
        yield from _functions(child)


def _local_types_map(tmp_path: Path, source: str) -> dict[str, dict[str, str]]:
    repo = tmp_path / "proj"
    repo.mkdir()
    (repo / "main.py").write_text(source, encoding="utf-8")
    parsers, queries = load_parsers()
    updater = GraphUpdater(
        ingestor=_StatefulIngestor(), repo_path=repo, parsers=parsers, queries=queries
    )
    updater.run(force=True)
    tree = parsers[cs.SupportedLanguage.PYTHON].parse(source.encode())
    engine = updater.factory.type_inference.python_type_inference
    return {
        (n.child_by_field_name("name").text or b"").decode(): (
            engine.build_local_variable_type_map(n, "proj.main")
        )
        for n in _functions(tree.root_node)
    }


def test_tuple_assignment_types_each_target_from_its_value(
    temp_repo: Path, mock_ingestor: MagicMock
) -> None:
    calls = _calls(temp_repo, mock_ingestor, _SOURCE)
    assert ("main.pair", "main.Reader.close") in calls
    assert ("main.pair", "main.Writer.close") in calls
    # The control: separate assignments already resolved before the fix.
    assert ("main.apart", "main.Reader.close") in calls
    assert ("main.apart", "main.Writer.close") in calls


def test_tuple_assignment_to_self_attributes_types_each_attribute(
    temp_repo: Path, mock_ingestor: MagicMock
) -> None:
    calls = _calls(temp_repo, mock_ingestor, _SOURCE)
    assert ("main.Pipe.stop", "main.Writer.close") in calls
    assert ("main.Pipe.close", "main.Reader.close") in calls


def test_local_type_map_holds_the_value_type_per_position(tmp_path: Path) -> None:
    maps = _local_types_map(
        tmp_path,
        "class Reader:\n    pass\n\n"
        "class Writer:\n    pass\n\n"
        "def pair():\n    r, w = Reader(), Writer()\n    return r, w\n\n"
        "def paren():\n    (r, w) = (Reader(), Writer())\n    return r, w\n\n"
        "def listy():\n    [r, w] = [Reader(), Writer()]\n    return r, w\n\n"
        "def partial(unknown):\n    r, w, u = Reader(), Writer(), unknown()\n"
        "    return r, w, u\n\n"
        "def splat_target():\n    r, *rest = Reader(), Writer()\n    return r, rest\n\n"
        "def splat_value(xs):\n    r, w = *xs, Writer()\n    return r, w\n\n"
        "def splat_nested(xs):\n    r, w = (*xs,), Writer()\n    return r, w\n\n"
        "def mismatch():\n    r, w = Reader(),\n    return r, w\n\n"
        "def from_name():\n    a = Reader()\n    b = Writer()\n"
        "    r, w = a, b\n    return r, w\n",
    )
    assert maps["pair"]["r"] == "Reader"
    assert maps["pair"]["w"] == "Writer"
    assert maps["paren"]["r"] == "Reader"
    assert maps["paren"]["w"] == "Writer"
    assert maps["listy"]["r"] == "Reader"
    assert maps["listy"]["w"] == "Writer"
    # A position whose value cannot be typed stays out; its typed siblings
    # still are.
    assert maps["partial"]["r"] == "Reader"
    assert maps["partial"]["w"] == "Writer"
    assert "u" not in maps["partial"]
    # The target before a starred target still holds the first value; a
    # splat inside the values shifts positions, so nothing is paired.
    assert maps["splat_target"]["r"] == "Reader"
    assert "rest" not in maps["splat_target"]
    assert "r" not in maps["splat_value"]
    assert "w" not in maps["splat_value"]
    assert "r" not in maps["splat_nested"]
    assert "w" not in maps["splat_nested"]
    assert "r" not in maps["mismatch"]
    assert maps["from_name"]["r"] == "Reader"
    assert maps["from_name"]["w"] == "Writer"


def test_documented_corner_values_keep_the_type_name_convention(
    tmp_path: Path,
) -> None:
    """A position whose value is an annotated parameter takes the parameter's
    stored type, the same text `r = x` gives it, so `x: Reader | None` gives
    `Reader`."""
    maps = _local_types_map(
        tmp_path,
        "class Reader:\n    pass\n\n"
        "class Writer:\n    pass\n\n"
        "def annotated(x: Reader | None):\n    r, w = x, Writer()\n    return r, w\n",
    )
    assert maps["annotated"]["r"] == "Reader"
    assert maps["annotated"]["w"] == "Writer"


_NESTED = """class Reader:
    def close(self):
        return "reader"


class Writer:
    def close(self):
        return "writer"


class Pipe:
    def __init__(self):
        self.r, self.w = Reader(), Writer()

    def nested_unpacked(self):
        self.pipe.r, self.w = Reader(), Writer()
        return self.pipe.r.close()

    def nested_plain(self):
        self.pipe.r = Reader()
        return self.pipe.r.close()

    def stop(self):
        return self.r.close()
"""


def test_nested_attribute_targets_type_what_they_write(
    temp_repo: Path, mock_ingestor: MagicMock
) -> None:
    """`self.pipe.r` is a `Reader` right after it was given one, whatever
    `self.pipe` is, in an unpacking as in a plain assignment. It says nothing
    about `self.r`."""
    calls = _calls(temp_repo, mock_ingestor, _NESTED)
    for caller in ("nested_unpacked", "nested_plain", "stop"):
        closes = {
            callee
            for c, callee in calls
            if c == f"main.Pipe.{caller}" and callee.endswith(".close")
        }
        assert closes == {"main.Reader.close"}, caller


_SPLAT = """class Reader:
    def close(self):
        return "reader"


class Writer:
    def close(self):
        return "writer"


class Other:
    def close(self):
        return "other"


def swapped():
    return Writer(), Other()


class Pipe:
    def __init__(self):
        self.r, self.w = Reader(), Writer()

    def splat_reset(self):
        self.r, *rest = Writer(), Other()

    def call_reset(self):
        self.r, self.w = swapped()

    def splat_target(self):
        self.head, *self.tail = Reader(), Writer(), Other()

    def write_twice(self, values):
        self.known, self.known = values[0], Reader()
        self.unknown, self.unknown = Reader(), values[0]

    def stop(self):
        return self.r.close()

    def head_call(self):
        return self.head.close()

    def tail_call(self):
        return self.tail.close()

    def known_call(self):
        return self.known.close()

    def unknown_call(self):
        return self.unknown.close()
"""


def test_splat_and_unpaired_attribute_writes_invalidate_the_member_type(
    temp_repo: Path, mock_ingestor: MagicMock
) -> None:
    """A write whose value cannot be paired records an unknown member type
    instead of being dropped: `self.r, *rest = Writer(), Other()` and
    `self.r, self.w = swapped()` must stop `self.r.close()` from looking
    certainly `Reader.close`, while the target before a star still takes its
    value (Claven07 and CodeRabbit, PR #4374)."""
    calls = _calls(temp_repo, mock_ingestor, _SPLAT)
    assert ("main.Pipe.stop", "main.Reader.close") not in calls
    assert not [c for c in calls if c[0].endswith(".tail_call")]
    assert ("main.Pipe.head_call", "main.Reader.close") in calls
    # An attribute written twice in one statement keeps the last value.
    assert ("main.Pipe.known_call", "main.Reader.close") in calls
    assert ("main.Pipe.unknown_call", "main.Reader.close") not in calls


def test_literal_positions_type_unpacked_locals_like_plain_assignments(
    temp_repo: Path, tmp_path: Path, mock_ingestor: MagicMock
) -> None:
    """`head, tail = "", ""` types both targets `str`, and `0`/`[]` give
    `int`/`list`, as the same values do in a plain assignment (Claven07, PR
    #4374). A name bound by anything else as well keeps that other binding's
    type or none."""
    source = """class LoopContext:
    def index(self):
        return 0


class Other:
    def index(self):
        return 1


def literals():
    head, tail = "", ""
    return head, tail


def nums():
    a, b = 0, []
    return a, b


def literal_call(word):
    head, tail = "", ""
    return tail.index("x")


def literal_then_other():
    head, tail = "", ""
    head = Other()
    return head, tail


def literal_param(head):
    head, tail = "", ""
    return head, tail


def literal_for(head, xs):
    head, tail = "", ""
    for head in xs:
        pass
    return head, tail


def literal_then_literal():
    head, tail = "", ""
    head, tail = 1, 2
    return head, tail


def literal_after_literal():
    head = 0
    head, tail = "", ""
    return head, tail


def literal_then_int():
    head, tail = "", ""
    head = 0
    return head, tail
"""
    maps = _local_types_map(tmp_path, source)
    assert maps["literals"]["head"] == "str"
    assert maps["literals"]["tail"] == "str"
    assert maps["nums"]["a"] == "int"
    assert maps["nums"]["b"] == "list"
    assert maps["literal_then_other"]["head"] == "Other"
    assert "head" not in maps["literal_param"]
    assert "head" not in maps["literal_for"]
    # Literal-only bindings keep the literal type; the last literal wins.
    assert maps["literal_then_literal"]["head"] == "int"
    assert maps["literal_then_literal"]["tail"] == "int"
    assert maps["literal_after_literal"]["head"] == "str"
    assert maps["literal_then_int"]["head"] == "int"
    assert maps["literal_then_int"]["tail"] == "str"
    calls = _calls(temp_repo, mock_ingestor, source)
    assert ("main.literal_call", "main.LoopContext.index") not in calls


_SHADOWED = """from collections.abc import Callable


class Reader:
    def close(self):
        return "reader"


class Writer:
    def close(self):
        return "writer"


def make() -> Reader:
    return Reader()


def bare(Reader):
    r, w = Reader(), Writer()
    return r.close()


def annotated(Reader: Callable[[], Writer]):
    r, w = Reader(), make()
    return r.close()


def rebound():
    Reader = Writer
    r, w = Reader(), Writer()
    return r.close()


def own_factory():
    def make():
        return Writer()

    r, w = make(), Writer()
    return r.close()


def own_class():
    class Reader:
        def close(self):
            return "inner"

    r, w = Reader(), Writer()
    return r.close()


def closure():
    class Reader:
        def close(self):
            return "inner"

    def go():
        r, w = Reader(), Writer()
        return r.close()

    return go
"""


def test_value_called_by_a_name_the_function_binds_is_not_the_modules(
    temp_repo: Path, mock_ingestor: MagicMock
) -> None:
    """`def bare(Reader): r, w = Reader(), Writer()` calls whatever the caller
    passes, not the module's class `Reader` (Codex P2, PR #4415). A class the
    function defines itself is still what its name says."""
    closes = {
        (caller, callee)
        for caller, callee in _calls(temp_repo, mock_ingestor, _SHADOWED)
        if callee.endswith(".close")
    }
    assert closes == {
        ("main.annotated", "main.Writer.close"),
        ("main.own_class", "main.own_class.Reader.close"),
        ("main.closure.go", "main.closure.Reader.close"),
    }


_IDENTIFIER = """class Reader:
    def close(self):
        return "reader"


class Writer:
    def close(self):
        return "writer"


class Other:
    def close(self):
        return "other"


def opaque():
    return Other()


def literal_position():
    p = Reader()
    r, w = p, Writer()
    p = Other()
    return r.close()


def superseded(p: Reader):
    p = opaque()
    r, w = Reader(), p
    return w.close()

def superseded_tuple(p: tuple[Reader, Reader]):
    p = opaque()
    r, w = p
    return w.close()


def chained():
    p, q = Reader(), Writer()
    r, w = p, Writer()
    return r.close()


def chained_swapped():
    a, b = Reader(), Writer()
    c, d = b, a
    return c.close(), d.close()


def chained_literal():
    p, q = "", ""
    r, w = p, Writer()
    return r
"""


def test_identifier_value_is_read_at_the_unpacking_position(
    temp_repo: Path, tmp_path: Path, mock_ingestor: MagicMock
) -> None:
    """A bare-name value takes the type it holds where the unpacking
    stands, not the function-wide map's later binding; a rebinding before
    the unpacking supersedes an annotation (CodeRabbit, PR #4374).
    A target unpacked earlier carries its paired value along."""
    maps = _local_types_map(tmp_path, _IDENTIFIER)
    assert maps["literal_position"]["r"] == "Reader"
    # `opaque()` returns `Other()`: its value, not the superseded annotation.
    assert maps["superseded"]["w"].rsplit(".", 1)[-1] == "Other"
    # `p: tuple[Reader, Reader]` rebound before the unpack: unknown, not stale.
    assert "w" not in maps["superseded_tuple"]
    assert maps["chained"]["r"] == "Reader"
    assert maps["chained_swapped"]["c"] == "Writer"
    assert maps["chained_swapped"]["d"] == "Reader"
    assert maps["chained_literal"]["r"] == "str"
    calls = _calls(temp_repo, mock_ingestor, _IDENTIFIER)
    assert ("main.literal_position", "main.Reader.close") in calls
    assert ("main.superseded", "main.Other.close") in calls
    assert ("main.superseded_tuple", "main.Reader.close") not in calls
    assert ("main.chained", "main.Reader.close") in calls


_NONLOCAL = """class Reader:
    def close(self):
        return "reader"


class Writer:
    def close(self):
        return "writer"


class Other:
    def close(self):
        return "other"


def opaque():
    return Other()


def outer(p: Reader):
    r = opaque()

    def inner(p: Writer):
        nonlocal r
        r, unused = p, 0

    inner(Writer())
    return r.close()


def outer_constructor():
    def inner():
        nonlocal r
        r, unused = Writer(), 0

    inner()
    return r.close()
"""


def test_nested_nonlocal_unpacking_reads_its_value_in_the_inner_scope(
    temp_repo: Path, tmp_path: Path, mock_ingestor: MagicMock
) -> None:
    """The `nonlocal` unpacking's right-hand side belongs to the inner def:
    `p` there is the inner parameter, not the outer `p: Reader`, so the
    outer map keeps `Other` rather than the wrong `Reader` (CodeRabbit, PR
    #4374). A constructor call the inner body does not shadow still types
    the target."""
    calls = _calls(temp_repo, mock_ingestor, _NONLOCAL)
    assert ("main.outer", "main.Other.close") in calls
    assert ("main.outer", "main.Reader.close") not in calls
    maps = _local_types_map(tmp_path, _NONLOCAL)
    assert maps["outer"]["r"].rsplit(".", 1)[-1] == "Other"
    assert maps["outer_constructor"]["r"].rsplit(".", 1)[-1] == "Writer"


_CLS = """class Reader:
    def close(self):
        return "reader"


class Writer:
    def close(self):
        return "writer"


class Plain:
    @classmethod
    def build(cls):
        cls.w = Writer()

    @classmethod
    def stop(cls):
        w = cls.w
        return w.close()

    def stop_self(self):
        return self.w.close()


class Unpacked:
    @classmethod
    def build(cls):
        cls.r, cls.w = Reader(), Writer()

    @classmethod
    def stop(cls):
        w = cls.w
        return w.close()

    def stop_self(self):
        return self.w.close()


def fetch_plain(p: Plain):
    return p.w.close()


def fetch_unpacked(p: Unpacked):
    return p.w.close()
"""


def test_cls_unpacking_matches_plain_cls_assignment(
    temp_repo: Path, mock_ingestor: MagicMock
) -> None:
    """`cls.r, cls.w = Reader(), Writer()` in a classmethod behaves as the
    plain `cls.w = Writer()` does: a sibling classmethod reading `w = cls.w`
    and an instance method reading `self.w` reach `Writer.close` exactly,
    and an externally typed receiver too (Claven07, PR #4374)."""
    calls = _calls(temp_repo, mock_ingestor, _CLS)
    for caller in (
        "main.Plain.stop",
        "main.Unpacked.stop",
        "main.Plain.stop_self",
        "main.Unpacked.stop_self",
        "main.fetch_plain",
        "main.fetch_unpacked",
    ):
        assert (caller, "main.Writer.close") in calls, caller


def test_repeated_unpacking_targets_use_last_write(
    temp_repo: Path, mock_ingestor: MagicMock
) -> None:
    source = """class Reader:
    def close(self):
        return "reader"

class Writer:
    def close(self):
        return "writer"

def repeated():
    r, r = Reader(), Writer()
    return r.close()

def reversed_repeat():
    r, r = Writer(), Reader()
    return r.close()

def chained():
    r, r = Reader(), Writer()
    x, y = r, Reader()
    return x.close(), y.close()

def unknown_last(value):
    r, r = Reader(), value
    return r.close()

def overwritten_nested():
    r, (r, s) = Reader(), (Writer(), Writer())
    return r.close()
"""
    calls = _calls(temp_repo, mock_ingestor, source)
    assert ("main.repeated", "main.Writer.close") in calls
    assert ("main.repeated", "main.Reader.close") not in calls
    assert ("main.reversed_repeat", "main.Reader.close") in calls
    assert ("main.reversed_repeat", "main.Writer.close") not in calls
    assert ("main.chained", "main.Writer.close") in calls
    assert ("main.chained", "main.Reader.close") in calls
    assert ("main.unknown_last", "main.Reader.close") not in calls
    assert ("main.unknown_last", "main.Writer.close") not in calls
    assert ("main.overwritten_nested", "main.Reader.close") not in calls
    # A nested final write pairs no value, so the type is unknown: no edge
    assert ("main.overwritten_nested", "main.Writer.close") not in calls


_READS = """class Reader:
    def close(self):
        return "reader"


class Writer:
    def close(self):
        return "writer"


class Other:
    def close(self):
        return "other"


def pair() -> tuple[Other, Reader]:
    return Other(), Reader()


def same_statement():
    p, q = Reader(), Writer()
    r, p = p, Other()
    return r.close()


def swapped():
    a, b = Reader(), Writer()
    a, b = b, a
    c, d = a, b
    return c.close()


def shadowed(Reader):
    p = Reader()
    r, w = p, Writer()
    return r.close()


def subscripted(pairs):
    a, b = pairs[0]
    r, w = b, Writer()
    return r


def from_call():
    a, b = pair()
    r, w = b, Writer()
    return r.close()


def from_parameter(p: tuple[Other, Reader]):
    a, b = p
    r, w = b, Writer()
    return r.close()


def parameter_rebound_later(p: Reader):
    r, w = p, Writer()
    p = Other()
    return r.close()


def parameter_rebound_before(p: Reader, q):
    p = q
    r, w = p, Writer()
    return r.close()


def with_target_reused():
    with Reader() as p:
        r, w = p, Writer()
        r.close()
    with Writer() as p:
        pass


def declared():
    p: list[Reader] = []
    r, w = p, Writer()
    for item in r:
        item.close()


def declared_apart(pairs):
    p: Reader
    p = pairs[0]
    r, w = p, Writer()
    return r.close()


def declared_apart_unpacked(pairs):
    p: Reader
    p, q = pairs[0]
    r, w = p, Writer()
    return r.close()


def declared_then_rebound(pairs):
    p: Reader
    p = pairs[0]
    p = pairs[1]
    r, w = p, Writer()
    return r.close()


def walrus_of_itself():
    p = Reader()
    print(p := p)
    r, w = p, Writer()
    return r.close()


def written_twice():
    p, p = Writer(), Reader()
    r, w = p, Writer()
    return r.close()


def target_twice():
    r, r = Writer(), Reader()
    return r.close()


def starred_over():
    r, *r = Reader(), Writer()
    return r.close()


def nested_over():
    p, (p, s) = Reader(), (Writer(), Writer())
    r, w = p, Writer()
    return r.close(), s


def starred():
    first, *rest, last = Reader(), Other(), Other(), Writer()
    r, w = first, last
    r.close()
    return rest
"""


def test_unpacked_name_has_the_type_it_was_read_with(
    temp_repo: Path, tmp_path: Path, mock_ingestor: MagicMock
) -> None:
    """The nearest binding before the unpacking types a bare name, through a
    call's or a parameter's `tuple[...]` too. A statement's own targets are
    bound after its values are read, the last one of a name bound twice
    counts, a bare `p: Reader` types the first binding after it alone, and a
    callee the function binds is not the module's class (CodeRabbit, PR #4374).
    A `with` target bound again later has no known type at the unpacking,
    rather than the later one, nor has a name whose last target is starred or a
    nested pattern."""
    closes: dict[str, set[str]] = {}
    for caller, callee in _calls(temp_repo, mock_ingestor, _READS):
        if callee.endswith(".close"):
            closes.setdefault(caller.removeprefix("main."), set()).add(callee)
    reader = {"main.Reader.close"}
    assert closes == {
        "same_statement": reader,
        "swapped": {"main.Writer.close"},
        "from_call": reader,
        "from_parameter": reader,
        "parameter_rebound_later": reader,
        "declared": reader,
        "declared_apart": reader,
        "declared_apart_unpacked": reader,
        "walrus_of_itself": reader,
        "written_twice": reader,
        "target_twice": reader,
        "starred": reader,
    }
    assert "r" not in _local_types_map(tmp_path, _READS)["subscripted"]


def test_bindings_are_read_once_for_all_unpackings(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Each unpacked name and literal asks what binds it. Walking the body for
    each answer is quadratic in a generated function of many unpackings."""

    def walks(count: int) -> int:
        lines = ["    p, q = Reader(), Writer()"]
        for i in range(count):
            lines += [f"    r{i}, w{i} = p, q", f'    s{i}, n{i} = "", 0']
        walked = 0
        folder = tmp_path / str(count)
        folder.mkdir()
        bindings_in = ast_analyzer._bindings_in

        def counted(scope: Node, **kwargs: bool) -> Iterator[tuple[Node, Node]]:
            nonlocal walked
            walked += 1
            return bindings_in(scope, **kwargs)

        with monkeypatch.context() as patch:
            patch.setattr(ast_analyzer, "_bindings_in", counted)
            types = _local_types_map(
                folder,
                "class Reader: ...\n\n\nclass Writer: ...\n\n\n"
                "def f():\n" + "\n".join(lines) + "\n",
            )["f"]
        assert (types[f"r{count - 1}"], types[f"s{count - 1}"]) == ("Reader", "str")
        return walked

    assert walks(40) == walks(4)
