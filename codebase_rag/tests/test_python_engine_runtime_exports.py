"""What a Python module's names hold once it has run, on the Rust engine
against Python's.

docs/reports/PHASE4_PYTHON.md, step 4a: the engine follows a module's
statements in order, each way through its branches, loops, `try`s, `with`s and
`match`es by itself until the ways meet, and says what every name holds in the
end (`python_engine.python_read`). These tests run the import processor, which
asks `parsers/python_runtime_exports.py`, over the same files and hold the two
equal as the project index writes them, so the order of the names counts too:
on the corners of each rule, on generated modules and on every source the
tests write that imports something.
"""

from __future__ import annotations

import itertools
import random
from collections.abc import Sequence
from pathlib import Path
from unittest.mock import MagicMock

import pytest

from codebase_rag import constants as cs
from codebase_rag import python_engine
from codebase_rag.handoff import _runtime_value
from codebase_rag.parser_loader import load_parsers
from codebase_rag.parsers.import_processor import ImportProcessor
from codebase_rag.parsers.python_runtime_exports import PythonRuntimeExports
from codebase_rag.tests.python_engine_corpus import (
    python_project,
    written_import_snippets,
)
from codebase_rag.tests.python_runtime_corpus import generated_runtime_sources
from codebase_rag.types_defs import JsonValue, PythonClaim
from codebase_rag.utils.source_encoding import grammar_bytes

PYTHON = cs.SupportedLanguage.PYTHON
_PROJECT = "demo"
_SEED = 3629
_GENERATED = 3_000
_SHOWN = 3


def _claims(repo: Path, sources: Sequence[str]) -> list[PythonClaim]:
    repo.mkdir()
    claims: list[PythonClaim] = []
    for number, source in enumerate(sources):
        path = f"m{number}.py"
        (repo / path).write_text(source, encoding="utf-8")
        claims.append(PythonClaim(path, f"{_PROJECT}.m{number}"))
    return claims


def _engines(
    repo: Path, claims: Sequence[PythonClaim]
) -> list[PythonRuntimeExports | None]:
    read = python_engine.python_read(repo, claims, python_project(repo, _PROJECT))
    return [None if file is None else file.runtime for file in read]


def _pythons(
    repo: Path, claims: Sequence[PythonClaim]
) -> list[PythonRuntimeExports | None]:
    parsers, queries = load_parsers()
    processor = ImportProcessor(
        repo_path=repo, project_name=_PROJECT, ingestor=MagicMock()
    )
    for path, module_qn in claims:
        file = repo / path
        source = grammar_bytes(file.read_bytes(), PYTHON, file)
        root = parsers[PYTHON].parse(source).root_node
        processor.parse_imports(root, module_qn, PYTHON, queries)
    return [processor.python_runtime_export_states.get(qn) for _, qn in claims]


def _written(runtime: PythonRuntimeExports | None) -> JsonValue:
    return None if runtime is None else _runtime_value(runtime)


def _assert_same(repo: Path, sources: Sequence[str]) -> list[JsonValue]:
    claims = _claims(repo, sources)
    engines = [_written(runtime) for runtime in _engines(repo, claims)]
    pythons = [_written(runtime) for runtime in _pythons(repo, claims)]
    apart = [
        f"{source}\nengine {engine}\npython {python}"
        for source, engine, python in zip(sources, engines, pythons, strict=True)
        if engine != python
    ]
    assert not apart, f"{len(apart)} differ\n" + "\n\n".join(apart[:_SHOWN])
    return engines


_OPENING = "from m import f, g\n"
_CHAIN = tuple(f"a{number}" for number in range(10))
# What a module writes, and what its names hold in the end: each way with the
# names in the order they were bound last, None for one that is not known, a
# number for one of the reads a star import may have answered (`late`).
RULES: dict[str, tuple[str, JsonValue]] = {
    "a definition takes the name of an import": (
        f"{_OPENING}def f(): pass\n",
        {"paths": [[["g", "m.g"], ["f", None]]]},
    ),
    "a name alone passes on what it holds": (
        "from m import f, g\nh = f\ni = j = f.attr\nk: T = (g)\nl: T\n",
        {
            "paths": [
                [
                    ["f", "m.f"],
                    ["g", "m.g"],
                    ["h", "m.f"],
                    ["i", "m.f.attr"],
                    ["j", "m.f.attr"],
                    ["k", "m.g"],
                ]
            ]
        },
    ),
    "every other way to write a name leaves it unknown": (
        "from m import a, b, c, d, e, f, g\nprint(a := 1)\ndel b\nc += 1\n"
        "type d = int\ntype e[T] = T\n@(f := x)\nclass C: g = 1\n",
        {
            "paths": [
                [["g", "m.g"], *([name, None] for name in ("a", "b", "c", "d"))]
                + [["e", None], ["f", None], ["C", None]]
            ]
        },
    ),
    "every value is read before the first name is bound": (
        f"{_OPENING}f, g = g, f\na, *b = f, g\n",
        {"paths": [[["f", "m.g"], ["g", "m.f"], ["b", None], ["a", None]]]},
    ),
    "ways that agree keep what they agree on": (
        f"{_OPENING}if x:\n    h = f\n    i = f\nelse:\n    h = f\n    i = g\n",
        {"paths": [[["f", "m.f"], ["g", "m.g"], ["h", "m.f"], ["i", None]]]},
    ),
    "what only a type checker runs is not followed": (
        f"{_OPENING}if TYPE_CHECKING:\n    f = 1\nif not TYPE_CHECKING:\n    i = g\n",
        {"paths": [[["f", "m.f"], ["g", "m.g"], ["i", "m.g"]]]},
    ),
    "a way that raises is not followed on": (
        f"{_OPENING}if x:\n    f = 1\n    raise\n",
        {"paths": [[["f", "m.f"], ["g", "m.g"]]]},
    ),
    "a module that always raises holds nothing": ("f = 1\nraise\n", {"paths": [[]]}),
    "a star import may take a name bound above it": (
        "from m import f\nfrom s import *\nh = f\nf = 1\ni = h.attr\n",
        {
            "paths": [[["*s", "s"], ["h", 0], ["f", None], ["i", 1]]],
            "late": [
                {"among": [["f", "m.f"], ["*s", "s"]], "name": "f"},
                {
                    "among": [["f", "m.f"], ["*s", "s"]],
                    "name": "f",
                    "attribute": "attr",
                },
            ],
        },
    ),
    "a way with a star import is kept apart from one without": (
        "from m import f\nif x:\n    from s import *\nh = f\n",
        {
            "paths": [
                [["f", "m.f"], ["*s", "s"], ["h", 0]],
                [["f", "m.f"], ["h", "m.f"]],
            ],
            "late": [{"among": [["f", "m.f"], ["*s", "s"]], "name": "f"}],
        },
    ),
    "more ways than sixteen become one": (
        "".join(f"if x:\n    from s{n} import *\n" for n in range(5)) + _OPENING,
        {"paths": [[["*?", None], ["f", "m.f"], ["g", "m.g"]]]},
    ),
    "an exception leaves before any statement of its `try`": (
        f"{_OPENING}try:\n    f = 1\n    g = 1\nexcept E:\n    from n import f, g\n"
        "    raise\nexcept F:\n    h = g\n",
        {"paths": [[["f", None], ["g", None], ["h", None]]]},
    ),
    "a bare `except` catches every exception": (
        f"{_OPENING}try:\n    try:\n        f = 1\n    except:\n        pass\n"
        "except E:\n    g = 1\n",
        {"paths": [[["f", None], ["g", "m.g"]]]},
    ),
    "a `finally` runs on every way": (
        f"{_OPENING}try:\n    f = 1\nexcept E:\n    f = 2\nfinally:\n    f = g\n",
        {"paths": [[["g", "m.g"], ["f", "m.g"]]]},
    ),
    "a loop may run no time": (
        f"{_OPENING}for h in x:\n    i = f\nelse:\n    j = g\n",
        {
            "paths": [
                [["f", "m.f"], ["g", "m.g"], ["h", None], ["i", None], ["j", "m.g"]]
            ]
        },
    ),
    "the `else` of a loop runs where nothing breaks it": (
        f"{_OPENING}while x:\n    if y:\n        f = 1\n        break\n"
        "else:\n    g = 1\n    h = f\n",
        {"paths": [[["f", None], ["g", None], ["h", None]]]},
    ),
    # What `a9` loses reaches `a0` after ten rounds, and `f` is always `m.f`.
    "a loop that does not settle gives up what it writes": (
        f"{_OPENING}{' = '.join(_CHAIN)} = f\nwhile x:\n    f = f\n"
        + "".join(
            f"    {name} = {following}\n"
            for name, following in itertools.pairwise(_CHAIN)
        )
        + "    a9 = 1\n",
        {"paths": [[["g", "m.g"], *([name, None] for name in (*_CHAIN, "f"))]]},
    ),
    "the body of `contextlib.suppress` may stop anywhere": (
        f"from contextlib import suppress\n{_OPENING}with suppress(E):\n"
        "    f = 1\nwith open(x) as h:\n    g = 1\n    g = f\n",
        {
            "paths": [
                [["f", None], ["suppress", "contextlib.suppress"], ["h", None]]
                + [["g", None]]
            ]
        },
    ),
    # The way that lost `suppress` and the one that has it from the star import
    # reach the loop with the same names, and only the second may stop in it.
    "a loop that one of two equal ways may leave by an exception": (
        f"{_OPENING}while x:\n    if y:\n        suppress = 1\n"
        "        from contextlib import *\n    else:\n"
        "        from contextlib import *\n        suppress = 1\n"
        "    f = g\n    with suppress(E) as suppress:\n"
        "        for h in z:\n            f = 1\n            f = g\n",
        {
            "paths": [
                [["f", "m.f"], ["g", "m.g"]],
                [["g", "m.g"], ["*contextlib", "contextlib"], ["f", None]]
                + [["h", None], ["suppress", None]],
                [["g", "m.g"], ["h", None], ["*contextlib", "contextlib"]]
                + [["f", 0], ["suppress", None]],
            ],
            "late": [
                {
                    "among": [["g", "m.g"], ["*contextlib", "contextlib"]],
                    "name": "g",
                }
            ],
        },
    ),
    "a `case` binds what its pattern captures": (
        f"{_OPENING}match x:\n    case [f, *h]:\n        pass\n"
        "    case A(y=i) | m.g as j:\n        pass\n",
        {"paths": [[["f", None], ["g", "m.g"], ["h", None], ["i", None], ["j", None]]]},
    ),
    "a `case` that always matches ends its `match`": (
        f"{_OPENING}match x:\n    case 1:\n        h = f\n    case _:\n        h = f\n",
        {"paths": [[["f", "m.f"], ["g", "m.g"], ["h", "m.f"]]]},
    ),
}


@pytest.mark.parametrize("rule", RULES)
def test_a_name_holds_in_the_end_what_python_says(rule: str, tmp_path: Path) -> None:
    source, expected = RULES[rule]
    assert _assert_same(tmp_path / "repo", [source]) == [expected]


def test_generated_modules_hold_what_python_says(tmp_path: Path) -> None:
    sources = generated_runtime_sources(random.Random(_SEED), _GENERATED)

    written = _assert_same(tmp_path / "repo", sources)

    # Enough of them tell ways apart and read names late.
    apart = [text for text in map(str, written) if "*?" not in text]
    assert sum("'late'" in text for text in apart) > _GENERATED // 10
    assert len(written) - len(apart) > _GENERATED // 100


def test_every_written_source_holds_what_python_says(tmp_path: Path) -> None:
    snippets = (text for text in written_import_snippets() if "\ud800" > max(text))
    _assert_same(tmp_path / "repo", [*snippets])


def _nested_loops(levels: int) -> str:
    """Each loop holds the next. Python follows the innermost twice as often
    with every level, for a minute at 21 levels."""
    heads = (f"{' ' * level}for a{level} in b:\n" for level in range(levels))
    return f"{_OPENING}{''.join(heads)}{' ' * levels}f = g\n"


def test_loops_in_loops_are_followed_in_no_time(tmp_path: Path) -> None:
    repo = tmp_path / "repo"
    _assert_same(repo, [_nested_loops(8)])

    (repo / "deep.py").write_text(_nested_loops(60), encoding="utf-8")
    (runtime,) = _engines(repo, [PythonClaim("deep.py", "demo.deep")])

    assert runtime is not None
    (path,) = runtime.paths
    assert path["f"] == ""
    assert path["g"] == "m.g"


def test_a_module_nested_past_what_cpython_reads_holds_nothing_known(
    tmp_path: Path,
) -> None:
    heads = "".join(f"{' ' * level}if x:\n" for level in range(1_500))
    claims = _claims(tmp_path / "repo", [f"{_OPENING}{heads}{' ' * 1_500}f = g\n"])
    assert _engines(tmp_path / "repo", claims) == [None]
