"""A Python module's `__all__` and import statements on the Rust engine
against Python's.

docs/reports/PHASE4_PYTHON.md, step 4a: beside a file's definitions the engine
reads the names its `__all__` lists and each import as it is written: where it
stands, what it takes from where, whether it runs when the module is imported,
and whether an `if` or a `try` decides if it does (`python_engine.python_read`).
These tests read the same sources with the functions of Python's import pass
and hold the two equal: on the corners of each rule, on every source the tests
write that imports or exports something, on generated ones and on damaged ones.
What the imports bind is `test_python_engine_import_tables.py`'s.
"""

from __future__ import annotations

import random
from collections.abc import Iterable, Iterator
from pathlib import Path

import pytest
from tree_sitter import Node, QueryCursor

from codebase_rag import constants as cs
from codebase_rag import python_engine
from codebase_rag.parser_loader import load_parsers
from codebase_rag.parsers import import_processor as ip
from codebase_rag.tests.python_engine_corpus import (
    generated_import_sources,
    python_project,
    written_import_snippets,
    written_snippets,
)
from codebase_rag.types_defs import PythonClaim, PythonImport

PYTHON = cs.SupportedLanguage.PYTHON
_SEED = 3629
_GENERATED = 3_000
_DAMAGED = 1_500
_SHOWN = 10
# The node of a relative import's leading dots.
_DOTS = "import_prefix"
# What a damaged source holds more of, or is cut at.
_NOISE = (b"(", b")", b":", b"\n", b"'", b'"""', b"\xff", b"\\", b"    ", b"=", b",")

type Facts = tuple[frozenset[str] | None, list[PythonImport]]


def _text(node: Node | None) -> str:
    return ip.safe_decode_text(node) or ""


def _written_module(statement: Node) -> tuple[int, str] | None:
    """What `_resolve_relative_import` and the absolute path read."""
    module = statement.child_by_field_name(cs.FIELD_MODULE_NAME)
    if module is None:
        return None
    if module.type == cs.TS_DOTTED_NAME:
        return 0, _text(module)
    dots, name = 0, ""
    for child in module.children:
        if child.type == cs.TS_DOTTED_NAME:
            name = _text(child)
        elif child.type == _DOTS:
            dots = len(_text(child))
    return dots, name


def _written_names(statement: Node) -> Iterator[tuple[str, str | None]]:
    """The modules an `import` names, as `_handle_python_import_statement`
    takes them."""
    for child in statement.named_children:
        if child.type == cs.TS_ALIASED_IMPORT:
            name = _text(child.child_by_field_name(cs.FIELD_NAME))
            alias = _text(child.child_by_field_name(cs.FIELD_ALIAS))
            if name and alias:
                yield name, alias
        elif child.type == cs.TS_DOTTED_NAME and (name := _text(child)):
            yield name, None


class _PythonsReading:
    """Python's own answers for a source, from the parts of its import pass
    that read the tree alone."""

    def __init__(self, processor: ip.ImportProcessor) -> None:
        parsers, queries = load_parsers()
        self._processor = processor
        self._parser = parsers[PYTHON]
        self._query = queries[PYTHON][cs.QUERY_IMPORTS]

    def facts(self, source: bytes) -> Facts:
        root = self._parser.parse(source).root_node
        captures = QueryCursor(self._query).captures(root)
        statements = [
            *captures.get(cs.CAPTURE_IMPORT, []),
            *captures.get(cs.CAPTURE_IMPORT_FROM, []),
        ]
        guards = ip._PythonTypingGuardIndex.from_imports(root, statements)
        read = (self._import(statement, guards) for statement in statements)
        return ip._python_dunder_all(root), [found for found in read if found]

    def _import(
        self, statement: Node, guards: ip._PythonTypingGuardIndex
    ) -> PythonImport | None:
        module: tuple[int, str] | None = None
        names: list[tuple[str, str | None]]
        star = False
        if statement.type == cs.TS_PY_IMPORT_STATEMENT:
            names = list(_written_names(statement))
        else:
            module = _written_module(statement)
            if module is None or module == (0, ""):
                return None
            items = self._processor._extract_python_imported_items(statement)
            names = [(written, local) for local, written in items]
            star = any(c.type == cs.TS_WILDCARD_IMPORT for c in statement.children)
        if not names and not star:
            return None
        start, end = statement.start_point, statement.end_point
        return PythonImport(
            (start[0] + 1, start[1], end[0] + 1, end[1]),
            ip._python_import_scope(statement, guards),
            ip._is_conditional_import_node(statement),
            module,
            names,
            star,
        )


@pytest.fixture(scope="module")
def pythons(tmp_path_factory: pytest.TempPathFactory) -> _PythonsReading:
    root = tmp_path_factory.mktemp("processor")
    return _PythonsReading(ip.ImportProcessor(repo_path=root, project_name="demo"))


def _engines(root: Path, sources: Iterable[bytes]) -> list[Facts | None]:
    claims: list[PythonClaim] = []
    for number, source in enumerate(sources):
        path = f"m{number}.py"
        (root / path).write_bytes(source)
        claims.append(PythonClaim(path, f"demo.m{number}"))
    return [
        None if file is None else (file.exported, file.imports)
        for file in python_engine.python_read(root, claims, python_project(root))
    ]


def _assert_same(pythons: _PythonsReading, root: Path, sources: list[bytes]) -> int:
    """Hold the engine to Python on every source; how many facts there are."""
    found = 0
    apart: list[str] = []
    for source, engine in zip(sources, _engines(root, sources), strict=True):
        python = pythons.facts(source)
        found += len(python[1]) + (python[0] is not None)
        if engine != python:
            shown = source.decode(errors="backslashreplace")
            apart.append(f"{shown}\nengine {engine}\npython {python}")
    assert not apart, f"{len(apart)} differ\n" + "\n\n".join(apart[:_SHOWN])
    return found


def _damaged(rng: random.Random, source: bytes) -> bytes:
    at = rng.randrange(len(source) + 1)
    drawn = rng.randrange(3)
    if drawn == 0:
        return source[:at] + source[at + rng.choice((1, 1, 4, 20)) :]
    if drawn == 1:
        return source[:at] + rng.choice(_NOISE) + source[at:]
    lines = source.split(b"\n")
    lines.insert(rng.randrange(len(lines) + 1), rng.choice(lines))
    return b"\n".join(lines)


def test_every_written_source_reads_as_python_reads_it(
    pythons: _PythonsReading, tmp_path: Path
) -> None:
    written = {*written_import_snippets(), *written_snippets()}
    sources = [text.encode("utf-8", "surrogatepass") for text in sorted(written)]

    assert _assert_same(pythons, tmp_path, sources) > len(sources) // 2


def test_generated_sources_read_as_python_reads_them(
    pythons: _PythonsReading, tmp_path: Path
) -> None:
    drawn = generated_import_sources(random.Random(_SEED), _GENERATED)
    sources = [text.encode() for text in drawn]

    assert _assert_same(pythons, tmp_path, sources) > _GENERATED


def test_damaged_sources_read_as_python_reads_them(
    pythons: _PythonsReading, tmp_path: Path
) -> None:
    rng = random.Random(_SEED + 1)
    whole = [text.encode() for text in generated_import_sources(rng, _DAMAGED)]
    whole += [text.encode() for text in written_import_snippets()]
    sources = [_damaged(rng, rng.choice(whole)) for _ in range(_DAMAGED)]

    assert _assert_same(pythons, tmp_path, sources) > _DAMAGED // 2


def test_a_byte_that_is_no_utf8_leaves_the_list_unread(
    pythons: _PythonsReading, tmp_path: Path
) -> None:
    source = b"__all__ = ['a\xff']\nimport os\n"

    _assert_same(pythons, tmp_path, [source])
    exported, imports = pythons.facts(source)
    assert exported is None
    assert [found.names for found in imports] == [[("os", None)]]
