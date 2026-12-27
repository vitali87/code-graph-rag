"""Only an array or a string is asked whether it is a PHP callable value.

`[$this, 'm']` and `'App\\R::m'` are the two shapes that name a method as a
value. The walk asked every node whether it sits where a value goes, which
climbs to its parents: 18% of the samples of Symfony's index, for the 7% of
nodes that are arrays or strings.
"""

from __future__ import annotations

from pathlib import Path

import pytest
from tree_sitter import Node

from codebase_rag import constants as cs
from codebase_rag.parsers.php import callables as php_callables
from evals.cgr_graph import _capture, _CapturingIngestor

_PROJECT = "p"
_TARGET = f"{_PROJECT}.Caller.Caller.target"
_CLASS = """<?php
namespace App;

class Caller
{
    public function run($items, $flag)
    {
        %s
    }

    private static function target($item) { return $item; }
}
"""


def _index(root: Path, body: str) -> _CapturingIngestor:
    (root / "Caller.php").write_text(_CLASS % body, encoding=cs.ENCODING_UTF8)
    return _capture(root, _PROJECT)


def _asked(root: Path, body: str, monkeypatch: pytest.MonkeyPatch) -> list[str]:
    position = php_callables.in_value_position
    asked: list[str] = []

    def recording(node: Node) -> bool:
        asked.append(node.type)
        return position(node)

    with monkeypatch.context() as patch:
        patch.setattr(php_callables, "in_value_position", recording)
        _index(root, body)
    return asked


def test_a_node_that_cannot_be_a_callable_is_not_asked(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    body = "$sum = $items + 1; return $flag ? $this->target($sum) : foo($items);"
    assert _asked(tmp_path, body, monkeypatch) == []


def test_every_array_and_string_is_asked(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    body = "return foo([$items], array($flag), 'single', \"double\");"
    assert sorted(_asked(tmp_path, body, monkeypatch)) == [
        cs.TS_PHP_ARRAY_CREATION_EXPRESSION,
        cs.TS_PHP_ARRAY_CREATION_EXPRESSION,
        cs.TS_PHP_ENCAPSED_STRING,
        cs.TS_STRING,
    ]


@pytest.mark.parametrize(
    ("body", "expected"),
    [
        ("$held = [$this, 'target'];", True),
        ("$held = 'App\\\\Caller::target';", True),
        ('$held = "App\\\\Caller::target";', True),
        ("return $flag === [$this, 'target'];", False),
        ("echo 'App\\\\Caller::target';", False),
        ('echo "App\\\\Caller::target";', False),
    ],
)
def test_a_callable_is_a_reference_only_where_a_value_goes(
    tmp_path: Path, body: str, expected: bool
) -> None:
    referenced = {
        end
        for _from_label, _start, kind, _to_label, end in _index(tmp_path, body).rels
        if kind == cs.RelationshipType.REFERENCES
    }
    assert (_TARGET in referenced) is expected
