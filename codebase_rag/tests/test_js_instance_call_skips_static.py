"""An instance call never binds a static member of the receiver's class (#3672)."""

from __future__ import annotations

from pathlib import Path
from unittest.mock import MagicMock

import pytest

from codebase_rag.tests.test_js_member_pick_resolution import _calls, _index

_CLASSES = (
    "class Base { run() { return 1; } }\n"
    "class Child extends Base { static run() { return 2; } }\n"
    "class Mid extends Base { static run() { return 3; } }\n"
    "class Leaf extends Mid {}\n"
    "class Own extends Base { static run() { return 4; } run() { return 5; } }\n"
    "class Field extends Base { run = 0; }\n"
    "class Below extends Field { static run() { return 6; } }\n"
)
_CALLS = (
    "function made() { const c = new Child(); return c.run(); }\n"
    "function deep() { const l = new Leaf(); return l.run(); }\n"
    "function onclass() { return Child.run(); }\n"
    "function own() { const o = new Own(); return o.run(); }\n"
    "function shadowed() { const b = new Below(); return b.run(); }\n"
)


@pytest.mark.parametrize("filename", ["m.js", "m.ts"])
def test_instance_call_skips_static_and_respects_fields_and_class_calls(
    filename: str, temp_repo: Path, mock_ingestor: MagicMock
) -> None:
    _index(temp_repo, mock_ingestor, {filename: _CLASSES + _CALLS})

    assert _calls(mock_ingestor, ".made") == {"m.Base.run": {"exact"}}
    assert _calls(mock_ingestor, ".deep") == {"m.Base.run": {"exact"}}
    assert _calls(mock_ingestor, ".onclass") == {"m.Child.run": {"exact"}}
    assert "m.Base.run" not in _calls(mock_ingestor, ".own")
    assert not {"m.Below.run", "m.Base.run"} & set(_calls(mock_ingestor, ".shadowed"))
