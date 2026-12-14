# A TS/JS `new X()` calls `X.constructor` when declared (no phantom edge without
# one), while Python `X()` keeps routing to `X.__init__`.
from __future__ import annotations

from pathlib import Path

from codebase_rag import constants as cs
from codebase_rag.graph_updater import GraphUpdater
from codebase_rag.parser_loader import load_parsers
from codebase_rag.types_defs import PropertyDict, PropertyValue, ResultRow

PROJECT = "proj"

JS_FAMILY_SRC = """class Widget {
  constructor() { this.x = 1; }
}
class Plain {}
function build() { return new Widget(); }
function buildPlain() { return new Plain(); }
"""

PY_SRC = """class Widget:
    def __init__(self) -> None:
        self.x = 1

class Plain:
    pass

def build() -> Widget:
    return Widget()

def build_plain() -> Plain:
    return Plain()
"""


class _Capture:
    def __init__(self) -> None:
        self.rels: list[tuple[PropertyValue, str, PropertyValue]] = []

    def ensure_node_batch(self, label: str, properties: PropertyDict) -> None:
        return None

    def ensure_relationship_batch(
        self,
        from_spec: tuple[str, str, PropertyValue],
        rel_type: str,
        to_spec: tuple[str, str, PropertyValue],
        properties: PropertyDict | None = None,
    ) -> None:
        self.rels.append((from_spec[2], str(rel_type), to_spec[2]))

    def flush_all(self) -> None:
        return None

    def fetch_all(
        self, query: str, params: PropertyDict | None = None
    ) -> list[ResultRow]:
        return []

    def execute_write(self, query: str, params: PropertyDict | None = None) -> None:
        return None


def _calls(
    tmp_path: Path, name: str, filename: str, src: str
) -> set[tuple[PropertyValue, PropertyValue]]:
    repo = tmp_path / name
    repo.mkdir()
    (repo / filename).write_text(src)
    parsers, queries = load_parsers()
    cap = _Capture()
    GraphUpdater(
        ingestor=cap,
        repo_path=repo,
        parsers=parsers,
        queries=queries,
        project_name=PROJECT,
    ).run(force=True)
    return {
        (frm, to) for (frm, rel, to) in cap.rels if rel == cs.RelationshipType.CALLS
    }


def test_constructor_call_resolution_across_js_family_and_python(
    tmp_path: Path,
) -> None:
    for filename in ("m.js", "m.ts", "m.tsx"):
        calls = _calls(tmp_path, filename.replace(".", "_"), filename, JS_FAMILY_SRC)
        assert ("proj.m.build", "proj.m.Widget.constructor") in calls, filename
        assert ("proj.m.buildPlain", "proj.m.Plain") not in calls, filename
        assert ("proj.m.buildPlain", "proj.m.Plain.constructor") not in calls, filename

    py_calls = _calls(tmp_path, "py", "m.py", PY_SRC)
    assert ("proj.m.build", "proj.m.Widget.__init__") in py_calls
    assert ("proj.m.build_plain", "proj.m.Plain") not in py_calls
    assert ("proj.m.build_plain", "proj.m.Plain.__init__") not in py_calls
