"""Reading data does not invoke an unrelated method with the same name (#3058)."""

from pathlib import Path
from unittest.mock import MagicMock

import pytest

from codebase_rag import constants as cs
from codebase_rag.tests.conftest import create_and_run_updater, get_relationships


def _edges(
    root: Path,
    store: MagicMock,
    language: cs.SupportedLanguage,
    files: dict[str, str],
) -> set[tuple[str, str, str, str]]:
    root.mkdir()
    for file, text in files.items():
        (root / file).write_text(text, encoding="utf-8")
    create_and_run_updater(root, store, skip_if_missing=language)
    return {
        (
            e.args[0][2],
            rel.value,
            e.args[2][2],
            e.kwargs["properties"][cs.KEY_RESOLUTION],
        )
        for rel in (cs.RelationshipType.CALLS, cs.RelationshipType.REFERENCES)
        for e in get_relationships(store, rel)
    }


def test_untyped_values_do_not_borrow_python_callbacks(
    tmp_path: Path, mock_ingestor: MagicMock
) -> None:
    edges = _edges(
        tmp_path / "p",
        mock_ingestor,
        cs.SupportedLanguage.PYTHON,
        {
            "action.py": """class Action:
    def run(self): pass
    def label(self): return "x"
""",
            "use.py": """def sink(x): return x
def table(cfg): return [cfg.run, {"v": cfg.label}]
def take(cfg, label):
    f = cfg.run
    sink(cfg.label if cfg else label)
    return cfg.run
def factory(cfg): return cfg.run
def default(cfg=None):
    def inner(cb=cfg.run):
        return cb
    return inner
def consume(cfg): factory(cfg)()
""",
        },
    )
    assert not {edge for edge in edges if ".Action." in edge[2]}
    assert ("p.use.take", "CALLS", "p.use.sink", "exact") in edges


def test_typed_python_methods_survive_and_property_reads_are_not_callbacks(
    tmp_path: Path, mock_ingestor: MagicMock
) -> None:
    edges = _edges(
        tmp_path / "p",
        mock_ingestor,
        cs.SupportedLanguage.PYTHON,
        {
            "handlers.py": """def process(): pass
class Handlers:
    def run(self): pass
    @property
    def count(self): return 1
    def mine(self): return self.run
""",
            "use.py": """import handlers
from handlers import Handlers
def sink(x): return x
def valid(h: Handlers):
    sink(h.count)
    return [h.run, h.count, handlers.process]
""",
        },
    )
    target = "p.handlers.Handlers"
    assert ("p.handlers.Handlers.mine", "REFERENCES", f"{target}.run", "exact") in edges
    assert ("p.use.valid", "REFERENCES", f"{target}.run", "exact") in edges
    assert ("p.use.valid", "REFERENCES", "p.handlers.process", "exact") in edges
    assert {edge for edge in edges if edge[2].endswith(".count")} == {
        ("p.use.valid", "CALLS", f"{target}.count", "exact")
    }


@pytest.mark.parametrize(
    ("suffix", "language"),
    [("js", cs.SupportedLanguage.JS), ("ts", cs.SupportedLanguage.TS)],
)
def test_member_reads_and_local_values_need_a_binding(
    tmp_path: Path,
    mock_ingestor: MagicMock,
    suffix: str,
    language: cs.SupportedLanguage,
) -> None:
    source = """export class Action {
  get length(){return 1;}
  label(){return "b";}
  run(){}
}
export function factory(){function result() {} return result;}
function sink(x){return x;}
export function table(cfg,label){
  const f = cfg.run;
  sink(cfg.label);
  sink(label);
  return [cfg.run, {v: cfg.label}, cfg.name.length];
}
export function local(){const result = false; return [result];}
export function valid(){const a = new Action(); sink(a.run); return a.length;}
"""
    edges = _edges(tmp_path / "p", mock_ingestor, language, {f"app.{suffix}": source})
    assert not {
        edge
        for edge in edges
        if edge[0] in {"p.app.table", "p.app.local"} and edge[2] != "p.app.sink"
    }
    assert ("p.app.factory", "REFERENCES", "p.app.factory.result", "exact") in edges
    assert ("p.app.valid", "REFERENCES", "p.app.Action.run", "exact") in edges
    assert ("p.app.valid", "REFERENCES", "p.app.Action.length", "exact") in edges


@pytest.mark.parametrize(
    ("suffix", "language", "source"),
    [
        (
            "py",
            cs.SupportedLanguage.PYTHON,
            """class Unrelated:
    def method(self): pass
def invoke(cb): cb()
def caller(obj): invoke(obj.method)
""",
        ),
        (
            "js",
            cs.SupportedLanguage.JS,
            """class Unrelated { method() {} }
function invoke(cb) { cb(); }
export function caller(obj) { invoke(obj.method.bind(obj)); }
""",
        ),
        (
            "ts",
            cs.SupportedLanguage.TS,
            """class Unrelated { method() {} }
function invoke(cb: () => void) { cb(); }
export function caller(obj: {method: () => void}) { invoke(obj.method); }
""",
        ),
    ],
)
def test_inferred_parameter_call_cannot_upgrade_a_name_guess(
    tmp_path: Path,
    mock_ingestor: MagicMock,
    suffix: str,
    language: cs.SupportedLanguage,
    source: str,
) -> None:
    edges = _edges(tmp_path / "p", mock_ingestor, language, {f"app.{suffix}": source})
    assert ("p.app.caller", "CALLS", "p.app.invoke", "exact") in edges
    assert not {edge for edge in edges if edge[2].endswith(".Unrelated.method")}


@pytest.mark.parametrize(
    ("suffix", "language", "parameter", "doc"),
    [
        ("ts", cs.SupportedLanguage.TS, "obj: Handler", ""),
        ("js", cs.SupportedLanguage.JS, "obj", "/** @param {Handler} obj */"),
    ],
)
def test_declared_receivers_select_their_method_in_callback_positions(
    tmp_path: Path,
    mock_ingestor: MagicMock,
    suffix: str,
    language: cs.SupportedLanguage,
    parameter: str,
    doc: str,
) -> None:
    source = f"""class Handler {{
  run() {{}}
  get label() {{return 'name';}}
}}
class Unrelated {{run() {{}}}}
function invoke(cb) {{ cb(); }}
{doc}
export function use({parameter}) {{
  invoke(obj.run);
  return [obj.run, obj.label];
}}
"""
    edges = _edges(tmp_path / "p", mock_ingestor, language, {f"app.{suffix}": source})
    assert {edge for edge in edges if edge[2].endswith(".run")} == {
        ("p.app.use", "REFERENCES", "p.app.Handler.run", "exact"),
        ("p.app.invoke", "CALLS", "p.app.Handler.run", "exact"),
    }
    assert not {
        edge for edge in edges if edge[1] == "CALLS" and edge[2].endswith(".label")
    }


def test_nested_typed_receiver_offers_methods_but_not_getters_as_callbacks(
    tmp_path: Path, mock_ingestor: MagicMock
) -> None:
    edges = _edges(
        tmp_path / "p",
        mock_ingestor,
        cs.SupportedLanguage.TS,
        {
            "app.ts": """class Handler {
  run() {}
  get label() {return 'x';}
}
export class Queue {
  readonly obj: Handler = new Handler();
  entries() {return [this.obj.label, this.obj.run];}
}
"""
        },
    )
    assert ("p.app.Queue.entries", "REFERENCES", "p.app.Handler.run", "exact") in edges
    assert ("p.app.Queue.entries", "CALLS", "p.app.Handler.run", "exact") not in edges
    assert not {e for e in edges if e[1] == "CALLS" and e[2].endswith(".label")}
