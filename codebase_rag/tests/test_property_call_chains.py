"""A field between two calls carries its declared type into the chain (#3138)."""

from pathlib import Path
from unittest.mock import MagicMock

import pytest

from codebase_rag import constants as cs
from codebase_rag.tests.conftest import get_relationships, run_updater
from codebase_rag.tests.test_incremental_interface_skip import PROJECT, _clean, _sync
from codebase_rag.tests.test_incremental_interface_skip import _calls as _snapshot_calls

SAMPLES = {
    "cs": """namespace App;
public class Sink {
    public Config Console() => new Config();
}
public class Config {
    public Sink Output { get; } = new Sink();
    public Config Next() => this;
    public void Own() { this.Output.Console().Create(); }
    public void Create() {}
}
public class Audit {
    public Audit Console() => this;
    public void Create() {}
}
public class Use {
    void Fresh() { new Config().Output.Console().Create(); }
    void Local(Config c) { c.Output.Console().Create(); }
    void After(Config c) { c.Next().Output.Console().Create(); }
}
""",
    "java": """class Use {
    static class Sink { Config console() { return new Config(); } }
    static class Config {
        final Sink output = new Sink();
        Config next() { return this; }
        void own() { this.output.console().create(); }
        void create() {}
    }
    static class Audit {
        Audit console() { return this; }
        void create() {}
    }
    void fresh() { new Config().output.console().create(); }
    void local(Config c) { c.output.console().create(); }
    void after(Config c) { c.next().output.console().create(); }
}
""",
    "dart": """class Sink {
    Config console() => Config();
}
class Config {
    final Sink output = Sink();
    Config next() => this;
    void own() { this.output.console().create(); }
    void create() {}
}
class Audit {
    Audit console() => this;
    void create() {}
}
void fresh() { Config().output.console().create(); }
void local(Config c) { c.output.console().create(); }
void after(Config c) { c.next().output.console().create(); }
""",
    "py": """class Sink:
    def console(self) -> "Config":
        return Config()


class Config:
    def __init__(self) -> None:
        self.output: Sink = Sink()

    def own(self) -> None:
        self.output.console().create()

    def next(self) -> "Config":
        return self

    def create(self) -> None: ...


class Audit:
    def console(self) -> "Audit": ...
    def create(self) -> None: ...


def fresh():
    Config().output.console().create()


def local(c: Config):
    c.output.console().create()


def after(c: Config):
    c.next().output.console().create()
""",
}


@pytest.mark.parametrize(
    ("suffix", "language"),
    [("cs", "c_sharp"), ("java", "java"), ("dart", "dart"), ("py", "python")],
)
def test_field_hops_keep_the_next_call_and_its_result(
    temp_repo: Path, mock_ingestor: MagicMock, suffix: str, language: str
) -> None:
    (temp_repo / f"Use.{suffix}").write_text(SAMPLES[suffix], encoding="utf-8")
    run_updater(temp_repo, mock_ingestor, skip_if_missing=language)
    calls: set[tuple[str, str, str]] = set()
    for edge in get_relationships(mock_ingestor, cs.RelationshipType.CALLS):
        caller = edge.args[0][2].split("(")[0].split(".")[-1].lower()
        target = edge.args[2][2].split("(")[0].lower()
        if target.endswith((".console", ".create")):
            properties = edge.kwargs.get("properties") or edge.args[3]
            calls.add(
                (
                    caller,
                    ".".join(target.split(".")[-2:]),
                    properties[cs.KEY_RESOLUTION],
                )
            )
    assert calls == {
        (caller, target, cs.EdgeResolution.EXACT)
        for caller in ("fresh", "local", "after", "own")
        for target in ("sink.console", "config.create")
    }


def test_a_conditional_factory_can_change_the_receiver_of_a_field_chain(
    temp_repo: Path, mock_ingestor: MagicMock
) -> None:
    source = (
        "import os\n"
        + SAMPLES["py"]
        + """
if os.getenv("USE_ALTERNATIVE"):
    def Config():
        return Audit()
"""
    )
    (temp_repo / "use.py").write_text(source, encoding="utf-8")
    run_updater(temp_repo, mock_ingestor, skip_if_missing="python")
    for edge in get_relationships(mock_ingestor, cs.RelationshipType.CALLS):
        if edge.args[0][2].endswith(".fresh") and edge.args[2][2].endswith(
            (".Sink.console", ".Config.create")
        ):
            props = edge.kwargs.get("properties") or edge.args[3]
            assert props[cs.KEY_RESOLUTION] != cs.EdgeResolution.EXACT


def test_csharp_property_type_is_read_where_the_property_is_declared(
    tmp_path: Path,
) -> None:
    lib = """namespace Lib {
  public class Sink { public void Console() {} }
  public class Holder {
    public Sink Output { get; set; }
    public static Holder Make() => null;
  }
}
"""
    app = """using Other;
namespace App { class C : Lib.Holder {
  void Made() { new Lib.Holder().Output.Console(); }
  void Held(Lib.Holder h) { h.Output.Console(); }
  void Bare() { Output.Console(); }
  void This() { this.Output.Console(); }
  void Call() { Lib.Holder.Make().Output.Console(); }
  void Own(Sink Output) { Output.Console(); }
} }
"""
    root = tmp_path / PROJECT
    _, synced = _sync(
        root,
        {
            "Lib.cs": lib,
            "Other.cs": "namespace Other { public class Sink { public void Console() {} } }\n",
            "App.cs": app,
        },
        {"App.cs": f"{app}// edited\n"},
    )
    assert synced == _clean(root)
    consoles = {
        method: {
            target
            for target in _snapshot_calls(synced, f"proj.App.App.C.{method}")
            if target.endswith(".Console")
        }
        for method in ("Made", "Held(Lib.Holder)", "Bare", "This", "Call", "Own(Sink)")
    }
    assert consoles == {
        "Made": {"proj.Lib.Lib.Sink.Console"},
        "Held(Lib.Holder)": {"proj.Lib.Lib.Sink.Console"},
        "Bare": {"proj.Lib.Lib.Sink.Console"},
        "This": {"proj.Lib.Lib.Sink.Console"},
        "Call": {"proj.Lib.Lib.Sink.Console"},
        "Own(Sink)": {"proj.Other.Other.Sink.Console"},
    }
