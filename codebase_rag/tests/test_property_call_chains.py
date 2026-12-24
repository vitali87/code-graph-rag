"""A field between two calls carries its declared type into the chain (#3138)."""

from pathlib import Path
from unittest.mock import MagicMock

import pytest

from codebase_rag import constants as cs
from codebase_rag.tests.conftest import get_relationships, run_updater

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
