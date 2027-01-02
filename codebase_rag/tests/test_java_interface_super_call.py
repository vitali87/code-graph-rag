"""Java `Interface.super.method()` calls bind statically and never dispatch to
an implementing class's override (issue #4437).
"""

from __future__ import annotations

from pathlib import Path
from unittest.mock import MagicMock

from codebase_rag import constants as cs
from codebase_rag.tests.conftest import get_relationships, run_updater

SKIP = "java"


def _calls_by_caller(mock_ingestor: MagicMock) -> dict[str, list[tuple[str, str]]]:
    by_caller: dict[str, list[tuple[str, str]]] = {}
    for call in get_relationships(mock_ingestor, cs.RelationshipType.CALLS):
        src = str(call.args[0][2])
        dst = str(call.args[2][2])
        res = str(call.kwargs.get("properties", {}).get(cs.KEY_RESOLUTION, ""))
        by_caller.setdefault(src, []).append((dst, res))
    return by_caller


def test_java_interface_super_call_does_not_link_sole_implementer(
    temp_repo: Path, mock_ingestor: MagicMock
) -> None:
    project = temp_repo / "java_iface_super"
    (project / "p").mkdir(parents=True)
    (project / "p" / "Main.java").write_text(
        """package p;

interface Walk {
    default String go() { return "walk"; }
}

interface Swim {
    default String go() { return "swim"; }
}

class Duck implements Walk, Swim {
    public String go() { return Walk.super.go() + " " + Swim.super.go(); }
}

class Caller {
    String viaInterface(Walk w) { return w.go(); }
}

class Main {
    public static void main(String[] args) {
        System.out.println(new Duck().go());
    }
}
""",
        encoding="utf-8",
    )

    run_updater(project, mock_ingestor, skip_if_missing=SKIP)
    by_caller = _calls_by_caller(mock_ingestor)

    duck_go = next(
        (edges for src, edges in by_caller.items() if src.endswith(".Duck.go()")),
        [],
    )
    duck_targets = [dst for dst, _ in duck_go]
    assert any(dst.endswith(".Walk.go()") for dst in duck_targets), duck_go
    assert any(dst.endswith(".Swim.go()") for dst in duck_targets), duck_go
    assert not any(dst.endswith(".Duck.go()") for dst in duck_targets), (
        f"Walk.super.go()/Swim.super.go() must not link recursively to Duck.go(): {duck_go}"
    )

    # Normal polymorphic dispatch through an interface variable still gets
    # the sole-implementer companion edge alongside the interface method.
    via_iface = next(
        (
            edges
            for src, edges in by_caller.items()
            if src.endswith(".Caller.viaInterface(Walk)")
        ),
        [],
    )
    via_targets = [dst for dst, _ in via_iface]
    assert any(dst.endswith(".Walk.go()") for dst in via_targets), via_iface
    assert any(dst.endswith(".Duck.go()") for dst in via_targets), via_iface


def test_java_nested_interface_qualified_super_call_skips_sole_impl(
    temp_repo: Path, mock_ingestor: MagicMock
) -> None:
    project = temp_repo / "java_nested_iface_super"
    (project / "p").mkdir(parents=True)
    (project / "p" / "Nested.java").write_text(
        """package p;

class Outer {
    interface Step {
        default String run() { return "step"; }
    }
}

class Runner implements Outer.Step {
    public String run() { return Outer.Step.super.run(); }
}
""",
        encoding="utf-8",
    )

    run_updater(project, mock_ingestor, skip_if_missing=SKIP)
    by_caller = _calls_by_caller(mock_ingestor)

    runner_run = next(
        (edges for src, edges in by_caller.items() if src.endswith(".Runner.run()")),
        [],
    )
    runner_targets = [dst for dst, _ in runner_run]
    assert any(dst.endswith(".Step.run()") for dst in runner_targets), runner_run
    assert not any(dst.endswith(".Runner.run()") for dst in runner_targets), runner_run
