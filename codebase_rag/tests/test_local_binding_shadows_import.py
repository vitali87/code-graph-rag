"""A local binding of an imported module's name shadows the module.

Issue #1907. `helpers = supplied` (or a parameter, a loop target, a `case`
capture, ...) makes `helpers` local for the WHOLE function body, so
`helpers.make_pair()` can never reach `proj.helpers.make_pair`; the resolver
still linked it there because the two-part path read the module's import map
without asking whether the caller binds the receiver name itself.

Each defect test pairs with a control: the same body with the shadowing
binding removed, which MUST keep the edge, so a green means the binding was
honoured rather than the harness seeing nothing. A body-level
`from . import helpers` re-binds the name to the same module and keeps the
edge. Three binding forms are not shadows: that re-import, an optional-import
fallback guarding one, and a name declared `global` or `nonlocal`.
"""

from __future__ import annotations

from pathlib import Path

from codebase_rag import constants as cs
from codebase_rag.graph_updater import GraphUpdater
from codebase_rag.parser_loader import load_parsers
from evals.cgr_graph import _StatefulIngestor

_HELPERS = (
    "from .engine import Banner\n"
    "\n"
    "def make_pair() -> tuple[int, Banner]:\n"
    "    return (0, Banner())\n"
)
_ENGINE = "class Banner:\n    def render(self) -> int:\n        return 1\n"

# Every binding form Python treats as local for the whole body. Each body
# calls helpers.make_pair() on a receiver the function itself binds.
_SHADOWS = {
    "assignment": (
        "def use_assignment(supplied) -> int:\n"
        "    helpers = supplied\n"
        "    w = helpers.make_pair()\n"
        "    return w[0]\n"
    ),
    "assignment_after_call": (
        "def use_assignment_after_call(supplied) -> int:\n"
        "    w = helpers.make_pair()\n"
        "    helpers = supplied\n"
        "    return w[0]\n"
    ),
    "parameter": (
        "def use_parameter(helpers) -> int:\n"
        "    w = helpers.make_pair()\n"
        "    return w[0]\n"
    ),
    "for_target": (
        "def use_for_target(xs) -> int:\n"
        "    for helpers in xs:\n"
        "        w = helpers.make_pair()\n"
        "    return w[0]\n"
    ),
    "with_alias": (
        "def use_with_alias(cm) -> int:\n"
        "    with cm as helpers:\n"
        "        w = helpers.make_pair()\n"
        "    return w[0]\n"
    ),
    "walrus": (
        "def use_walrus(supplied) -> int:\n"
        "    if (helpers := supplied):\n"
        "        w = helpers.make_pair()\n"
        "    return w[0]\n"
    ),
    "case_capture": (
        "def use_case_capture(supplied) -> int:\n"
        "    match supplied:\n"
        "        case [helpers]:\n"
        "            w = helpers.make_pair()\n"
        "    return w[0]\n"
    ),
    "enclosing_def_local": (
        "def outer_enclosing(supplied) -> int:\n"
        "    helpers = supplied\n"
        "    def use_enclosing_def_local() -> int:\n"
        "        w = helpers.make_pair()\n"
        "        return w[0]\n"
        "    return use_enclosing_def_local()\n"
    ),
    "nested_class_global": (
        "def use_nested_class_global(supplied) -> int:\n"
        "    class C:\n"
        "        global helpers\n"
        "    helpers = supplied\n"
        "    return helpers.make_pair()[0]\n"
    ),
    "nested_def_global": (
        "def use_nested_def_global(supplied) -> int:\n"
        "    def inner():\n"
        "        global helpers\n"
        "        helpers = None\n"
        "    helpers = supplied\n"
        "    return helpers.make_pair()[0]\n"
    ),
    "handler_guards_other_import": (
        "def use_handler_guards_other_import() -> int:\n"
        "    try:\n"
        "        from . import engine\n"
        "    except ImportError:\n"
        "        helpers = None\n"
        "    return helpers.make_pair()[0]\n"
    ),
}

_NON_SHADOWS = {
    "control": (
        "def use_control(supplied) -> int:\n"
        "    w = helpers.make_pair()\n"
        "    return w[0]\n"
    ),
    "reimport": (
        "def use_reimport(supplied) -> int:\n"
        "    from . import helpers\n"
        "    w = helpers.make_pair()\n"
        "    return w[0]\n"
    ),
    "optional_import": (
        "def use_optional_import() -> int:\n"
        "    try:\n"
        "        from . import helpers\n"
        "    except ImportError:\n"
        "        helpers = None\n"
        "    return helpers.make_pair()[0]\n"
    ),
    "global_declared": (
        "def use_global_declared() -> int:\n"
        "    global helpers\n"
        "    w = helpers.make_pair()\n"
        "    helpers = None\n"
        "    return w[0]\n"
    ),
    "nonlocal_over_reimport": (
        "def outer_nonlocal():\n"
        "    from . import helpers\n"
        "    def use_nonlocal_over_reimport(supplied) -> int:\n"
        "        nonlocal helpers\n"
        "        w = helpers.make_pair()\n"
        "        helpers = supplied\n"
        "        return w[0]\n"
        "    return use_nonlocal_over_reimport\n"
    ),
}


def _build(tmp_path: Path, body: str, name: str = "proj") -> Path:
    repo = tmp_path / name
    repo.mkdir()
    (repo / "__init__.py").touch()
    (repo / "engine.py").write_text(_ENGINE)
    (repo / "helpers.py").write_text(_HELPERS)
    (repo / "app.py").write_text("from . import helpers\n\n" + body)
    return repo


def _calls_by_caller(repo: Path) -> dict[str, set[str]]:
    parsers, queries = load_parsers()
    store = _StatefulIngestor()
    GraphUpdater(ingestor=store, repo_path=repo, parsers=parsers, queries=queries).run(
        force=True
    )
    by_caller: dict[str, set[str]] = {}
    for _sl, src, rel, _tl, tgt in store.edges:
        if rel == cs.RelationshipType.CALLS.value:
            by_caller.setdefault(str(src).rsplit(".", 1)[-1], set()).add(str(tgt))
    return by_caller


def test_local_bindings_and_nested_declarations_shadow_the_imported_module(
    tmp_path: Path,
) -> None:
    by_caller = _calls_by_caller(_build(tmp_path, "\n".join(_SHADOWS.values())))
    for shape in sorted(_SHADOWS):
        calls = by_caller.get(f"use_{shape}", set())
        assert "proj.helpers.make_pair" not in calls, (shape, sorted(calls))


def test_unshadowed_reimport_optional_global_and_nonlocal_keep_their_edges(
    tmp_path: Path,
) -> None:
    by_caller = _calls_by_caller(_build(tmp_path, "\n".join(_NON_SHADOWS.values())))
    for shape in sorted(_NON_SHADOWS):
        calls = by_caller.get(f"use_{shape}", set())
        assert "proj.helpers.make_pair" in calls, (shape, sorted(calls))


def test_siblings_do_not_share_an_answer_through_the_cache(tmp_path: Path) -> None:
    shadowed = (
        "def shadowed(supplied) -> int:\n"
        "    helpers = supplied\n"
        "    w = helpers.make_pair()\n"
        "    return w[0]\n"
    )
    control = (
        "def use(supplied) -> int:\n    w = helpers.make_pair()\n    return w[0]\n"
    )
    for name, parts in [
        ("shadowed_first", [shadowed, control]),
        ("use_first", [control, shadowed]),
    ]:
        by_caller = _calls_by_caller(_build(tmp_path, "\n".join(parts), name=name))
        assert f"{name}.helpers.make_pair" in by_caller.get("use", set()), (
            name,
            by_caller,
        )
        assert f"{name}.helpers.make_pair" not in by_caller.get("shadowed", set()), (
            name,
            by_caller,
        )


def test_a_typed_shadow_resolves_through_its_type(tmp_path: Path) -> None:
    body = (
        "from .engine import Banner\n"
        "\n"
        "def use(supplied) -> int:\n"
        "    helpers = Banner()\n"
        "    return helpers.render()\n"
    )
    by_caller = _calls_by_caller(_build(tmp_path, body))
    calls = by_caller.get("use", set())
    assert "proj.engine.Banner.render" in calls, sorted(calls)
    assert "proj.helpers.make_pair" not in calls, sorted(calls)
