# Every rehydration read is scoped by `qualified_name STARTS WITH
# $project_prefix`; with projects `svc` and `svc.v2` in one graph, `svc.`
# selects `svc.v2`'s rows too, so an incremental run of `svc` registered the
# other project's definitions and modules (issue #1970).
from collections.abc import Iterable, Mapping
from pathlib import Path
from types import MappingProxyType

from codebase_rag import constants as cs
from codebase_rag.graph_updater import GraphUpdater
from codebase_rag.parser_loader import load_parsers
from codebase_rag.tests.engine_modes import not_compared
from evals.cgr_graph import _StatefulIngestor

_MODELS = "class Base:\n    pass\n\n\nclass Child(Base):\n    pass\n\n\ndef helper():\n    return 1\n"

# What a run reads back into its own tables: of a language whose files Python
# still parses, as the Rust engine reads its languages' files afresh.
_JAVA_MODELS = (
    "class Base {}\nclass Child extends Base {}\n"
    "class Tools { static int helper() { return 1; } }\n"
)
_JAVA_CALLER = "class Caller { int caller() { return Tools.helper(); } }\n"


def _updater(root: Path, store: _StatefulIngestor, project: str) -> GraphUpdater:
    parsers, queries = load_parsers()
    return GraphUpdater(
        ingestor=store,
        repo_path=root,
        parsers=parsers,
        queries=queries,
        project_name=project,
    )


def _two_java_projects(tmp_path: Path) -> tuple[_StatefulIngestor, Path]:
    return _two_projects(
        tmp_path, {"api.java": _JAVA_MODELS}, {"extra.java": "class OnlyHere {}\n"}
    )


def _two_projects(
    tmp_path: Path,
    both: Mapping[str, str] = MappingProxyType({"api.py": _MODELS}),
    longer_named: Mapping[str, str] = MappingProxyType(
        {"extra.py": "def only_here():\n    return 2\n"}
    ),
) -> tuple[_StatefulIngestor, Path]:
    store = _StatefulIngestor()
    for project in ("svc", "svc.v2"):
        root = tmp_path / project
        root.mkdir()
        # A file only the longer-named project holds: its rows are the ones a
        # prefix-scoped read admits and nothing else explains.
        held = {**both, **longer_named} if project == "svc.v2" else both
        for name, text in held.items():
            (root / name).write_text(text, encoding="utf-8")
        _updater(root, store, project).run(force=True)
    return store, tmp_path / "svc"


@not_compared()
def test_an_incremental_run_rehydrates_its_own_project_only(tmp_path: Path) -> None:
    store, root = _two_java_projects(tmp_path)
    (root / "caller.java").write_text(_JAVA_CALLER, encoding="utf-8")
    updater = _updater(root, store, "svc")
    updater.run()

    assert {path.name for path, _language in updater._parsed_files} == {"caller.java"}
    registry = set(updater.function_registry.keys())
    assert not {qn for qn in registry if qn.startswith("svc.v2.")}
    assert "svc.api.Tools.helper()" in registry
    assert updater._rehydrated_module_qns == {"svc.api", "svc.caller"}
    inheritance = updater.factory.definition_processor.class_inheritance
    assert {name: bases for name, bases in inheritance.items() if bases} == {
        "svc.api.Child": ["svc.api.Base"]
    }
    assert (
        cs.NodeLabel.METHOD,
        "svc.caller.Caller.caller()",
        cs.RelationshipType.CALLS,
        cs.NodeLabel.METHOD,
        "svc.api.Tools.helper()",
    ) in store.edges
    assert "svc.v2.extra.OnlyHere" not in registry
    assert not {
        key
        for key in updater.factory.definition_processor.function_locations
        if str(key[0]).startswith("svc.v2.")
    }
    # The sibling's `api.java` survives this run. Its `extra.java` does not: the
    # orphan prune is prefix ruled and finds no `svc/extra.java` on disk, and
    # a modified `api.java` would take `svc.v2.api` through the module delete
    # too. That is data loss, pre-existing and filed as #1985 with its own
    # test; this PR fixes the reads.
    assert (cs.NodeLabel.METHOD, "svc.v2.api.Tools.helper()") in store.nodes


@not_compared()
def test_the_longer_named_project_still_rehydrates_itself(tmp_path: Path) -> None:
    """The control: `svc.v2` owns its own rows under the same rule."""
    store, _root = _two_java_projects(tmp_path)
    root = tmp_path / "svc.v2"
    (root / "caller.java").write_text(_JAVA_CALLER, encoding="utf-8")
    updater = _updater(root, store, "svc.v2")
    updater.run()

    assert {qn for qn in updater.function_registry.keys() if qn.startswith("svc.")} == {
        "svc.v2.api.Base",
        "svc.v2.api.Child",
        "svc.v2.api.Tools",
        "svc.v2.api.Tools.helper()",
        "svc.v2.caller.Caller",
        "svc.v2.caller.Caller.caller()",
        "svc.v2.extra.OnlyHere",
    }
    assert updater._rehydrated_module_qns == {
        "svc.v2.api",
        "svc.v2.caller",
        "svc.v2.extra",
    }


def test_ownership_degrades_to_the_prefix_when_the_project_list_fails(
    tmp_path: Path,
) -> None:
    """A failed project-list read keeps the previous rule rather than
    dropping every row: the qn under this project's prefix is owned."""
    store, root = _two_projects(tmp_path)
    updater = _updater(root, store, "svc")
    original = store.fetch_all

    def failing(query: str, params=None):  # noqa: ANN001, ANN202
        if (
            query
            == "MATCH (p:Project) RETURN p.name AS name, p.root_path AS root_path ORDER BY p.name"
        ):
            raise RuntimeError("no projects")
        return original(query, params)

    updater.ingestor.fetch_all = failing  # type: ignore[method-assign]
    assert updater._owns("svc.api.helper") is True
    assert updater._owns("svc.v2.api.helper") is True
    assert updater._owns("other.api.helper") is False


def test_the_qn_seed_skips_a_sibling_projects_module(tmp_path: Path) -> None:
    """The seed read is unscoped, and paths are RELATIVE.

    `svc` and `svc.v2` both hold `api.py`, so the sibling's row passes the
    eligible-paths guard and would seed `svc.v2.api` onto THIS project's
    `api.py`, putting a qn another project owns into the disambiguator's map
    (issue #1970).
    """
    store, root = _two_projects(tmp_path)
    (root / "caller.py").write_text("def caller():\n    return 1\n", encoding="utf-8")
    updater = _updater(root, store, "svc")
    updater.run()

    seeded = updater.factory.definition_processor.module_qn_to_file_path
    assert "svc.api" in seeded, seeded
    assert not [qn for qn in seeded if qn.startswith("svc.v2.")], seeded


def _qns_under(store: _StatefulIngestor, project: str) -> set[str]:
    return {
        qn
        for props in store.nodes.values()
        if isinstance(qn := props.get(cs.KEY_QUALIFIED_NAME), str)
        and (qn == project or qn.startswith(f"{project}."))
    }


def test_an_incremental_run_deletes_nothing_the_longer_named_project_owns(
    tmp_path: Path,
) -> None:
    """Both deletes an incremental run makes are prefix-ruled, and `svc.`
    matches `svc.v2`'s nodes (issue #1985). Re-parsing `svc/api.py` deleted
    `svc.v2.api` through the module delete, and the orphan prune deleted
    `svc.v2.extra` because `svc/extra.py` does not exist."""
    store, root = _two_projects(tmp_path)
    before = _qns_under(store, "svc.v2")
    assert {"svc.v2.api", "svc.v2.api.helper", "svc.v2.extra"} <= before, before

    (root / "api.py").write_text(_MODELS + "\n\ndef added():\n    return 3\n")
    updater = _updater(root, store, "svc")
    # The prune's decision, not only its effect: the scoped module delete
    # would absorb a wrong `extra.py` request, hiding a prefix-ruled prune.
    requested: list[str] = []
    delete = updater._delete_module_entities
    delete_stale = updater._delete_stale_subtrees

    def record(file_key: str) -> None:
        requested.append(file_key)
        delete(file_key)

    def record_stale(keys: Iterable[str]) -> None:
        # The re-parse's delete, which takes its subtrees in batches.
        keys = list(keys)
        requested.extend(keys)
        delete_stale(keys)

    updater._delete_module_entities = record  # type: ignore[method-assign]
    updater._delete_stale_subtrees = record_stale  # type: ignore[method-assign]
    updater.run()

    assert {path.name for path, _language in updater._parsed_files} == {"api.py"}
    assert requested == ["api.py"]
    assert _qns_under(store, "svc.v2") == before
    assert "svc.api.added" in _qns_under(store, "svc")


def test_the_module_delete_leaves_an_unrelated_project_alone(
    tmp_path: Path,
) -> None:
    """Control for the double: the real `CYPHER_DELETE_MODULE` is scoped to
    the project, so a project whose name merely shares a path never loses
    its module. The double used to delete every Module at the path."""
    store, _root = _two_projects(tmp_path)
    other = tmp_path / "other"
    other.mkdir()
    (other / "api.py").write_text(_MODELS, encoding="utf-8")
    _updater(other, store, "other").run(force=True)
    before = _qns_under(store, "other")
    assert "other.api.helper" in before, before

    (tmp_path / "svc" / "api.py").write_text(_MODELS + "\n# touched\n")
    _updater(tmp_path / "svc", store, "svc").run()

    assert _qns_under(store, "other") == before
