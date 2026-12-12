"""`function_locations` must not survive a module's re-parse (issue #1019).

The map is keyed by `(module_qn, start_line, start_col)` and was never cleared
between runs of a reused GraphUpdater. A function renamed in place keeps its
start position, so a second run reads the dead qn and files the enclosing
method's body `use` under it; the live qn then resolves through the file map and
binds the wrong helper.

The codebase defends exactly this invariant elsewhere -- `reset_rust_path_caches`
and `reset_js_receiver_bindings` exist so a reused updater's second run stays
correct -- so it is pinned here the same way.
"""

from pathlib import Path
from unittest.mock import MagicMock

import pytest

from codebase_rag.graph_updater import GraphUpdater
from codebase_rag.parser_loader import load_parsers
from codebase_rag.tests.test_rust_crate_path_trait_linking import _calls, _write

CARGO = '[package]\nname = "{name}"\nversion = "0.1.0"\n'


def _method_source(method_name: str, tail: str = "") -> str:
    return (
        "use crate::beta::helper;\n"
        "\n"
        "pub struct S;\n"
        "\n"
        "impl S {\n"
        f"    pub fn {method_name}(&self) -> u32 {{\n"
        "        use crate::alpha::helper;\n"
        "        helper()\n"
        "    }\n"
        "}\n"
        "\n"
        "pub fn f() -> u32 {\n"
        "    helper()\n"
        "}\n"
        f"{tail}"
    )


def _corpus(name: str, method_name: str) -> dict[str, str]:
    return {
        "Cargo.toml": CARGO.format(name=name),
        "src/lib.rs": "pub mod alpha;\npub mod beta;\npub mod foo;\n",
        "src/alpha.rs": "pub fn helper() -> u32 {\n    1\n}\n",
        "src/beta.rs": "pub fn helper() -> u32 {\n    2\n}\n",
        "src/foo.rs": _method_source(method_name),
    }


def _reused_updater(project: Path, mock_ingestor: MagicMock) -> GraphUpdater:
    parsers, queries = load_parsers()
    if "rust" not in parsers:
        pytest.skip("rust parser not available")
    return GraphUpdater(
        ingestor=mock_ingestor,
        repo_path=project,
        parsers=parsers,
        queries=queries,
    )


def test_renamed_method_does_not_resolve_through_the_dead_qn(
    temp_repo: Path, mock_ingestor: MagicMock
) -> None:
    name = "rs_reuse_rename"
    project = temp_repo / name
    _write(project, _corpus(name, "run"))

    updater = _reused_updater(project, mock_ingestor)
    updater.run()

    # Renamed in place: same start line and column, so the stale span key
    # still matches and hands back FunctionLocation(qualified_name=...run).
    _write(project, {"src/foo.rs": _method_source("go")})
    mock_ingestor.reset_mock()
    updater.run()

    calls = _calls(mock_ingestor)
    live = f"{name}.src.foo.S.go"
    assert (live, f"{name}.src.alpha.helper") in calls, calls
    assert (live, f"{name}.src.beta.helper") not in calls, calls


def test_function_locations_hold_no_entry_for_the_dead_qn(
    temp_repo: Path, mock_ingestor: MagicMock
) -> None:
    name = "rs_reuse_map"
    project = temp_repo / name
    _write(project, _corpus(name, "run"))

    updater = _reused_updater(project, mock_ingestor)
    updater.run()

    _write(project, {"src/foo.rs": _method_source("go")})
    updater.run()

    located = {
        location.qualified_name
        for location in updater.factory.definition_processor.function_locations.values()
    }
    assert f"{name}.src.foo.S.go" in located, located
    assert f"{name}.src.foo.S.run" not in located, located


def test_unchanged_module_keeps_resolving_across_runs(
    temp_repo: Path, mock_ingestor: MagicMock
) -> None:
    # Control: purging on re-parse must not lose a module whose functions
    # kept their names. The trailing item makes the file re-parse; without a
    # content change the run is skipped as in-sync and records nothing.
    name = "rs_reuse_stable"
    project = temp_repo / name
    _write(project, _corpus(name, "run"))

    updater = _reused_updater(project, mock_ingestor)
    updater.run()

    _write(
        project,
        {"src/foo.rs": _method_source("run", "\npub fn added() -> u32 {\n    3\n}\n")},
    )
    mock_ingestor.reset_mock()
    updater.run()

    calls = _calls(mock_ingestor)
    live = f"{name}.src.foo.S.run"
    assert (live, f"{name}.src.alpha.helper") in calls, calls
    assert (f"{name}.src.foo.f", f"{name}.src.beta.helper") in calls, calls


def test_setdefault_records_the_module_index() -> None:
    # The Java name alias (issue #1181) writes through setdefault, and
    # dict.setdefault bypasses the overridden __setitem__: a record it wrote
    # would survive drop_module and shadow the live registration on a re-parse.
    from codebase_rag.types_defs import FunctionLocation, FunctionLocations

    locations = FunctionLocations()
    location = FunctionLocation(
        label="Method", qualified_name="m.C.f()", container_qn="m.C"
    )
    locations.setdefault(("m", 4, 18), location)
    assert locations[("m", 4, 18)] is location
    locations.drop_module("m")
    assert ("m", 4, 18) not in locations


def test_setdefault_keeps_the_existing_record() -> None:
    from codebase_rag.types_defs import FunctionLocation, FunctionLocations

    locations = FunctionLocations()
    first = FunctionLocation(
        label="Method", qualified_name="m.C.f()", container_qn="m.C"
    )
    second = FunctionLocation(
        label="Method", qualified_name="m.C.g()", container_qn="m.C"
    )
    locations[("m", 4, 18)] = first
    assert locations.setdefault(("m", 4, 18), second) is first
    assert locations[("m", 4, 18)] is first


def test_update_from_pairs_records_the_module_index() -> None:
    # dict.update also takes an iterable of key/value pairs; the override has
    # to accept every form the base does, and index each record it writes.
    from codebase_rag.types_defs import FunctionLocation, FunctionLocations

    locations = FunctionLocations()
    location = FunctionLocation(
        label="Function", qualified_name="m.f", container_qn=None
    )
    locations.update([(("m", 2, 0), location)])
    assert locations[("m", 2, 0)] is location
    locations.drop_module("m")
    assert ("m", 2, 0) not in locations


def test_update_from_mapping_records_the_module_index() -> None:
    from codebase_rag.types_defs import FunctionLocation, FunctionLocations

    locations = FunctionLocations()
    location = FunctionLocation(
        label="Function", qualified_name="m.f", container_qn=None
    )
    locations.update({("m", 2, 0): location})
    locations.drop_module("m")
    assert ("m", 2, 0) not in locations


def test_update_rejects_a_malformed_pair_without_writing() -> None:
    # Negative: an entry that is not a key/value pair must fail as dict.update
    # does, before any earlier entry reaches the map or its index.
    from codebase_rag.types_defs import FunctionLocation, FunctionLocations

    locations = FunctionLocations()
    location = FunctionLocation(
        label="Function", qualified_name="m.f", container_qn=None
    )
    with pytest.raises(ValueError):
        locations.update([(("m", 2, 0), location), (("m", 3, 0),)])
    assert len(locations) == 0


def _scanned_ownership(locations: dict, touched: set[str]) -> tuple[set[str], set[str]]:
    owned = {loc.qualified_name for key, loc in locations.items() if key[0] in touched}
    foreign = {
        loc.qualified_name for key, loc in locations.items() if key[0] not in touched
    }
    return owned, foreign


def test_the_ownership_indexes_answer_as_reading_every_span() -> None:
    # A re-parsed file's sweep asks which qns its modules' spans record, and
    # whether another module records a qn, off the map's indexes rather than
    # reading every span for each file (issue #3781); a record replaced in
    # place or dropped with its module leaves both.
    from codebase_rag.types_defs import FunctionLocation, FunctionLocations

    def method(qn: str) -> FunctionLocation:
        return FunctionLocation(label="Method", qualified_name=qn, container_qn=None)

    locations = FunctionLocations()
    locations[("m", 1, 0)] = method("p.T.a")
    locations[("m", 2, 0)] = method("p.T.b")
    locations[("n", 1, 0)] = method("p.T.b")
    locations[("n", 2, 0)] = method("p.U.c")
    locations.setdefault(("o", 1, 0), method("p.T.a"))
    locations[("m", 2, 0)] = method("p.T.renamed")
    locations.drop_module("o")
    qns = {"p.T.a", "p.T.b", "p.T.renamed", "p.U.c", "p.none"}

    for touched in ({"m"}, {"n"}, {"m", "n"}, {"o"}, set()):
        owned, foreign = _scanned_ownership(locations, touched)
        assert locations.recorded_by(touched) == owned
        assert {qn for qn in qns if locations.recorded_outside(qn, touched)} == foreign
