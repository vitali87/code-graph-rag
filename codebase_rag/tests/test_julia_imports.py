# Julia import edges: using/import statements, selected imports, aliases,
# and first-party module resolution (path + unique-stem + proximity).


from pathlib import Path
from unittest.mock import MagicMock

from codebase_rag.tests.conftest import (
    create_and_run_updater,
    get_relationships,
)

SKIP = "julia"


def test_using_first_party_module(temp_repo: Path, mock_ingestor: MagicMock) -> None:
    project = temp_repo / "julia_imports"
    project.mkdir()
    (project / "Utils.jl").write_text(
        """
util_fn(x) = x + 1
""",
        encoding="utf-8",
    )
    (project / "main.jl").write_text(
        """
using .Utils

function run()
    return util_fn(1)
end
""",
        encoding="utf-8",
    )
    updater = create_and_run_updater(project, mock_ingestor, skip_if_missing=SKIP)

    module_qn = f"{project.name}.main"
    mapping = updater.factory.import_processor.import_mapping.get(module_qn, {})
    assert mapping.get("Utils", "").endswith(".Utils"), mapping

    imports = {
        (c.args[0][2], c.args[2][2])
        for c in get_relationships(mock_ingestor, "IMPORTS")
    }
    assert any(
        src.endswith(".main") and dst.endswith(".Utils") for src, dst in imports
    ), imports


def test_using_dotted_relative(temp_repo: Path, mock_ingestor: MagicMock) -> None:
    project = temp_repo / "julia_imports"
    project.mkdir()
    sub = project / "lib"
    sub.mkdir()
    (sub / "models.jl").write_text(
        """
model_fn() = 1
""",
        encoding="utf-8",
    )
    (project / "main.jl").write_text(
        """
using .lib.models

function run()
    return model_fn()
end
""",
        encoding="utf-8",
    )
    updater = create_and_run_updater(project, mock_ingestor, skip_if_missing=SKIP)

    module_qn = f"{project.name}.main"
    mapping = updater.factory.import_processor.import_mapping.get(module_qn, {})
    assert mapping.get("models", "").endswith(".lib.models"), mapping


def test_import_selected_members(temp_repo: Path, mock_ingestor: MagicMock) -> None:
    project = temp_repo / "julia_imports"
    project.mkdir()
    (project / "api.jl").write_text(
        """
alpha() = 1
beta() = 2
""",
        encoding="utf-8",
    )
    (project / "main.jl").write_text(
        """
import .api: alpha, beta

function run()
    return alpha() + beta()
end
""",
        encoding="utf-8",
    )
    updater = create_and_run_updater(project, mock_ingestor, skip_if_missing=SKIP)

    module_qn = f"{project.name}.main"
    mapping = updater.factory.import_processor.import_mapping.get(module_qn, {})
    # Selected members bind under the member name to the source module.
    assert mapping.get("alpha", "").endswith(".api"), mapping
    assert mapping.get("beta", "").endswith(".api"), mapping

    imports = {
        (c.args[0][2], c.args[2][2])
        for c in get_relationships(mock_ingestor, "IMPORTS")
    }
    assert any(
        src.endswith(".main") and dst.endswith(".api") for src, dst in imports
    ), imports


def test_declared_module_name_differs_from_file(
    temp_repo: Path, mock_ingestor: MagicMock
) -> None:
    """`using my.lib.SimulationModels` where the module is declared in a
    file that is NOT named after it (src/router/models.jl declares
    `module SimulationModels`): the path and stem lookups miss it, and the
    declared `module X` is the only first-party link to its file."""
    project = temp_repo / "my.lib.jl"
    project.mkdir()
    router = project / "src" / "router"
    router.mkdir(parents=True)
    (router / "models.jl").write_text(
        """
module SimulationModels
    model_fn() = 1
end
""",
        encoding="utf-8",
    )
    (project / "main.jl").write_text(
        """
using my.lib.SimulationModels

function run()
    return SimulationModels.model_fn()
end
""",
        encoding="utf-8",
    )
    updater = create_and_run_updater(project, mock_ingestor, skip_if_missing=SKIP)
    root = updater.project_name

    module_qn = f"{root}.main"
    mapping = updater.factory.import_processor.import_mapping.get(module_qn, {})
    assert mapping.get("SimulationModels") == f"{root}.src.router.models", mapping

    imports = {
        (c.args[0][2], c.args[2][2])
        for c in get_relationships(mock_ingestor, "IMPORTS")
    }
    assert (module_qn, f"{root}.src.router.models") in imports, imports


def test_external_module_name_kept_as_written(
    temp_repo: Path, mock_ingestor: MagicMock
) -> None:
    """A Julia import that names no first-party module stays external with
    its path AS WRITTEN: `Pkg.SomeModule` is a module path, not a
    `package.Class` pair, so nothing is stripped off the end."""
    project = temp_repo / "julia_imports"
    project.mkdir()
    (project / "main.jl").write_text(
        """
using SomePkg.SomeModule

function run()
    return 1
end
""",
        encoding="utf-8",
    )
    updater = create_and_run_updater(project, mock_ingestor, skip_if_missing=SKIP)

    module_qn = f"{project.name}.main"
    mapping = updater.factory.import_processor.import_mapping.get(module_qn, {})
    assert mapping.get("SomeModule") == "SomePkg.SomeModule", mapping


def test_using_alias_and_external(temp_repo: Path, mock_ingestor: MagicMock) -> None:
    project = temp_repo / "julia_imports"
    project.mkdir()
    (project / "main.jl").write_text(
        """
using JSON3 as JSON
using Dates

function run()
    return 1
end
""",
        encoding="utf-8",
    )
    updater = create_and_run_updater(project, mock_ingestor, skip_if_missing=SKIP)

    module_qn = f"{project.name}.main"
    mapping = updater.factory.import_processor.import_mapping.get(module_qn, {})
    # `as` binds the alias to the full external path.
    assert mapping.get("JSON") == "JSON3", mapping
    # Absolute single-segment names stay external as-is.
    assert mapping.get("Dates") == "Dates", mapping


def test_relative_import_parent_dir(temp_repo: Path, mock_ingestor: MagicMock) -> None:
    """`using ..Sibling` from `nested/a/b.jl` resolves one level UP (to
    `nested/Sibling`), not to the importer's own directory: the old
    `lstrip(".")` collapsed every depth to 1 (issue #1882 review)."""
    project = temp_repo / "julia_reldepth"
    (project / "nested" / "a").mkdir(parents=True)
    (project / "nested" / "a" / "b.jl").write_text(
        "using ..Sibling\n", encoding="utf-8"
    )
    (project / "nested" / "Sibling.jl").write_text("x = 1\n", encoding="utf-8")
    # The decoy at the importer's own depth: what the old code found.
    (project / "nested" / "a" / "Sibling.jl").write_text("y = 2\n", encoding="utf-8")

    updater = create_and_run_updater(project, mock_ingestor, skip_if_missing=SKIP)

    module_qn = f"{project.name}.nested.a.b"
    mapping = updater.factory.import_processor.import_mapping.get(module_qn, {})
    assert mapping.get("Sibling") == f"{project.name}.nested.Sibling", mapping


def test_excluded_module_not_in_discovery(
    temp_repo: Path, mock_ingestor: MagicMock
) -> None:
    """A module under an excluded (generated) directory must not enter the
    Julia discovery indexes: the importer's own exclude/unignore filter now
    applies there, matching the indexer walk (issue #1882 review)."""
    project = temp_repo / "julia_excl"
    project.mkdir()
    (project / "generated").mkdir()
    (project / "generated" / "dep.jl").write_text("gen_fn(x) = x\n", encoding="utf-8")
    (project / "main.jl").write_text("using .generated.dep\n", encoding="utf-8")

    updater = create_and_run_updater(
        project,
        mock_ingestor,
        skip_if_missing=SKIP,
        exclude_paths=frozenset({"generated"}),
    )

    index = updater.factory.import_processor._julia_declared or {}
    assert "generated/dep.jl" not in index, index
    imports = {
        (c.args[0][2], c.args[2][2])
        for c in get_relationships(mock_ingestor, "IMPORTS")
    }
    module_qn = f"{project.name}.main"
    assert not any(src == module_qn for src, _ in imports), imports


def test_gone_julia_file_invalidates_stem_cache(
    temp_repo: Path, mock_ingestor: MagicMock
) -> None:
    """A DELETED .jl file must invalidate the stem/declared caches on a
    retained-updater reingest: a later re-parse of the importer then selects
    the now-unique surviving same-named file instead of the deleted path
    (issue #1882 review: invalidation ran only for reparsed files)."""
    from watchdog.events import FileDeletedEvent, FileModifiedEvent

    from codebase_rag.watch import CodeChangeEventHandler

    project = temp_repo / "julia_gonecache"
    (project / "old").mkdir(parents=True)
    (project / "Utils.jl").write_text("util_fn(x) = x\n", encoding="utf-8")
    (project / "old" / "Utils.jl").write_text("old_fn(x) = x\n", encoding="utf-8")
    (project / "old" / "main.jl").write_text("using .Utils\n", encoding="utf-8")

    updater = create_and_run_updater(project, mock_ingestor, skip_if_missing=SKIP)
    key = f"{project.name}.old.main"
    # Both files match the stem: the importer's own dir wins the proximity
    # tie-break, so the committed mapping points at the nested file.
    assert (
        updater.factory.import_processor.import_mapping.get(key, {}).get("Utils")
        == f"{project.name}.old.Utils"
    )

    handler = CodeChangeEventHandler(updater, debounce_seconds=0)

    (project / "old" / "Utils.jl").unlink()
    handler.dispatch(FileDeletedEvent(str(project / "old" / "Utils.jl")))

    # Touch the importer so it re-parses against the FRESH layout.
    main_jl = project / "old" / "main.jl"
    main_jl.write_text("using .Utils  # touched\n", encoding="utf-8")
    handler.dispatch(FileModifiedEvent(str(main_jl)))

    mapping = updater.factory.import_processor.import_mapping.get(key, {})
    # The deleted path is gone from the (rebuilt) stem index; the now-unique
    # survivor is the root-level file.
    assert mapping.get("Utils") == f"{project.name}.Utils", mapping


def test_selected_macro_import_mapping(
    temp_repo: Path, mock_ingestor: MagicMock
) -> None:
    """`using .M: @foo` names the member as a `macro_identifier`, not an
    `identifier`: the local mapping must use the name WITHOUT the `@` so
    the invocation `@foo` reduces to the same local name as
    julia_call_name (issue #1882 review: selected macro imports were
    silently skipped)."""
    project = temp_repo / "julia_selmacro"
    project.mkdir()
    (project / "M.jl").write_text("macro foo(x)\n    return x\nend\n", encoding="utf-8")
    (project / "main.jl").write_text("using .M: @foo\n", encoding="utf-8")

    updater = create_and_run_updater(project, mock_ingestor, skip_if_missing=SKIP)

    module_qn = f"{project.name}.main"
    mapping = updater.factory.import_processor.import_mapping.get(module_qn, {})
    assert mapping.get("foo") == f"{project.name}.M", mapping


def test_scoped_nested_module_import(temp_repo: Path, mock_ingestor: MagicMock) -> None:
    """A `using .X` inside a nested `module` names a submodule declared in
    the same file; two nested modules importing a same-named member must
    keep separate bindings (issue #1882 review: both wrote the file-level
    map and the last one won)."""
    project = temp_repo / "julia_scoped_nested"
    project.mkdir()
    (project / "main.jl").write_text(
        """
module Outer
module First
alpha() = 1
end
using .First: alpha
f() = alpha()
end
module Second
module SecondFirst
alpha() = 2
end
using .SecondFirst: alpha
g() = alpha()
end
""",
        encoding="utf-8",
    )
    updater = create_and_run_updater(project, mock_ingestor, skip_if_missing=SKIP)

    prefix = f"{project.name}.main"
    mapping = updater.factory.import_processor.import_mapping
    assert mapping.get(f"{prefix}.Outer", {}).get("alpha") == f"{prefix}.Outer.First"
    assert mapping.get(f"{prefix}.Second", {}).get("alpha") == (
        f"{prefix}.Second.SecondFirst"
    )

    calls = {
        (c.args[0][2], c.args[2][2]) for c in get_relationships(mock_ingestor, "CALLS")
    }
    assert (f"{prefix}.Outer.f", f"{prefix}.Outer.First.alpha") in calls, calls
    assert (
        f"{prefix}.Second.g",
        f"{prefix}.Second.SecondFirst.alpha",
    ) in calls, calls
