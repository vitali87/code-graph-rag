# Julia call edges: intra-file calls, concise-method targets, macro calls
# (the @-namespace gate), broadcast calls, do blocks, and cross-file
# resolution through the generic trie (no imports needed in the same project).


from pathlib import Path
from unittest.mock import MagicMock

from codebase_rag.tests.conftest import get_relationships, run_updater

SKIP = "julia"


def _calls(mock_ingestor: MagicMock) -> set[tuple[str, str]]:
    return {
        (c.args[0][2], c.args[2][2]) for c in get_relationships(mock_ingestor, "CALLS")
    }


def _calls_to(mock_ingestor: MagicMock, suffix: str) -> list[tuple[str, str]]:
    return [(src, dst) for (src, dst) in _calls(mock_ingestor) if dst.endswith(suffix)]


def _calls_with_resolution(
    mock_ingestor: MagicMock,
) -> set[tuple[str, str, str]]:
    out = set()
    for c in get_relationships(mock_ingestor, "CALLS"):
        props = c.kwargs.get("properties") or {}
        out.add((c.args[0][2], c.args[2][2], props.get("resolution", "")))
    return out


def test_intra_file_calls(temp_repo: Path, mock_ingestor: MagicMock) -> None:
    project = temp_repo / "julia_calls"
    project.mkdir()
    (project / "main.jl").write_text(
        """
function helper(x)
    return x + 1
end

function caller(x)
    y = helper(x)
    return y * 2
end
""",
        encoding="utf-8",
    )
    run_updater(project, mock_ingestor, skip_if_missing=SKIP)

    hits = _calls_to(mock_ingestor, ".helper")
    assert any(src.endswith(".caller") for src, _ in hits), _calls(mock_ingestor)


def test_concise_method_call_target(temp_repo: Path, mock_ingestor: MagicMock) -> None:
    project = temp_repo / "julia_calls"
    project.mkdir()
    (project / "main.jl").write_text(
        """
double(x) = x * 2

function user(x)
    return double(x)
end
""",
        encoding="utf-8",
    )
    run_updater(project, mock_ingestor, skip_if_missing=SKIP)

    hits = _calls_to(mock_ingestor, ".double")
    assert any(src.endswith(".user") for src, _ in hits), _calls(mock_ingestor)


def test_parametrized_constructor_call_instantiates(
    temp_repo: Path, mock_ingestor: MagicMock
) -> None:
    """`Box{Float64, 2}(1.0)` names the type `Box` (parameters stripped, the
    same reduction the definition head gets): the edge goes to the class as
    INSTANTIATES, exactly as a plain `Box(v)` construction does."""
    project = temp_repo / "julia_calls"
    project.mkdir()
    (project / "lib.jl").write_text(
        """
struct Box{T, N}
    data::T
    function Box{T, N}(v) where {T, N}
        new{T}(v)
    end
end
""",
        encoding="utf-8",
    )
    (project / "main.jl").write_text(
        """
function make()
    return Box{Float64, 2}(1.0)
end
""",
        encoding="utf-8",
    )
    run_updater(project, mock_ingestor, skip_if_missing=SKIP)

    inst = {
        (c.args[0][2], c.args[2][2])
        for c in get_relationships(mock_ingestor, "INSTANTIATES")
    }
    assert any(src.endswith(".make") and dst.endswith(".Box") for src, dst in inst), (
        inst
    )


def test_macrocall_creates_edge_to_macro(
    temp_repo: Path, mock_ingestor: MagicMock
) -> None:
    project = temp_repo / "julia_calls"
    project.mkdir()
    (project / "main.jl").write_text(
        """
macro check(cond)
    :()
end

function run()
    @check(true)
    nothing
end
""",
        encoding="utf-8",
    )
    run_updater(project, mock_ingestor, skip_if_missing=SKIP)

    hits = _calls_to(mock_ingestor, ".check")
    assert any(src.endswith(".run") for src, _ in hits), _calls(mock_ingestor)


def test_broadcast_call(temp_repo: Path, mock_ingestor: MagicMock) -> None:
    project = temp_repo / "julia_calls"
    project.mkdir()
    (project / "main.jl").write_text(
        """
transform(x) = x + 1

function apply_all(xs)
    return transform.(xs)
end
""",
        encoding="utf-8",
    )
    run_updater(project, mock_ingestor, skip_if_missing=SKIP)

    hits = _calls_to(mock_ingestor, ".transform")
    assert any(src.endswith(".apply_all") for src, _ in hits), _calls(mock_ingestor)


def test_do_block_call(temp_repo: Path, mock_ingestor: MagicMock) -> None:
    project = temp_repo / "julia_calls"
    project.mkdir()
    (project / "main.jl").write_text(
        """
function for_each(xs, f)
    for x in xs
        f(x)
    end
    nothing
end

function use(xs)
    for_each(xs do x
        println(x)
    end)
    nothing
end
""",
        encoding="utf-8",
    )
    run_updater(project, mock_ingestor, skip_if_missing=SKIP)

    hits = _calls_to(mock_ingestor, ".for_each")
    assert any(src.endswith(".use") for src, _ in hits), _calls(mock_ingestor)


def test_cross_file_call_via_trie(temp_repo: Path, mock_ingestor: MagicMock) -> None:
    project = temp_repo / "julia_calls"
    project.mkdir()
    (project / "lib.jl").write_text(
        """
function shared_helper(x)
    return x * 10
end
""",
        encoding="utf-8",
    )
    (project / "main.jl").write_text(
        """
function client(x)
    return shared_helper(x) + 1
end
""",
        encoding="utf-8",
    )
    run_updater(project, mock_ingestor, skip_if_missing=SKIP)

    hits = _calls_to(mock_ingestor, ".shared_helper")
    assert any(src.endswith(".client") for src, _ in hits), _calls(mock_ingestor)


def test_nested_function_calls_owned_by_inner(
    temp_repo: Path, mock_ingestor: MagicMock
) -> None:
    """A call inside a nested function belongs to the nested function only;
    the outer one must not keep a second copy of it (issue #1882 review:
    Julia kept the whole nested subtree, unlike Rust's owned-by path)."""
    project = temp_repo / "julia_nested_fn"
    project.mkdir()
    (project / "main.jl").write_text(
        """
function other()
    return 1
end

function outer()
    function inner()
        return other()
    end
    return inner()
end
""",
        encoding="utf-8",
    )
    run_updater(project, mock_ingestor, skip_if_missing=SKIP)

    calls = _calls(mock_ingestor)
    module_qn = f"{project.name}.main"
    # Julia is flat: the nested fn registers as `main.inner`, not nested.
    assert (f"{module_qn}.inner", f"{module_qn}.other") in calls, calls
    assert (f"{module_qn}.outer", f"{module_qn}.inner") in calls, calls
    assert (f"{module_qn}.outer", f"{module_qn}.other") not in calls, calls


def test_struct_constructor_call_edge(
    temp_repo: Path, mock_ingestor: MagicMock
) -> None:
    """`Point(v)` construction runs the inner same-name constructor: with
    the type owning the natural qn, the class branch must redirect a CALLS
    edge to `mod.Point.Point` (not only INSTANTIATES), like Java/C#
    (issue #1882 review: the constructor was left edge-free)."""
    project = temp_repo / "julia_ctor_edge"
    project.mkdir()
    (project / "main.jl").write_text(
        """
struct Point
    x::Float64
    function Point(v)
        new(v)
    end
end

function make(v)
    return Point(v)
end
""",
        encoding="utf-8",
    )
    run_updater(project, mock_ingestor, skip_if_missing=SKIP)

    calls = _calls(mock_ingestor)
    module_qn = f"{project.name}.main"
    assert (f"{module_qn}.make", f"{module_qn}.Point.Point") in calls, calls
    inst = {
        (c.args[0][2], c.args[2][2])
        for c in get_relationships(mock_ingestor, "INSTANTIATES")
    }
    assert (f"{module_qn}.make", f"{module_qn}.Point") in inst, inst


def test_selected_import_exact_member(
    temp_repo: Path, mock_ingestor: MagicMock
) -> None:
    """`using .api: alpha` binds the member inside the selected module;
    a same-named function in another imported module must not soak the
    edge through the name trie (issue #1882 review: the trie tie-break
    picked the decoy)."""
    project = temp_repo / "julia_selected_member"
    project.mkdir()
    (project / "aaa.jl").write_text("module aaa\nalpha() = 9\nend\n", encoding="utf-8")
    (project / "api.jl").write_text("module api\nalpha() = 7\nend\n", encoding="utf-8")
    (project / "main.jl").write_text(
        "using .aaa\nusing .api: alpha\nf() = alpha()\n", encoding="utf-8"
    )

    run_updater(project, mock_ingestor, skip_if_missing=SKIP)

    prefix = f"{project.name}."
    edges = _calls_with_resolution(mock_ingestor)
    assert (
        f"{prefix}main.f",
        f"{prefix}api.api.alpha",
        "exact",
    ) in edges, edges


def test_plain_call_not_linked_to_same_name_macro(
    temp_repo: Path, mock_ingestor: MagicMock
) -> None:
    """A plain `Point(...)` call must not reach a same-named macro: the
    class branch's duplicate bucket contains both twins, and the
    constructor redirection must filter the macro twin out (issue #1882
    review: macros are stored as NodeType.FUNCTION)."""
    project = temp_repo / "julia_macro_ctor"
    project.mkdir()
    (project / "main.jl").write_text(
        """
struct Point
    x::Int
    function Point(x)
        new(x)
    end
end

macro Point()
    return :nothing
end

function user()
    return Point(1)
end
""",
        encoding="utf-8",
    )
    run_updater(project, mock_ingestor, skip_if_missing=SKIP)

    module_qn = f"{project.name}.main"
    src = f"{module_qn}.user"
    calls = _calls(mock_ingestor)
    targets = {dst for s, dst in calls if s == src}
    assert f"{module_qn}.Point.Point" in targets, calls
    assert not any(".Point@" in dst for dst in targets), calls
