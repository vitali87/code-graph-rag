"""Issue #3090. Transparent receiver syntax keeps the member and its site."""

from pathlib import Path
from unittest.mock import MagicMock

from codebase_rag import constants as cs
from codebase_rag.editing.rename import rename
from codebase_rag.tests.test_rename_op import _index, _write

CLASSES = """export class Users { load() { return 1 } }
export class Orders { load() { return 2 } }
"""
TS = """import { Users, Orders } from './repos'
export function run() {
    const r = new Users(), o = new Orders()
    return [r.load(), r?.load(), r!.load(), (r).load(), ((o!))?.load(), o?.load?.()]
}
export class Holder {
    field = new Orders()
    read() { return this.field?.load() }
}
export function chain(h: Holder) { return h?.field!.load() }
export function comment(r: Users) { return (/* first */ r)?.load() }
export function direct() { return [(new Users())!.load(), new Orders()?.load()] }
export function uncertain(r: Orders | null) { return (r || new Users())?.load() }
"""
JS = """import { Users, Orders } from './repos.js'
export function run() {
    const r = new Users(), o = new Orders()
    return [r?.load(), (o)?.load(), (r) /* receiver */ ?.load()]
}
"""


def test_wrappers_keep_the_typed_member_and_its_call_column(
    temp_repo: Path, mock_ingestor: MagicMock
) -> None:
    _write(temp_repo, "ts/repos.ts", CLASSES)
    _write(temp_repo, "ts/use.ts", TS)
    _write(temp_repo, "js/repos.js", CLASSES)
    _write(temp_repo, "js/use.js", JS)
    graph = _index(temp_repo, mock_ingestor)
    ts_owners = (
        "Users",
        "Users",
        "Users",
        "Users",
        "Orders",
        "Orders",  # run
        "Orders",
        "Orders",  # Holder.read and chain
        "Users",  # comment
        "Users",
        "Orders",  # direct
    )
    for language, source, expected in (
        ("ts", TS, ts_owners),
        ("js", JS, ("Users", "Orders", "Users")),
    ):
        prefix = f"{graph.project}.{language}"
        calls = sorted(
            (props[cs.KEY_LINE], props[cs.KEY_COL], dst, props[cs.KEY_RESOLUTION])
            for src, rel, dst, props in graph.edges
            if rel == cs.RelationshipType.CALLS
            and src.startswith(f"{prefix}.use.")
            and dst.endswith(".load")
        )
        assert [(dst, resolution) for _, _, dst, resolution in calls] == [
            (f"{prefix}.repos.{owner}.load", cs.EdgeResolution.EXACT)
            for owner in expected
        ]
        for line, col, _, _ in calls:
            assert source.splitlines()[line - 1][col:].startswith("load")


def test_rename_preserves_receiver_syntax_and_other_owners(
    temp_repo: Path, mock_ingestor: MagicMock
) -> None:
    source = """import { Users, Orders } from './repos'
export function read() {
    const r = new Users(), o = new Orders()
    return [(r!)?.load(), r?.load?.(), (o)?.load(), 'r?.load()']
}
"""
    _write(temp_repo, "repos.ts", CLASSES)
    _write(temp_repo, "use.ts", source)
    graph = _index(temp_repo, mock_ingestor)
    report = rename(
        temp_repo,
        graph.fetch_all,
        graph.project,
        f"{graph.project}.repos.Users.load",
        "readUser",
    )
    assert report.applied, report.message
    assert (temp_repo / "use.ts").read_text() == source.replace("load", "readUser", 2)
    assert (temp_repo / "repos.ts").read_text() == CLASSES.replace(
        "load", "readUser", 1
    )


def test_wrapped_parameter_hides_an_imported_class(
    temp_repo: Path, mock_ingestor: MagicMock
) -> None:
    _write(
        temp_repo,
        "repos.ts",
        """export class Api { static load() { return 1 } }
export class Other { load() { return 2 } }
""",
    )
    _write(
        temp_repo,
        "use.ts",
        """import { Api, Other } from './repos'
export function direct() { return Api?.load() }
export function typed(Api: Other) { return [Api.load(), Api?.load(), (Api!)?.load()] }
export function unknown(Api: any) { return Api?.load() }
""",
    )
    graph = _index(temp_repo, mock_ingestor)
    prefix = graph.project
    direct = (
        f"{prefix}.use.direct",
        f"{prefix}.repos.Api.load",
        cs.EdgeResolution.EXACT,
    )
    typed = (
        f"{prefix}.use.typed",
        f"{prefix}.repos.Other.load",
        cs.EdgeResolution.EXACT,
    )
    assert sorted(
        (src, dst, props[cs.KEY_RESOLUTION])
        for src, rel, dst, props in graph.edges
        if rel == cs.RelationshipType.CALLS and src.startswith(f"{prefix}.use.")
    ) == [direct, typed, typed, typed]


def _loads(graph, source: str) -> list[tuple[str, str]]:
    return sorted(
        (dst.removeprefix(f"{graph.project}."), props[cs.KEY_RESOLUTION])
        for src, rel, dst, props in graph.edges
        if rel == cs.RelationshipType.CALLS and src == f"{graph.project}.{source}"
    )


def test_a_class_expression_calls_its_own_static_method(
    temp_repo: Path, mock_ingestor: MagicMock
) -> None:
    # The expression's own name is the class the module knows by that name; a
    # nearer binding inside it, or another class of that name, is not.
    _write(
        temp_repo,
        "api.js",
        """export const Api = class Api {
    static load() {}
    static run() { return Api.load() }
    static hidden(Api) { return Api.load() }
}
""",
    )
    _write(
        temp_repo,
        "other.js",
        """class Api { static load() {} }
const Inner = class Api { static run() { return Api.load() } }
""",
    )
    graph = _index(temp_repo, mock_ingestor)
    exact = ("api.Api.load", cs.EdgeResolution.EXACT)
    assert _loads(graph, "api.Api.run") == [exact]
    assert exact not in _loads(graph, "api.Api.hidden")
    assert ("other.Api.load", cs.EdgeResolution.EXACT) not in _loads(
        graph, "other.Inner.run"
    )


def test_a_wrapped_initializer_types_a_reused_name(
    temp_repo: Path, mock_ingestor: MagicMock
) -> None:
    _write(temp_repo, "repos.ts", CLASSES)
    _write(
        temp_repo,
        "use.ts",
        """import { Users, Orders } from './repos'
export function run(kind: number) {
    if (kind === 0) { const r = new Users(); r.load() }
    else if (kind === 1) { const r = new Orders(); r.load() }
    else if (kind === 2) { const r = (new Users()); r.load() }
    else { let r = new Users()!; r = (new Orders()); r.load() }
}
""",
    )
    graph = _index(temp_repo, mock_ingestor)
    by_line = {
        props[cs.KEY_LINE]: (dst.removeprefix(f"{graph.project}.repos."))
        for src, rel, dst, props in graph.edges
        if rel == cs.RelationshipType.CALLS
        and src == f"{graph.project}.use.run"
        and props[cs.KEY_RESOLUTION] == cs.EdgeResolution.EXACT
        and dst.endswith(".load")
    }
    assert by_line == {
        3: "Users.load",
        4: "Orders.load",
        5: "Users.load",
        6: "Orders.load",
    }
