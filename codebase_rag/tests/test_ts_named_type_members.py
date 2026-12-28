"""Callable properties and methods belong to a named TS type (#3603)."""

from pathlib import Path
from unittest.mock import MagicMock

import pytest

from codebase_rag import constants as cs
from codebase_rag.tests.conftest import get_nodes, get_relationships, run_updater


@pytest.mark.parametrize("ext", ["ts", "tsx"])
def test_calls_target_the_member_of_the_named_receiver_type(
    temp_repo: Path, mock_ingestor: MagicMock, ext: str
) -> None:
    types = (
        "AliasProp",
        "AliasMethod",
        "IfaceProp",
        "IfaceMethod",
        "Box",
        "Extended",
    )
    (temp_repo / f"types.{ext}").write_text(
        """export type AliasProp = { get: (url: string) => string };
export type AliasMethod = { get(url: string): string };
export interface IfaceProp { readonly get: <T>(url: string) => T }
export interface IfaceMethod { get(url: string): string }
export type Box<T> = { get(url: string): T };
export type Extended = { name: string } & { get: ((url: string) => string) };
""",
        encoding="utf-8",
    )
    (temp_repo / f"app.{ext}").write_text(
        "import type {"
        + ", ".join(types)
        + "} from './types';\n"
        + "".join(
            f"export function use{t}(c: {t}{'<string>' if t == 'Box' else ''}) "
            "{ return c.get('/a'); }\n"
            for t in types
        ),
        encoding="utf-8",
    )
    run_updater(temp_repo, mock_ingestor)
    module = f"{temp_repo.name}.types"
    methods = {
        node.args[1]["qualified_name"]: node.args[1]
        for node in get_nodes(mock_ingestor, cs.NodeLabel.METHOD)
    }
    assert methods.keys() == {f"{module}.{t}.get" for t in types}
    owners = {
        (edge.args[0][0], edge.args[0][2], edge.args[2][2])
        for edge in get_relationships(mock_ingestor, cs.RelationshipType.DEFINES_METHOD)
    }
    for line, t in enumerate(types, 1):
        method = f"{module}.{t}.get"
        assert methods[method]["start_line"] == methods[method]["end_line"] == line
        kind = cs.NodeLabel.INTERFACE if t.startswith("Iface") else cs.NodeLabel.TYPE
        assert (kind, f"{module}.{t}", method) in owners

    calls = set()
    for edge in get_relationships(mock_ingestor, cs.RelationshipType.CALLS):
        props = (
            edge.args[3] if len(edge.args) > 3 else edge.kwargs.get("properties", {})
        )
        calls.add((edge.args[0][2], edge.args[2][2], props.get(cs.KEY_RESOLUTION)))
    assert calls == {
        (f"{temp_repo.name}.app.use{t}", f"{module}.{t}.get", cs.EdgeResolution.EXACT)
        for t in types
    }


def test_only_direct_callable_members_belong_to_a_named_type(
    temp_repo: Path, mock_ingestor: MagicMock
) -> None:
    (temp_repo / "api.ts").write_text(
        """type Alias = {
  readonly send?: (value: string) => void;
  run(x: string): string;
  run(x: number): number;
  nested: { inner(): void };
  value: number;
  maybe: (() => number) | string;
};
type Fn = (arg: { inline(): void }) => { nested(): void };
type Union = { left(): void } | { right(): void };
interface Other { cb?: () => void; shape: { no(): void }; }
function take(x: { stray(): void }) { x.stray(); }
""",
        encoding="utf-8",
    )
    run_updater(temp_repo, mock_ingestor)
    names = [
        n.args[1]["qualified_name"].removeprefix(f"{temp_repo.name}.api.")
        for n in get_nodes(mock_ingestor, cs.NodeLabel.METHOD)
    ]
    assert sorted(names) == ["Alias.run", "Alias.send", "Other.cb"]


def test_unrelated_receivers_cannot_borrow_a_signature_by_name(
    temp_repo: Path, mock_ingestor: MagicMock
) -> None:
    (temp_repo / "api.ts").write_text(
        """interface Remote { send: (x: string) => void }
type Local = { save(): void };
function inline(c: { save(): void }) { c.save(); }
function untyped(c) { c.send("test"); }
""",
        encoding="utf-8",
    )
    run_updater(temp_repo, mock_ingestor)
    assert not get_relationships(mock_ingestor, cs.RelationshipType.CALLS)


def test_a_parameter_reads_the_type_its_function_declares(
    temp_repo: Path, mock_ingestor: MagicMock
) -> None:
    # All three types are named below the module, the later ones with their
    # lines.
    (temp_repo / "app.ts").write_text(
        """it('one', () => {
  type State = { read: () => number };
  const first = (state: State) => state.read();
  const other = { read: () => 1 };
});
it('two', () => {
  type State = { read: () => string };
  const second = (state: State) => state.read();
});
function named() {
  interface State { read(): number }
  const third = (state: State) => state.read();
}
""",
        encoding="utf-8",
    )
    run_updater(temp_repo, mock_ingestor)
    module = f"{temp_repo.name}.app"
    calls = {
        (edge.args[0][2], edge.args[2][2])
        for edge in get_relationships(mock_ingestor, cs.RelationshipType.CALLS)
        if edge.args[2][2].endswith(".read")
        and edge.kwargs["properties"][cs.KEY_RESOLUTION]
        == cs.EdgeResolution.EXACT.value
    }
    assert calls == {
        (f"{module}.first", f"{module}.State.read"),
        (f"{module}.second", f"{module}.State@7.read"),
        (f"{module}.named.third", f"{module}.State@11.read"),
    }


def test_a_type_parameter_hides_the_named_type(
    temp_repo: Path, mock_ingestor: MagicMock
) -> None:
    (temp_repo / "app.ts").write_text(
        """type Remote = { get(url: string): string };
export function named(c: Remote) { return c.get('/a'); }
export function own<Remote extends { get(u: string): number }>(c: Remote) {
  return c.get('/a');
}
export class Box<Remote extends { get(u: string): number }> {
  read(c: Remote) { return c.get('/a'); }
}
""",
        encoding="utf-8",
    )
    run_updater(temp_repo, mock_ingestor)
    module = f"{temp_repo.name}.app"
    exact = {
        edge.args[0][2]
        for edge in get_relationships(mock_ingestor, cs.RelationshipType.CALLS)
        if edge.args[2][2] == f"{module}.Remote.get"
        and edge.kwargs["properties"][cs.KEY_RESOLUTION]
        == cs.EdgeResolution.EXACT.value
    }
    assert exact == {f"{module}.named"}
