"""Ground truth from analyzer elements, independent of CGR's graph joins."""

from pathlib import Path

from codebase_rag import constants as cs
from codebase_rag.parsers.dart_frontend import dart_frontend_available
from codebase_rag.parsers.dart_frontend.frontend import analyze
from codebase_rag.parsers.dart_frontend.payload import Unit, definitions
from codebase_rag.parsers.scip.schema import Declaration
from codebase_rag.utils.path_utils import walk_eligible_files

from .. import logs as ls
from ..ignore_rules import ignore_rules
from ..types_defs import (
    CallOracle,
    GraphData,
    OracleCall,
    OracleEdge,
    OracleNodeRef,
    OraclePayload,
    OracleRecord,
)
from ._common import OracleUnavailable, payload_call_edges, payload_to_graph


def dart_available() -> bool:
    return dart_frontend_available()


def _ref(decl: Declaration) -> OracleNodeRef:
    return OracleNodeRef(kind=decl.label, file=decl.start.file, line=decl.start.line)


def _payload(units: list[Unit]) -> OraclePayload:
    targets = definitions(units)
    nodes: list[OracleRecord] = []
    edges: list[OracleEdge] = []
    calls: list[OracleCall] = []
    for unit in units:
        for item in unit.declarations:
            if not (decl := targets.get(item.id)):
                continue
            nodes.append(
                OracleRecord(
                    kind=decl.label,
                    file=decl.start.file,
                    line=decl.start.line,
                    name=decl.name,
                    end_line=item.end,
                )
            )
            if item.owner and (owner := targets.get(item.owner)):
                edges.append(
                    OracleEdge(
                        rel=cs.RelationshipType.DEFINES_METHOD,
                        parent=_ref(owner),
                        child=_ref(decl),
                    )
                )
        for base in unit.bases:
            child = targets.get(base.owner)
            parent = targets.get(base.target)
            if child and parent:
                rel = (
                    cs.RelationshipType.IMPLEMENTS
                    if base.kind == "implements"
                    else cs.RelationshipType.INHERITS
                )
                edges.append(
                    OracleEdge(rel=rel, parent=_ref(child), child=_ref(parent))
                )
        for call in unit.calls:
            if (target := targets.get(call.target)) and target.label in (
                cs.NodeLabel.FUNCTION,
                cs.NodeLabel.METHOD,
            ):
                calls.append(OracleCall(file=unit.file, name=target.name))
    return OraclePayload(
        nodes=nodes,
        edges=edges,
        name_edges=[],
        calls=calls,
        covered=[u.file for u in units],
    )


def _run_dart_oracle_payload(target: Path) -> OraclePayload:
    root = target.resolve()
    files = [
        Path(path)
        for _, name, path in walk_eligible_files(root, *ignore_rules(root))
        if name.endswith(cs.EXT_DART)
    ]
    units = analyze(root, files, force=True) if files else []
    if not units:
        raise OracleUnavailable(ls.DART_ORACLE_EMPTY)
    return _payload(units)


def run_dart_oracle(target: Path) -> GraphData:
    return payload_to_graph(_run_dart_oracle_payload(target))


def run_dart_call_oracle(target: Path) -> CallOracle:
    return payload_call_edges(_run_dart_oracle_payload(target), use_covered=True)
