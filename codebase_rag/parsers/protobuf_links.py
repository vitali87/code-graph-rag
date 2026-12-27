"""Collect the live resources of a single canonical snapshot without Cypher."""

from __future__ import annotations

from pathlib import Path

import codec.schema_pb2 as pb

from .. import constants as cs
from ..services.protobuf_service import ProtobufFileIngestor
from ..utils.path_utils import cached_file_identity_posix
from .contract_linking import anchor_contracts
from .contracts import ContractOperation, discover_contract_operations
from .endpoints import link_endpoint_resources
from .io_access.constants import DYNAMIC_TARGET, ResourceKind

_CLIENT_EDGES = frozenset(
    {cs.RelationshipType.READS_FROM, cs.RelationshipType.WRITES_TO}
)


def _indexed_contract_operations(
    ingestor: ProtobufFileIngestor,
    repo_path: Path,
    exclude_paths: frozenset[str] | None,
    unignore_paths: frozenset[str] | None,
) -> tuple[list[ContractOperation], dict[Path, str]]:
    resolved_repo = repo_path.resolve()
    operations: list[ContractOperation] = []
    file_ids: dict[Path, str] = {}
    for op in discover_contract_operations(repo_path, exclude_paths, unignore_paths):
        abs_path = cached_file_identity_posix(op.source)
        try:
            rel_path: str | None = (
                op.source.resolve().relative_to(resolved_repo).as_posix()
            )
        except ValueError:
            rel_path = None
        if (file_id := ingestor.indexed_file_id(abs_path, rel_path)) is not None:
            operations.append(op)
            file_ids[op.source] = file_id
    return operations, file_ids


def link_index_resources(
    ingestor: ProtobufFileIngestor,
    repo_path: Path,
    project_name: str,
    exclude_paths: frozenset[str] | None,
    unignore_paths: frozenset[str] | None,
) -> None:
    # Only live client and handler edges establish participation. Collect
    # them before writing new relationships to the same buffer.
    requests: dict[str, tuple[str, set[str], set[str]]] = {}
    endpoints: dict[str, tuple[str, str | None]] = {}
    rpcs: dict[str, str] = {}
    for edge, resource in ingestor.resource_edges():
        rel = pb.Relationship.RelationshipType.Name(edge.type)
        if rel not in _CLIENT_EDGES and rel != cs.RelationshipType.EXPOSES:
            continue
        owner = edge.source_id.partition(cs.SEPARATOR_DOT)[0]
        qn = resource.qualified_name
        if resource.kind == ResourceKind.NETWORK:
            if rel not in _CLIENT_EDGES or resource.name == DYNAMIC_TARGET:
                continue
            _, directions, callers = requests.setdefault(
                qn, (resource.name, set(), set())
            )
            method = edge.properties.fields.get(cs.KEY_HTTP_METHOD)
            directions.add(method.string_value if method else rel)
            callers.add(owner)
        elif (
            resource.kind == ResourceKind.ENDPOINT
            and rel == cs.RelationshipType.EXPOSES
        ):
            endpoints[qn] = resource.name, resource.project
        elif resource.kind == ResourceKind.RPC and owner == project_name:
            rpcs[qn] = resource.name

    networks = {
        qn: (name, frozenset(directions), frozenset(callers))
        for qn, (name, directions, callers) in requests.items()
    }
    link_endpoint_resources(ingestor, networks, endpoints)
    operations, file_ids = _indexed_contract_operations(
        ingestor, repo_path, exclude_paths, unignore_paths
    )
    if operations:
        local = {
            qn: name for qn, (name, owner) in endpoints.items() if owner == project_name
        }
        anchor_contracts(
            ingestor, operations, project_name, rpcs, local, file_ids=file_ids
        )
