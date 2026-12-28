"""Structural diff between two canonical protobuf indexes (issue #1139).

A versioned snapshot sequence is only as useful as the ability to compare two
of them: which functions gained or lost CALLS edges, which FLOWS_TO paths
appeared, which modules changed coverage. Nodes match on (kind, identity,
path) — path included because a qualified name alone is not unique in the
Rust cfg-twin cases (#1017) — and relationships on (source, type, target).
Renames report as remove+add for the first cut. Cross-schema diffs are
refused: both artifacts must record the same codec schema hash in their
manifests, because field semantics may differ between schema versions.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, NamedTuple

import codec.schema_pb2 as pb

from .. import constants as cs
from .protobuf_service import ONEOF_FIELD_TO_LABEL
from .provenance import MANIFEST_FILE, _coverage_from_nodes, project_from_nodes

type JsonDict = dict[str, Any]

_NODE_FILES = (cs.PROTOBUF_INDEX_FILE, cs.PROTOBUF_NODES_FILE)
_REL_FILES = (cs.PROTOBUF_INDEX_FILE, cs.PROTOBUF_RELS_FILE)


class NodeKey(NamedTuple):
    kind: str
    identity: str
    path: str


class DiffError(ValueError):
    """The two artifacts cannot be diffed meaningfully."""


def _load_indexes(index_dir: Path, names: tuple[str, ...]) -> list[pb.GraphCodeIndex]:
    found = []
    for name in names:
        artifact = index_dir / name
        if not artifact.is_file():
            continue
        index = pb.GraphCodeIndex()
        index.ParseFromString(artifact.read_bytes())
        found.append(index)
    if not found:
        raise DiffError(f"no index artifacts in {index_dir}")
    return found


class _Capture(NamedTuple):
    labels: frozenset[str]
    relationships: frozenset[str]

    def only(self, other: _Capture) -> dict[str, list[str]]:
        return {
            cs.KEY_NODE_LABELS: sorted(self.labels - other.labels),
            cs.KEY_RELATIONSHIPS: sorted(self.relationships - other.relationships),
        }

    @property
    def excludes_flow(self) -> bool:
        return cs.RelationshipType.FLOWS_TO in self.relationships


_EMPTY_CAPTURE = _Capture(frozenset(), frozenset())


def _manifest(index_dir: Path) -> tuple[str, JsonDict]:
    # An absent/malformed manifest or missing hash means compatibility cannot
    # be verified at all; proceeding would produce a delta with unknowable
    # field semantics.
    manifest_path = index_dir / MANIFEST_FILE
    try:
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as error:
        raise DiffError(
            f"schema metadata missing: no readable manifest in {index_dir}; re-export with a manifest before diffing"
        ) from error
    if not isinstance(manifest, dict) or not isinstance(
        value := manifest.get("codec_schema_sha256"), str
    ):
        # The manifest is there, so "write one" is the wrong advice: the cgr
        # that wrote it had no codec/schema.proto to hash, and re-exporting
        # from that same install writes the same null again (#2399).
        raise DiffError(
            f"schema metadata missing: {manifest_path} records no codec_schema_sha256 because the cgr that wrote it could not find codec/schema.proto; upgrade code-graph-rag and re-index before diffing"
        )
    return value, manifest


def _capture(manifest: JsonDict, path: Path) -> _Capture:
    selection = manifest.get(cs.KEY_CAPTURE)

    def names(key: str) -> frozenset[str]:
        values = selection.get(key) if isinstance(selection, dict) else None
        if not isinstance(values, list) or not all(
            isinstance(name, str) and name for name in values
        ):
            raise DiffError(
                f"capture metadata missing or malformed in {path / MANIFEST_FILE}. Re-index before diffing"
            )
        return frozenset(values)

    return _Capture(names(cs.KEY_NODE_LABELS), names(cs.KEY_RELATIONSHIPS))


def _require_same_schema(old_hash: str, new_hash: str) -> None:
    if old_hash != new_hash:
        raise DiffError(
            "schema mismatch: the artifacts were produced by different codec "
            f"schemas ({old_hash[:12]} vs {new_hash[:12]}); field semantics "
            "may differ, so the diff would be meaningless"
        )


def _payload_fields(message) -> JsonDict:
    fields: JsonDict = {}
    # Iterate the DESCRIPTOR, not ListFields(): proto3 implicit-presence
    # scalars (flow_covered=false, start_line=0) are omitted by ListFields,
    # which would report one side of a boolean flip as null instead of its
    # declared default. Repeated containers expose extend(); scalars never do
    # (avoids the descriptor.label deprecation and the property/method drift
    # of is_repeated across protobuf versions).
    for descriptor in message.DESCRIPTOR.fields:
        value = getattr(message, descriptor.name)
        if hasattr(value, "extend"):
            if value:
                fields[descriptor.name] = [str(v) for v in value]
        else:
            fields[descriptor.name] = value
    return fields


def _node_key(node: pb.Node) -> NodeKey | None:
    kind = node.WhichOneof(cs.PROTOBUF_PAYLOAD_ONEOF)
    if kind is None:
        return None
    payload = getattr(node, kind)
    fields = {d.name for d, _v in payload.ListFields()}
    identity = ""
    if "qualified_name" in fields:
        identity = payload.qualified_name
    elif "path" in fields:
        identity = payload.path
    elif "name" in fields:
        identity = payload.name
    path = payload.path if "path" in fields else ""
    return NodeKey(kind, identity, path)


_REL_GATED_LABELS: dict[str, str] = {
    cs.NodeLabel.PARAMETER: cs.RelationshipType.HAS_PARAMETER,
    cs.NodeLabel.FIELD: cs.RelationshipType.HAS_FIELD,
    cs.NodeLabel.ENUM_VARIANT: cs.RelationshipType.HAS_VARIANT,
    cs.NodeLabel.CONSTANT: cs.RelationshipType.DEFINES_CONSTANT,
    cs.NodeLabel.PATTERN: cs.RelationshipType.IMPLEMENTS_PATTERN,
    cs.NodeLabel.CODE_SMELL: cs.RelationshipType.HAS_SMELL,
    cs.NodeLabel.SECURITY_ISSUE: cs.RelationshipType.HAS_VULNERABILITY,
}

_EDGE_PRODUCED_LABELS: dict[str, frozenset[str]] = {
    cs.NodeLabel.RESOURCE: frozenset(
        {
            cs.RelationshipType.READS_FROM,
            cs.RelationshipType.WRITES_TO,
            cs.RelationshipType.FLOWS_TO,
            cs.RelationshipType.EXPOSES,
            cs.RelationshipType.RESOLVES_TO,
        }
    ),
    cs.NodeLabel.GLOSS: frozenset(
        {
            cs.RelationshipType.ANNOTATES,
            cs.RelationshipType.MENTIONS,
        }
    ),
}


def _anchored_identities(
    indexes: list[pb.GraphCodeIndex],
    excluded: _Capture,
    partial_labels: dict[str, frozenset[str]],
) -> dict[str, set[str]]:
    anchored: dict[str, set[str]] = {label: set() for label in partial_labels}
    for index in indexes:
        for rel in index.relationships:
            rel_type = pb.Relationship.RelationshipType.Name(rel.type)
            if (
                rel_type in excluded.relationships
                or rel.source_label in excluded.labels
                or rel.target_label in excluded.labels
            ):
                continue
            if (
                rel.source_label in partial_labels
                and rel_type in partial_labels[rel.source_label]
            ):
                anchored[rel.source_label].add(rel.source_id)
            if (
                rel.target_label in partial_labels
                and rel_type in partial_labels[rel.target_label]
            ):
                anchored[rel.target_label].add(rel.target_id)
    return anchored


def _node_map(
    indexes: list[pb.GraphCodeIndex],
    excluded: _Capture = _EMPTY_CAPTURE,
    anchored: dict[str, set[str]] | None = None,
) -> dict[NodeKey, JsonDict]:
    nodes: dict[NodeKey, JsonDict] = {}
    for index in indexes:
        for node in index.nodes:
            key = _node_key(node)
            if key is None:
                continue
            label = ONEOF_FIELD_TO_LABEL.get(key.kind)
            if label in excluded.labels or (
                anchored is not None
                and label in anchored
                and key.identity not in anchored[label]
            ):
                continue
            fields = _payload_fields(getattr(node, key.kind))
            if key.kind == cs.ONEOF_MODULE and excluded.excludes_flow:
                fields.pop(cs.KEY_FLOW_COVERED, None)
            nodes[key] = fields
    return nodes


# Edge-site properties (issue #1522) locate an edge in the file; they are not
# part of the structure a diff reports, or every line shift would surface as
# a changed relationship. Per-site parallel edges collapse onto their
# endpoint triple here for the same reason.
_SITE_PROPS = frozenset(
    {
        cs.KEY_LINE,
        cs.KEY_COL,
        cs.KEY_END_LINE,
        cs.KEY_END_COL,
        *cs.RESOLUTION_EVIDENCE,
        cs.KEY_SPREAD_ARGS,
        cs.KEY_CALL_QUALIFIER,
        cs.KEY_ARG_COUNT,
        cs.KEY_KWARG_NAMES,
        cs.KEY_STAR_ARGS,
        cs.KEY_STAR_KWARGS,
        cs.KEY_ALIAS,
        cs.KEY_IMPORTED_NAME,
        # A Markdown link's words and fragment (issue #2458): two links from
        # one section to one file collapse here, and their texts with them.
        cs.KEY_LINK_TEXT,
        cs.KEY_ANCHOR,
    }
)


def _rel_excluded(
    rel: pb.Relationship,
    rel_type: str,
    excluded: _Capture,
    anchored: dict[str, set[str]] | None,
) -> bool:
    if (
        rel_type in excluded.relationships
        or rel.source_label in excluded.labels
        or rel.target_label in excluded.labels
    ):
        return True
    if anchored is None:
        return False
    if rel.source_label in anchored and rel.source_id not in anchored[rel.source_label]:
        return True
    return (
        rel.target_label in anchored and rel.target_id not in anchored[rel.target_label]
    )


def _rel_map(
    indexes: list[pb.GraphCodeIndex],
    excluded: _Capture = _EMPTY_CAPTURE,
    anchored: dict[str, set[str]] | None = None,
) -> dict[tuple[str, str, str], JsonDict]:
    rels: dict[tuple[str, str, str], JsonDict] = {}
    for index in indexes:
        for rel in index.relationships:
            rel_type = pb.Relationship.RelationshipType.Name(rel.type)
            if _rel_excluded(rel, rel_type, excluded, anchored):
                continue
            key = (rel.source_id, rel_type, rel.target_id)
            props = {k: v for k, v in rel.properties.items() if k not in _SITE_PROPS}
            rels.setdefault(key, {}).update(props)
    return rels


def _changed_fields(old: JsonDict, new: JsonDict) -> JsonDict:
    delta: JsonDict = {}
    for field in sorted(set(old) | set(new)):
        if old.get(field) != new.get(field):
            delta[field] = {"old": old.get(field), "new": new.get(field)}
    return delta


def _node_delta(
    old_nodes: dict[NodeKey, JsonDict], new_nodes: dict[NodeKey, JsonDict]
) -> JsonDict:
    added = sorted(set(new_nodes) - set(old_nodes))
    removed = sorted(set(old_nodes) - set(new_nodes))
    changed = {}
    for key in sorted(set(old_nodes) & set(new_nodes)):
        delta = _changed_fields(old_nodes[key], new_nodes[key])
        if delta:
            changed["::".join(key)] = delta
    return {
        "added": ["::".join(k) for k in added],
        "removed": ["::".join(k) for k in removed],
        "changed": changed,
    }


def _rel_delta(
    old_rels: dict[tuple[str, str, str], JsonDict],
    new_rels: dict[tuple[str, str, str], JsonDict],
) -> JsonDict:
    by_type: dict[str, dict[str, list[str] | JsonDict]] = {}

    def _bucket(rel_type: str) -> dict:
        return by_type.setdefault(rel_type, {"added": [], "removed": [], "changed": {}})

    for src, rel_type, dst in sorted(set(new_rels) - set(old_rels)):
        _bucket(rel_type)["added"].append(f"{src} -> {dst}")
    for src, rel_type, dst in sorted(set(old_rels) - set(new_rels)):
        _bucket(rel_type)["removed"].append(f"{src} -> {dst}")
    for key in sorted(set(old_rels) & set(new_rels)):
        delta = _changed_fields(old_rels[key], new_rels[key])
        if delta:
            src, rel_type, dst = key
            _bucket(rel_type)["changed"][f"{src} -> {dst}"] = delta
    return dict(sorted(by_type.items()))


def _coverage_delta(
    old_indexes: list[pb.GraphCodeIndex],
    new_indexes: list[pb.GraphCodeIndex],
    excluded: _Capture,
) -> JsonDict:
    if cs.NodeLabel.MODULE in excluded.labels:
        return {"flow_covered_flips": {}, "per_language": {}}
    old_nodes = [n for i in old_indexes for n in i.nodes]
    new_nodes = [n for i in new_indexes for n in i.nodes]
    old_cov = _coverage_from_nodes(old_nodes)
    new_cov = _coverage_from_nodes(new_nodes)
    if excluded.excludes_flow:
        for row in (*old_cov.values(), *new_cov.values()):
            row.pop(cs.KEY_FLOW_COVERED, None)
        return {
            "flow_covered_flips": {},
            "per_language": _changed_fields(old_cov, new_cov),
        }
    flips = {}
    old_flow = {
        _node_key(n): n.module.flow_covered
        for n in old_nodes
        if n.WhichOneof(cs.PROTOBUF_PAYLOAD_ONEOF) == cs.ONEOF_MODULE
    }
    for n in new_nodes:
        if n.WhichOneof(cs.PROTOBUF_PAYLOAD_ONEOF) != cs.ONEOF_MODULE:
            continue
        key = _node_key(n)
        if (
            key is not None
            and key in old_flow
            and old_flow[key] != n.module.flow_covered
        ):
            flips["::".join(key)] = {
                "old": old_flow[key],
                "new": n.module.flow_covered,
            }
    return {
        "flow_covered_flips": flips,
        "per_language": _changed_fields(old_cov, new_cov),
    }


def _describe_exclusions(categories: dict[str, list[str]]) -> str:
    return (
        ", ".join(categories[cs.KEY_NODE_LABELS] + categories[cs.KEY_RELATIONSHIPS])
        or "-"
    )


def diff_indexes(
    old_dir: Path, new_dir: Path, *, allow_capture_mismatch: bool = False
) -> JsonDict:
    """Compare structural changes within the facts both snapshots captured."""
    old_hash, old_manifest = _manifest(old_dir)
    new_hash, new_manifest = _manifest(new_dir)
    _require_same_schema(old_hash, new_hash)
    old = _capture(old_manifest, old_dir)
    new = _capture(new_manifest, new_dir)
    result: JsonDict = {}
    if old != new:
        old_only, new_only = old.only(new), new.only(old)
        if not allow_capture_mismatch:
            raise DiffError(
                f"capture mismatch. Old only ({_describe_exclusions(old_only)}). "
                f"New only ({_describe_exclusions(new_only)}). "
                "Use the same capture selection or pass --allow-capture-mismatch to compare shared facts"
            )
        result[cs.KEY_CAPTURE] = {"old_only": old_only, "new_only": new_only}
    excluded_rels = old.relationships ^ new.relationships
    gated_labels = frozenset(
        label for label, rel in _REL_GATED_LABELS.items() if rel in excluded_rels
    )
    excluded = _Capture((old.labels ^ new.labels) | gated_labels, excluded_rels)
    old_nodes = _load_indexes(old_dir, _NODE_FILES)
    new_nodes = _load_indexes(new_dir, _NODE_FILES)
    # Older manifests lack the name. Use the actual project roots for both
    # sides so a different prefix cannot turn the entire graph into churn.
    old_project = project_from_nodes(n for idx in old_nodes for n in idx.nodes)
    new_project = project_from_nodes(n for idx in new_nodes for n in idx.nodes)
    if old_project and new_project and old_project != new_project:
        raise DiffError(
            f"Project mismatch. The old snapshot names {old_project!r} and the new one names {new_project!r}. "
            "Run cgr index with the same --project-name for both snapshots."
        )
    old_rel_indexes = _load_indexes(old_dir, _REL_FILES)
    new_rel_indexes = _load_indexes(new_dir, _REL_FILES)
    partial_labels = {
        label: producer_rels
        for label, producer_rels in _EDGE_PRODUCED_LABELS.items()
        if label not in excluded.labels and (producer_rels & excluded.relationships)
    }
    old_anchored = (
        _anchored_identities(old_rel_indexes, excluded, partial_labels)
        if partial_labels
        else None
    )
    new_anchored = (
        _anchored_identities(new_rel_indexes, excluded, partial_labels)
        if partial_labels
        else None
    )
    result["nodes"] = _node_delta(
        _node_map(old_nodes, excluded, old_anchored),
        _node_map(new_nodes, excluded, new_anchored),
    )
    result["relationships"] = _rel_delta(
        _rel_map(old_rel_indexes, excluded, old_anchored),
        _rel_map(new_rel_indexes, excluded, new_anchored),
    )
    result["coverage"] = _coverage_delta(old_nodes, new_nodes, excluded)
    return result


def diff_is_empty(diff: JsonDict) -> bool:
    nodes = diff["nodes"]
    coverage = diff["coverage"]
    return (
        not nodes["added"]
        and not nodes["removed"]
        and not nodes["changed"]
        and not diff["relationships"]
        and not coverage["flow_covered_flips"]
        and not coverage["per_language"]
    )
