import re
from collections.abc import Callable, Iterable
from pathlib import Path

from codebase_rag import constants as cs
from codebase_rag import cypher_queries as cq
from codebase_rag import graph_updater as gu
from codebase_rag import source_symbols
from codebase_rag.capture import resolve_capture
from codebase_rag.graph_updater import GraphUpdater
from codebase_rag.messaging import graph as topic_graph
from codebase_rag.messaging import linking as topic_linking
from codebase_rag.messaging import queries as topic_queries
from codebase_rag.parser_loader import load_parsers
from codebase_rag.parsers import django_routes
from codebase_rag.parsers.flow_access.constants import (
    KEY_KIND,
    KEY_SCOPE,
    KEY_THROUGH,
    FlowKind,
)
from codebase_rag.types_defs import (
    PropertyDict,
    PropertyValue,
    ResultRow,
    ResultScalar,
    ResultValue,
)
from codebase_rag.utils import qn_markers

from . import constants as ec
from .ignore_rules import ignore_rules
from .types_defs import DefNode, EdgeKey, GraphData, NameEdge, NodeKey

_RelTuple = tuple[str, PropertyValue, str, str, PropertyValue]
_NodeId = tuple[str, PropertyValue]
#: The merge-key properties a relationship carries, as (name, value) pairs in
#: the order `MERGE_KEY_PROPS_BY_REL` lists them. Pairs rather than bare values
#: so a row carrying only `line` cannot collide with one carrying only `col`.
_SiteKey = tuple[tuple[str, PropertyValue], ...]
#: What the stateful store keys an edge on: the endpoints AND the site, which
#: is what the production store does (`MERGE_KEY_PROPS_BY_REL`). Keyed on
#: endpoints alone, a caller that reached the same callee twice held two edges
#: in production and one here, and the second site overwrote the first (#1911).
_EdgeKey = tuple[str, PropertyValue, str, str, PropertyValue, _SiteKey]


def _site_key(rel_type: str, properties: PropertyDict | None) -> _SiteKey:
    """The part of an edge's identity that is not its endpoints.

    Mirrors the production store: `MERGE_KEY_PROPS_BY_REL` names the props that
    join the MERGE key for a relationship type, and props absent from a batch's
    rows are dropped from the key at flush time -- so a CALLS row with no site
    still merges on its endpoints alone, exactly as it does here.
    """
    key_props = cs.MERGE_KEY_PROPS_BY_REL.get(rel_type, ())
    if not key_props or not properties:
        return ()
    return tuple((prop, properties[prop]) for prop in key_props if prop in properties)


class _CapturingIngestor:
    def __init__(self) -> None:
        self.nodes: dict[_NodeId, PropertyDict] = {}
        self.rels: list[_RelTuple] = []
        self.resource_flows: set[tuple[str, str, str]] = set()

    def ensure_node_batch(self, label: str, properties: PropertyDict) -> None:
        # Production writes are MERGE (n {qn}) SET n += props: additive. Some
        # passes deliberately re-emit a node with a PARTIAL row (the Rust
        # external-trait-override flag carries only qualified_name +
        # overrides_external), so replacing the dict would wipe path/span/
        # fingerprint off the already-captured definition.
        uid = properties[cs.NODE_UNIQUE_CONSTRAINTS[label]]
        self.nodes.setdefault((str(label), uid), {}).update(properties)

    def ensure_relationship_batch(
        self,
        from_spec: tuple[str, str, PropertyValue],
        rel_type: str,
        to_spec: tuple[str, str, PropertyValue],
        properties: PropertyDict | None = None,
    ) -> None:
        from_label, _from_key, from_val = from_spec
        to_label, _to_key, to_val = to_spec
        if (
            rel_type == cs.RelationshipType.FLOWS_TO
            and properties
            and properties.get(KEY_KIND) == FlowKind.RESOURCE
            and (scope := properties.get(KEY_SCOPE))
        ):
            self.resource_flows.add((str(scope), str(from_val), str(to_val)))
        self.rels.append(
            (str(from_label), from_val, str(rel_type), str(to_label), to_val)
        )

    def flush_all(self) -> None:
        return None

    def fetch_all(
        self, query: str, params: PropertyDict | None = None
    ) -> list[ResultRow]:
        return []

    def execute_write(self, query: str, params: PropertyDict | None = None) -> None:
        return None


_MODULE_LABEL = cs.NodeLabel.MODULE.value
_EXTERNAL_MODULE_LABEL = cs.NodeLabel.EXTERNAL_MODULE.value
_EXTERNAL_PACKAGE_LABEL = cs.NodeLabel.EXTERNAL_PACKAGE.value
_PROJECT_LABEL = cs.NodeLabel.PROJECT.value
_DEPENDS_ON_EXTERNAL = cs.RelationshipType.DEPENDS_ON_EXTERNAL.value
_FILE_LABEL = cs.NodeLabel.FILE.value
_FOLDER_LABEL = cs.NodeLabel.FOLDER.value
_PACKAGE_LABEL = cs.NodeLabel.PACKAGE.value
_RESOURCE_LABEL = cs.NodeLabel.RESOURCE.value
_FLOWS_TO = cs.RelationshipType.FLOWS_TO.value
_DEFINES_RELS = frozenset(
    {
        cs.RelationshipType.DEFINES.value,
        cs.RelationshipType.DEFINES_METHOD.value,
    }
)
# What CYPHER_DELETE_MODULE walks: the definitions plus what hangs off them
# by ownership. Kept separate from _DEFINES_RELS, which the definition
# queries use and which must not see a Parameter as a definition.
#
# This is a hand-maintained copy of a list that lives in the query, so it
# drifts silently -- it had already lost CONTAINS_SECTION, and a re-parsed
# document kept every Section here while production deleted them (#1938).
# `TestTheModuleSubtreeWalkMirrorsTheDeleteQuery` derives the expected set
# from CYPHER_DELETE_MODULE itself and fails if the two diverge again.
_MODULE_SUBTREE_RELS = _DEFINES_RELS | {
    cs.RelationshipType.HAS_PARAMETER.value,
    cs.RelationshipType.HAS_FIELD.value,
    cs.RelationshipType.HAS_VARIANT.value,
    cs.RelationshipType.CONTAINS_SECTION.value,
    cs.RelationshipType.DEFINES_CONSTANT.value,
    cs.RelationshipType.IMPLEMENTS_PATTERN.value,
    cs.RelationshipType.HAS_SMELL.value,
    cs.RelationshipType.HAS_VULNERABILITY.value,
}
# What CYPHER_RETIRE_PROJECT walks: the project's containers, then what the
# ones carrying its prefix define.
_PROJECT_CONTAINMENT_RELS = frozenset(
    {
        cs.RelationshipType.CONTAINS_PACKAGE.value,
        cs.RelationshipType.CONTAINS_FOLDER.value,
        cs.RelationshipType.CONTAINS_FILE.value,
        cs.RelationshipType.CONTAINS_MODULE.value,
        cs.RelationshipType.CONTAINS_SECTION.value,
    }
)
# The only edges into a Folder or File, which the shared-node claim check of
# CYPHER_DELETE_UNCLAIMED_FOLDER climbs before it looks for a Project.
_SHARED_ENTRY_RELS = frozenset(
    {
        cs.RelationshipType.CONTAINS_FOLDER.value,
        cs.RelationshipType.CONTAINS_FILE.value,
    }
)
_PROJECT_DEFINED_RELS = _DEFINES_RELS | {
    cs.RelationshipType.HAS_PARAMETER.value,
    cs.RelationshipType.HAS_FIELD.value,
    cs.RelationshipType.HAS_VARIANT.value,
}
# Labels the C# partial-join and Go col-keyed rehydration queries select on.
_CSHARP_TYPE_LABELS = frozenset(
    {
        cs.NodeLabel.CLASS.value,
        cs.NodeLabel.INTERFACE.value,
        cs.NodeLabel.ENUM.value,
    }
)
_GO_TYPE_LABELS = _CSHARP_TYPE_LABELS | {
    cs.NodeLabel.TYPE.value,
    cs.NodeLabel.UNION.value,
}
# Queries this double deliberately does NOT model, so `case _` can raise for
# everything else without pretending these are graph reads (issue #1716).
#
# `CYPHER_QUERY_EMBEDDINGS` drives Pass 4, which reads function bodies and
# writes vectors to Qdrant. The double models the graph, not the vector store,
# and its caller already treats an empty result as "no functions to embed" and
# returns -- verified at graph_updater's embeddings pass, not assumed. An
# emulation would invite the double into work it cannot represent.
#
# `CYPHER_UNANCHORED_GLOSSES` opens the gloss repair pass at the end of every
# sync (issue #1808, stage four). The double holds no Gloss nodes -- its
# `execute_write` ignores the gloss statements, and a gloss's edges are
# restored rather than re-derived -- so "no unattached notes" is the true
# answer here, not a silent default. The hash lookup that follows is issued
# only for notes this read returned, so it is deliberately NOT listed: if a
# test ever reaches it, the double is missing a real case.
#
# `CYPHER_QUERY_PROJECT_NODE_IDS` reads the internal ids a retired project's
# vectors are keyed by (issue #2412). The double has no internal ids and no
# vector store, so "no vectors to delete" is its true answer.
#
# `CYPHER_GLOSS_MENTION_ANCHORS` opens the mention pass that follows the
# repair (issue #3230). With no Gloss nodes there is no note that mentions
# anything, so the lookups it would lead to are never issued.
#
# `CYPHER_NOTES_ON_UNHASHED` opens `gloss_upgrade`'s read before a re-parse of
# files nobody edited. With no Gloss nodes no note sits on anything.
_NOT_MODELLED: frozenset[str] = frozenset(
    {
        cs.CYPHER_QUERY_EMBEDDINGS,
        cs.CYPHER_QUERY_PROJECT_NODE_IDS,
        cq.CYPHER_NOTES_ON_UNHASHED,
        cq.CYPHER_UNANCHORED_GLOSSES,
        cq.CYPHER_GLOSS_MENTION_ANCHORS,
    }
)
_MODULE_QN_LABELS = frozenset(
    {
        _MODULE_LABEL,
        cs.NodeLabel.MODULE_INTERFACE.value,
    }
)
_DEFINITION_LABELS = frozenset(
    {
        cs.NodeLabel.FUNCTION.value,
        cs.NodeLabel.METHOD.value,
        cs.NodeLabel.CLASS.value,
        cs.NodeLabel.INTERFACE.value,
        cs.NodeLabel.ENUM.value,
        cs.NodeLabel.TYPE.value,
        cs.NodeLabel.UNION.value,
    }
)
_INBOUND_DEPENDENT_RELS = frozenset(
    {
        cs.RelationshipType.CALLS.value,
        cs.RelationshipType.REFERENCES.value,
        cs.RelationshipType.INSTANTIATES.value,
        cs.RelationshipType.IMPORTS.value,
        cs.RelationshipType.INHERITS.value,
        cs.RelationshipType.IMPLEMENTS.value,
        cs.RelationshipType.OVERRIDES.value,
        cs.RelationshipType.RETURNS.value,
        cs.RelationshipType.ACCEPTS.value,
        # A gloss's edges are restored, never re-derived (issue #1808).
        cs.RelationshipType.ANNOTATES.value,
        cs.RelationshipType.MENTIONS.value,
        # A link into a re-parsed document's Section (issue #2458).
        cs.RelationshipType.LINKS_TO.value,
    }
)
# The dependency relations CYPHER_AFFECTED_CALLER_PATHS walks: a file holding
# one of these into a re-indexed file is re-parsed rather than restored
# verbatim (issue #1229 phase 4). REFERENCES is in, OVERRIDES is out, exactly
# as in the production query; IMPLEMENTS joined both lists with issue #1565.
_AFFECTED_CALLER_RELS = frozenset(
    {
        cs.RelationshipType.CALLS.value,
        cs.RelationshipType.REFERENCES.value,
        cs.RelationshipType.INSTANTIATES.value,
        cs.RelationshipType.IMPORTS.value,
        cs.RelationshipType.INHERITS.value,
        cs.RelationshipType.IMPLEMENTS.value,
    }
)
# Labels CYPHER_FLOW_DEFINITIONS and CYPHER_FLOW_CALLABLES select on.
_FLOW_CALLABLE_LABELS = frozenset(
    {cs.NodeLabel.FUNCTION.value, cs.NodeLabel.METHOD.value, cs.NodeLabel.CLASS.value}
)
# Labels CYPHER_PROJECT_ROUTE_HANDLERS selects on.
_ROUTE_HANDLER_LABELS = frozenset(
    {cs.NodeLabel.FUNCTION.value, cs.NodeLabel.METHOD.value}
)
_INHERITS_REL = cs.RelationshipType.INHERITS.value
# The path-keyed labels the isolated check's scope reaches beside the
# module subtrees, and the far-end labels whose properties the capture
# carries (issue #1718); both mirror the production query's label lists.
_CHECK_PATH_LABELS = frozenset({_FILE_LABEL, _FOLDER_LABEL, _PACKAGE_LABEL})
_SHARED_ORPHAN_LABELS = frozenset({_EXTERNAL_MODULE_LABEL, cs.NodeLabel.RESOURCE.value})
_CHECK_FAR_PROP_LABELS = frozenset(
    {
        _EXTERNAL_MODULE_LABEL,
        cs.NodeLabel.RESOURCE.value,
        cs.NodeLabel.GLOSS.value,
        # A finding the re-parse rewrites in place keeps its qualified name,
        # so only its captured properties can restore it (#1718).
        cs.NodeLabel.CODE_SMELL.value,
        cs.NodeLabel.SECURITY_ISSUE.value,
        cs.NodeLabel.PATTERN.value,
    }
)
_CHECK_FINDING_LABELS = frozenset(
    {
        cs.NodeLabel.CODE_SMELL.value,
        cs.NodeLabel.SECURITY_ISSUE.value,
        cs.NodeLabel.PATTERN.value,
    }
)
_CHECK_KEY_FIELDS = (cs.KEY_QUALIFIED_NAME, cs.KEY_ABSOLUTE_PATH, cs.KEY_NAME)


def _str(value: PropertyValue | None) -> str:
    return value if isinstance(value, str) else ""


def _opt_str(value: PropertyValue | None) -> str | None:
    return value if isinstance(value, str) else None


def _in_project(qn: str, project_name: str, prefix: str) -> bool:
    return qn == project_name or qn.startswith(prefix)


def _result(value: PropertyValue | None) -> ResultValue:
    if isinstance(value, list):
        return [str(item) for item in value]
    if isinstance(value, float):
        return int(value) if value.is_integer() else str(value)
    return value


def _result_props(
    props: PropertyDict,
) -> dict[str, ResultScalar | list[ResultScalar]]:
    return {
        key: list[ResultScalar](value) if isinstance(value, list) else value
        for key, value in props.items()
    }


def _text(value: PropertyValue) -> str | None:
    # path / qualified_name / absolute_path are always textual; narrow the
    # general PropertyValue (which includes list[str]) to the ResultValue
    # shape the prune query consumer expects.
    return value if isinstance(value, str) else None


def _node_ref(label: str, uid: PropertyValue) -> str:
    # A node as a query's `id(n)` names it: unique, and the same in every read.
    return f"{label}\x00{uid}"


def _outside(method: PropertyDict, holder: PropertyDict) -> bool:
    # Whether `method` starts before its holder does or not before its last
    # line. No answer without the three lines, as Cypher's null gives none.
    line = method.get(cs.KEY_START_LINE)
    first, last = holder.get(cs.KEY_START_LINE), holder.get(cs.KEY_END_LINE)
    if not (isinstance(line, int) and isinstance(first, int) and isinstance(last, int)):
        return False
    return not first <= line < last


def _texts(value: PropertyValue | None) -> list[ResultScalar] | None:
    # A stored list property as the store returns it; absent reads as null.
    return [_text(item) for item in value] if isinstance(value, list) else None


def _shadowed_by_longer_owner(
    qualified_name: str, longer_project_prefixes: set[str]
) -> bool:
    return any(
        qualified_name == project_name
        or qualified_name.startswith(f"{project_name}{cs.SEPARATOR_DOT}")
        for project_name in longer_project_prefixes
    )


# What C# overload ranking reads of an unchanged definition (PR 2814 review),
# returned by CYPHER_ALL_DEFINITION_QNS beside the extension-method entry.
_CSHARP_RANKING_KEYS = (
    cs.KEY_POSITIONAL_PARAMS,
    cs.KEY_MODIFIERS,
    cs.KEY_TYPE_PARAMETERS,
    cs.KEY_TYPE_CONSTRAINTS,
    cs.KEY_IMPLICIT_CONVERSION,
    cs.KEY_PARAMETER_MODES,
    cs.KEY_GENERIC_BASES,
    cs.KEY_TYPE_PARAMETER_VARIANCES,
    cs.KEY_VALUE_TYPE,
    cs.KEY_BASE_TYPES,
    cs.KEY_INDEXER_TYPES,
    cs.KEY_FIELD_TYPES,
)


def _csharp_ranking_columns(props: dict[str, PropertyValue]) -> ResultRow:
    # The read-back's C# ranking columns, each as stored or None.
    return {key: _result(props.get(key)) for key in _CSHARP_RANKING_KEYS}


def _int(value: PropertyValue) -> int | None:
    # start_line / end_line are always integral; narrow the general
    # PropertyValue (whose list[str] member clashes with ResultValue) to the
    # ResultValue shape. bool is an int subclass but line numbers are never
    # bool, so the guard is exact.
    return value if isinstance(value, int) else None


_CYPHER_PARAM = re.compile(ec.CYPHER_PARAM_PATTERN)


def _require_bound_params(query: str, params: PropertyDict | None) -> None:
    """Refuse a statement with an unbound `$name`, as the real store does.

    The double matches queries by identity and reads only the parameters it
    needs, so a caller that dropped one the Cypher text still names used to
    pass here while Memgraph failed it on every sync (issue #2392).
    """
    if missing := sorted(set(_CYPHER_PARAM.findall(query)) - set(params or {})):
        raise ValueError(
            ec.CYPHER_PARAMS_MISSING.format(names=", ".join(missing), query=query)
        )


_REMOTE_NETWORK_KIND = "NETWORK"
_REMOTE_DIRECT_KINDS = frozenset({"RPC", "DISPATCH"})


class _StatefulIngestor:
    # A faithful in-memory stand-in for the persistent graph store. Unlike
    # _CapturingIngestor it implements the QueryProtocol delete/fetch Cypher
    # the incremental updater issues, so an incrementally mutated graph can be
    # compared against a clean re-index. Only the exact queries cgr emits are
    # emulated (matched by identity).
    def __init__(self) -> None:
        self.nodes: dict[_NodeId, PropertyDict] = {}
        self.edge_props: dict[_EdgeKey, PropertyDict] = {}
        # Adjacency indexes so a subtree delete costs the subtree, not a
        # scan of every edge per node (the real store has indexes too).
        self._out: dict[_NodeId, set[_EdgeKey]] = {}
        self._in: dict[_NodeId, set[_EdgeKey]] = {}

    def ensure_node_batch(self, label: str, properties: PropertyDict) -> None:
        # Same += merge semantics as _CapturingIngestor: partial re-emissions
        # must never wipe the properties of an already-ingested node.
        uid = properties[cs.NODE_UNIQUE_CONSTRAINTS[label]]
        self.nodes.setdefault((str(label), uid), {}).update(properties)

    def ensure_relationship_batch(
        self,
        from_spec: tuple[str, str, PropertyValue],
        rel_type: str,
        to_spec: tuple[str, str, PropertyValue],
        properties: PropertyDict | None = None,
    ) -> None:
        from_label, _from_key, from_val = from_spec
        to_label, _to_key, to_val = to_spec
        edge = (
            str(from_label),
            from_val,
            str(rel_type),
            str(to_label),
            to_val,
            _site_key(str(rel_type), properties),
        )
        self._out.setdefault((str(from_label), from_val), set()).add(edge)
        self._in.setdefault((str(to_label), to_val), set()).add(edge)
        if properties:
            self.edge_props[edge] = dict(properties)

    @property
    def keyed_edges(self) -> set[_EdgeKey]:
        """Every edge with its site, one entry per site."""
        return {edge for edges in self._out.values() for edge in edges}

    def props_for(self, edge: _RelTuple | _EdgeKey) -> PropertyDict:
        """Properties of an edge, given either its keyed or its endpoint form.

        Readers that snapshot the endpoint view still need the properties, and
        `edge_props` is keyed by site -- a five-element lookup would silently
        return `{}` and turn a property comparison into a comparison of
        nothing. An endpoint form can cover several sites; their props are
        merged in site order, which is what such a reader saw before sites
        existed.
        """
        if len(edge) == 6:
            return dict(self.edge_props.get(edge, {}))  # type: ignore[arg-type]
        # Only the source node's own adjacency can hold the edge's sites, so
        # read that rather than rebuilding every edge in the store per call
        # (issue #2116).
        merged: PropertyDict = {}
        endpoint = tuple(edge)
        for keyed in sorted(
            (e for e in self._out.get((edge[0], edge[1]), ()) if e[:5] == endpoint),
            key=repr,
        ):
            merged.update(self.edge_props.get(keyed, {}))
        return merged

    @property
    def edges(self) -> set[_RelTuple]:
        """Every edge by endpoints alone, one entry per node pair.

        A view over `keyed_edges`, so a caller that reached the same callee
        twice appears once here and twice there -- which is what the
        production store does, and what this stand-in did not (#1911).
        """
        return {edge[:5] for edge in self.keyed_edges}

    # --- structural delta reads (issue #1525) --------------------------------

    _DELTA_NODE_KEYS = (
        cs.KEY_GENERATED,
        cs.KEY_QUALIFIED_NAME,
        cs.KEY_NAME,
        cs.KEY_PATH,
        cs.KEY_START_LINE,
        cs.KEY_START_COL,
        cs.KEY_END_LINE,
        cs.KEY_POSITIONAL_PARAMS,
        cs.KEY_AST_FINGERPRINT,
        cs.KEY_AST_FINGERPRINT_NODES,
        cs.KEY_AST_BRANCH_FINGERPRINTS,
        cs.KEY_DECORATORS,
        cs.KEY_MODIFIERS,
        cs.KEY_IS_EXPORTED,
        cs.KEY_RUST_CFG_TEST_MODS,
        cs.KEY_RUST_UNGATED_MODS,
        cs.KEY_NAMESPACE,
    )
    _DELTA_SITE_RELS = frozenset(
        {
            cs.RelationshipType.CALLS.value,
            cs.RelationshipType.REFERENCES.value,
            cs.RelationshipType.INSTANTIATES.value,
        }
    )
    _DELTA_SKIPPED_LABELS = frozenset(
        {_FILE_LABEL, _FOLDER_LABEL, cs.NodeLabel.MODULE.value}
    )

    def _delta_node_row(self, label: str, props: PropertyDict) -> ResultRow:
        row: ResultRow = {cs.KEY_LABEL: label}
        for key in self._DELTA_NODE_KEYS:
            row[key] = _result(props.get(key))
        return row

    def _delta_path_of(self, label: str, uid: PropertyValue) -> str:
        return _str(self.nodes.get((label, uid), {}).get(cs.KEY_PATH))

    def _delta_definitions(
        self,
        prefix: str,
        paths: set[str] | None,
        qns: set[str] | None,
        longer_project_prefixes: set[str],
    ) -> list[ResultRow]:
        rows: list[ResultRow] = []
        for (label, _uid), props in self.nodes.items():
            qn = _str(props.get(cs.KEY_QUALIFIED_NAME))
            if not qn or label in self._DELTA_SKIPPED_LABELS:
                continue
            # The project prefix binds on BOTH branches: the by-qn lookup is
            # reached with callee names that CYPHER_DELTA_SITES did not
            # prefix-scope, so a shared graph can hold a same-named
            # definition from another project.
            if not qn.startswith(prefix) or _shadowed_by_longer_owner(
                qn, longer_project_prefixes
            ):
                continue
            if paths is not None and props.get(cs.KEY_PATH) not in paths:
                continue
            if qns is not None and qn not in qns:
                continue
            rows.append(self._delta_node_row(label, props))
        return rows

    def _delta_bases(self, qns: set[str]) -> list[ResultRow]:
        inherits = cs.RelationshipType.INHERITS.value
        return [
            {cs.KEY_FROM_QN: _result(fv), cs.KEY_TO_QN: _result(tv)}
            for (fl, fv, rel, _tl, tv) in sorted(self.edges, key=repr)
            if rel == inherits
            and fl not in self._DELTA_SKIPPED_LABELS
            and _str(fv) in qns
        ]

    def _delta_sites(
        self, prefix: str, paths: set[str], longer_project_prefixes: set[str]
    ) -> list[ResultRow]:
        # Through the adjacency indexes: the edges into and out of the
        # nodes at `paths`, not a scan of every edge.
        candidates: set[_EdgeKey] = set()
        for node_id, props in self.nodes.items():
            if props.get(cs.KEY_PATH) in paths:
                candidates.update(self._in.get(node_id, ()))
                candidates.update(self._out.get(node_id, ()))
        rows: list[ResultRow] = []
        ordered: list[_EdgeKey] = sorted(candidates, key=repr)
        for edge in ordered:
            fl, fv, rel, tl, tv, _site = edge
            caller_qn = _str(fv)
            if (
                rel not in self._DELTA_SITE_RELS
                or not caller_qn.startswith(prefix)
                or _shadowed_by_longer_owner(caller_qn, longer_project_prefixes)
            ):
                continue
            from_path = self._delta_path_of(fl, fv)
            to_path = self._delta_path_of(tl, tv)
            if from_path not in paths and to_path not in paths:
                continue
            props = self.edge_props.get(edge, {})
            rows.append(
                {
                    cs.KEY_FROM_QN: _result(fv),
                    cs.KEY_FROM_PATH: _result(from_path),
                    cs.KEY_REL_TYPE: _result(rel),
                    cs.KEY_TO_QN: _result(tv),
                    cs.KEY_TO_PATH: _result(to_path),
                    cs.KEY_RESOLUTION: _result(props.get(cs.KEY_RESOLUTION)),
                    cs.KEY_CANDIDATES: _result(props.get(cs.KEY_CANDIDATES)),
                    cs.KEY_HEURISTIC_KIND: _result(props.get(cs.KEY_HEURISTIC_KIND)),
                    cs.KEY_SPREAD_ARGS: _result(props.get(cs.KEY_SPREAD_ARGS)),
                    cs.KEY_CALL_QUALIFIER: _result(props.get(cs.KEY_CALL_QUALIFIER)),
                    cs.KEY_LINE: _result(props.get(cs.KEY_LINE)),
                    cs.KEY_COL: _result(props.get(cs.KEY_COL)),
                    cs.KEY_ARG_COUNT: _result(props.get(cs.KEY_ARG_COUNT)),
                    cs.KEY_KWARG_NAMES: _result(props.get(cs.KEY_KWARG_NAMES)),
                    cs.KEY_STAR_ARGS: _result(props.get(cs.KEY_STAR_ARGS)),
                    cs.KEY_STAR_KWARGS: _result(props.get(cs.KEY_STAR_KWARGS)),
                }
            )
        return rows

    def _delta_callers_of(
        self, prefix: str, qns: set[str], longer_project_prefixes: set[str]
    ) -> list[ResultRow]:
        # Through the inbound index, the way the real query uses the
        # qualified-name index: one lookup per frontier name.
        rows: list[ResultRow] = []
        seen: set[tuple[str, str, str]] = set()
        labels = [
            label
            for label in (str(value) for value in cs.NodeLabel)
            if label not in self._DELTA_SKIPPED_LABELS
        ]
        for qn in sorted(qns):
            for label in labels:
                if (label, qn) not in self.nodes:
                    continue
                self._delta_callers_into(
                    prefix, (label, qn), longer_project_prefixes, seen, rows
                )
        return rows

    def _delta_remote_callers_of(
        self, prefix: str, qns: set[str], *, direct: bool
    ) -> list[ResultRow]:
        # The remote hop the way the two real queries join it: handler
        # -EXPOSES-> resource, then either NETWORK -RESOLVES_TO-> resource
        # with the NETWORK's READS_FROM/WRITES_TO callers, or the resource's
        # own callers (RPC / dispatch). Not scoped by caller project. The
        # queries RETURN DISTINCT: a caller that reads and writes one
        # resource is one row here too.
        rows: list[ResultRow] = []
        seen: set[tuple[str, ...]] = set()
        access = {
            cs.RelationshipType.READS_FROM.value,
            cs.RelationshipType.WRITES_TO.value,
        }
        for (label, uid), _props in list(self.nodes.items()):
            handler = _str(uid)
            if handler not in qns:
                continue
            for edge in self._out.get((label, uid), ()):
                if edge[2] != cs.RelationshipType.EXPOSES.value:
                    continue
                resource = (edge[3], edge[4])
                endpoint = _str(self.nodes.get(resource, {}).get(cs.KEY_NAME))
                sources: list[tuple[_NodeId, str]] = []
                if direct:
                    # The direct shape is the RPC and dispatch kinds only, the
                    # way the query filters them: an ordinary endpoint reached
                    # without a NETWORK hop is not a remote call site.
                    if (
                        _str(self.nodes.get(resource, {}).get(cs.KEY_KIND))
                        in _REMOTE_DIRECT_KINDS
                    ):
                        sources.append((resource, endpoint))
                else:
                    for inbound in self._in.get(resource, ()):
                        if inbound[2] != cs.RelationshipType.RESOLVES_TO.value:
                            continue
                        network = (inbound[0], inbound[1])
                        # Only a NETWORK resource resolves to an endpoint the
                        # way the query means it.
                        if (
                            _str(self.nodes.get(network, {}).get(cs.KEY_KIND))
                            != _REMOTE_NETWORK_KIND
                        ):
                            continue
                        sources.append(
                            (
                                network,
                                _str(self.nodes.get(network, {}).get(cs.KEY_NAME)),
                            )
                        )
                for node, url in sources:
                    for inbound in self._in.get(node, ()):
                        if inbound[2] not in access:
                            continue
                        caller = self.nodes.get((inbound[0], inbound[1]))
                        # A caller in the handler's own project is local.
                        if caller is None or _str(inbound[1]).startswith(prefix):
                            continue
                        row: ResultRow = {
                            cs.KEY_HANDLER: handler,
                            cs.KEY_ENDPOINT: endpoint,
                            cs.KEY_LABEL: inbound[0],
                            cs.KEY_QUALIFIED_NAME: _str(inbound[1]),
                            cs.KEY_PATH: _str(caller.get(cs.KEY_PATH)),
                            cs.KEY_URL: url,
                        }
                        if not direct:
                            row[cs.KEY_DIRECTION] = inbound[2]
                        key = tuple(str(row[k]) for k in sorted(row))
                        if key not in seen:
                            seen.add(key)
                            rows.append(row)
        return rows

    def _delta_callers_into(
        self,
        prefix: str,
        target: _NodeId,
        longer_project_prefixes: set[str],
        seen: set[tuple[str, str, str]],
        rows: list[ResultRow],
    ) -> None:
        for edge in self._in.get(target, ()):
            fl, fv, rel, _tl, tv, _site = edge
            caller = self.nodes.get((fl, fv))
            via = self.edge_props.get(edge, {}).get(cs.KEY_VIA)
            if (
                rel not in self._DELTA_SITE_RELS
                or caller is None
                or not _str(fv).startswith(prefix)
                or _shadowed_by_longer_owner(_str(fv), longer_project_prefixes)
                or (_str(fv), _str(tv), _str(via)) in seen
            ):
                continue
            seen.add((_str(fv), _str(tv), _str(via)))
            row = self._delta_node_row(fl, caller)
            row[cs.KEY_TO_QN] = _result(tv)
            row[cs.KEY_VIA] = _result(via)
            rows.append(row)

    def _fixture_rows(self, query: str, params: PropertyDict) -> list[ResultRow]:
        """The three reads behind `fixture_waiters.py`."""
        prefix = _str(params.get(cs.KEY_PROJECT_PREFIX))
        if query == cs.CYPHER_PYTEST_FUNCTIONS:
            return [
                {
                    cs.KEY_QUALIFIED_NAME: _result(qn),
                    cs.KEY_NAME: _result(props.get(cs.KEY_NAME)),
                    cs.KEY_PATH: _result(props.get(cs.KEY_PATH)),
                    cs.KEY_DECORATORS: _result(props.get(cs.KEY_DECORATORS)),
                }
                for (label, qn), props in self.nodes.items()
                if label in (cs.NodeLabel.FUNCTION.value, cs.NodeLabel.METHOD.value)
                and _str(qn).startswith(prefix)
                and _str(props.get(cs.KEY_PATH)).endswith(cs.EXT_PY)
                and (
                    _str(props.get(cs.KEY_NAME)).startswith(cs.PYTEST_TEST_PREFIX)
                    or cs.PYTEST_AUTOUSE in str(props.get(cs.KEY_DECORATORS) or "")
                )
            ]
        requests = query == cs.CYPHER_FIXTURE_REQUESTS
        wanted = (
            cs.RelationshipType.CALLS.value
            if requests
            else cs.RelationshipType.IMPORTS.value
        )
        paths = params.get(cs.CYPHER_PARAM_PATHS)
        rows: list[ResultRow] = []
        for edge in self.keyed_edges:
            source = self.nodes.get((edge[0], edge[1]), {})
            target = self.nodes.get((edge[3], edge[4]), {})
            props = self.edge_props.get(edge, {})
            if edge[2] != wanted or not _str(edge[1]).startswith(prefix):
                continue
            if requests and props.get(cs.KEY_VIA) != cs.PYTEST_INJECTION:
                continue
            if not requests and (
                not _str(source.get(cs.KEY_PATH)).endswith(cs.PYTEST_CONFTEST)
                or not isinstance(paths, list)
                or target.get(cs.KEY_PATH) not in paths
            ):
                continue
            rows.append(
                {
                    cs.KEY_CALLER_QN: _result(edge[1]),
                    cs.KEY_CALLER_PATH: _result(source.get(cs.KEY_PATH)),
                    cs.KEY_REQUESTED_AS: _result(props.get(cs.KEY_REQUESTED_AS)),
                    cs.KEY_TARGET_QN: _result(edge[4]),
                    cs.KEY_TARGET_PATH: _result(target.get(cs.KEY_PATH)),
                }
            )
        return rows

    def _delta_module_imports(
        self, prefix: str, longer_project_prefixes: set[str]
    ) -> list[ResultRow]:
        module = cs.NodeLabel.MODULE.value
        rows: list[ResultRow] = []
        for node_id, props in self.nodes.items():
            label, uid = node_id
            source_qn = _str(uid)
            if (
                label != module
                or not source_qn.startswith(prefix)
                or _shadowed_by_longer_owner(source_qn, longer_project_prefixes)
            ):
                continue
            for edge in self._out.get(node_id, ()):
                _fl, fv, rel, tl, tv, _site = edge
                if (
                    rel == cs.RelationshipType.IMPORTS.value
                    and tl == module
                    and _str(tv).startswith(prefix)
                    and not _shadowed_by_longer_owner(_str(tv), longer_project_prefixes)
                ):
                    rows.append(
                        {
                            cs.KEY_FROM_QN: _result(fv),
                            cs.KEY_FROM_PATH: _result(props.get(cs.KEY_PATH)),
                            cs.KEY_TO_QN: _result(tv),
                            cs.KEY_TO_PATH: _result(
                                self.nodes.get((tl, tv), {}).get(cs.KEY_PATH)
                            ),
                            cs.KEY_IMPORTED_NAME: _result(
                                self.props_for(edge).get(cs.KEY_IMPORTED_NAME)
                            ),
                            cs.KEY_IMPORT_SCOPE: _result(
                                self.props_for(edge).get(cs.KEY_IMPORT_SCOPE)
                            ),
                        }
                    )
        return rows

    def _delta_named_imports(
        self, prefix: str, paths: set[str], longer_project_prefixes: set[str]
    ) -> list[ResultRow]:
        # One row per IMPORTS edge that binds a name, from a project module,
        # whose importer or target sits at one of `paths` -- the target of
        # any label, as the real query leaves it unconstrained.
        module = cs.NodeLabel.MODULE.value
        rows: list[ResultRow] = []
        for node_id, props in self.nodes.items():
            label, uid = node_id
            source_qn = _str(uid)
            if (
                label != module
                or not source_qn.startswith(prefix)
                or _shadowed_by_longer_owner(source_qn, longer_project_prefixes)
            ):
                continue
            from_path = _str(props.get(cs.KEY_PATH))
            for edge in self._out.get(node_id, ()):
                _fl, fv, rel, tl, tv, _site = edge
                edge_props = self.edge_props.get(edge, {})
                imported_name = edge_props.get(cs.KEY_IMPORTED_NAME)
                if rel != cs.RelationshipType.IMPORTS.value or imported_name is None:
                    continue
                if from_path not in paths and self._delta_path_of(tl, tv) not in paths:
                    continue
                rows.append(
                    {
                        cs.KEY_FROM_QN: _result(fv),
                        cs.KEY_FROM_PATH: _result(from_path),
                        cs.KEY_TO_QN: _result(tv),
                        cs.KEY_TO_PATH: _result(self._delta_path_of(tl, tv)),
                        cs.KEY_IMPORTED_NAME: _result(imported_name),
                        cs.KEY_ALIAS: _result(edge_props.get(cs.KEY_ALIAS)),
                        cs.KEY_LINE: _result(edge_props.get(cs.KEY_LINE)),
                        cs.KEY_COL: _result(edge_props.get(cs.KEY_COL)),
                    }
                )
        return rows

    def _delta_module_importers(
        self, prefix: str, paths: set[str], longer_project_prefixes: set[str]
    ) -> list[ResultRow]:
        # One row per IMPORTS edge between project modules whose target sits
        # at one of `paths`, whatever name it binds (issue #3266).
        module = cs.NodeLabel.MODULE.value
        rows: list[ResultRow] = []
        for node_id, props in self.nodes.items():
            label, uid = node_id
            source_qn = _str(uid)
            if (
                label != module
                or not source_qn.startswith(prefix)
                or _shadowed_by_longer_owner(source_qn, longer_project_prefixes)
            ):
                continue
            for edge in self._out.get(node_id, ()):
                _fl, fv, rel, tl, tv, _site = edge
                if (
                    rel != cs.RelationshipType.IMPORTS.value
                    or tl != module
                    or not _str(tv).startswith(prefix)
                    or _shadowed_by_longer_owner(_str(tv), longer_project_prefixes)
                    or self._delta_path_of(tl, tv) not in paths
                ):
                    continue
                edge_props = self.edge_props.get(edge, {})
                rows.append(
                    {
                        cs.KEY_FROM_QN: _result(fv),
                        cs.KEY_FROM_PATH: _result(props.get(cs.KEY_PATH)),
                        cs.KEY_TO_QN: _result(tv),
                        cs.KEY_TO_PATH: _result(self._delta_path_of(tl, tv)),
                        cs.KEY_IMPORTED_NAME: _result(
                            edge_props.get(cs.KEY_IMPORTED_NAME)
                        ),
                        cs.KEY_ALIAS: _result(edge_props.get(cs.KEY_ALIAS)),
                        cs.KEY_LINE: _result(edge_props.get(cs.KEY_LINE)),
                        cs.KEY_COL: _result(edge_props.get(cs.KEY_COL)),
                    }
                )
        return rows

    # --- deterministic graph queries the edit operations issue (#1523) -------

    _GRAPH_DEFINITION_KEYS = (
        cs.KEY_QUALIFIED_NAME,
        cs.KEY_NAME,
        cs.KEY_PATH,
        cs.KEY_START_LINE,
        cs.KEY_END_LINE,
        cs.KEY_START_COL,
        cs.KEY_DOCSTRING,
        cs.KEY_NAME_START_LINE,
        cs.KEY_NAME_START_COL,
        # Where a decorated definition's source opens, as the real query
        # returns it: `definition` reads its start from it.
        cs.KEY_DECORATED_START_LINE,
    )
    _GRAPH_SITE_KEYS = (
        cs.KEY_LINE,
        cs.KEY_COL,
        cs.KEY_END_LINE,
        cs.KEY_END_COL,
        cs.KEY_ARG_COUNT,
        cs.KEY_KWARG_NAMES,
        cs.KEY_RESOLUTION,
        cs.KEY_VIA,
        cs.KEY_REQUESTED_AS,
        cs.KEY_CANDIDATES,
        cs.KEY_HEURISTIC_KIND,
    )
    # A reference read also names the parameter a callback is invoked
    # through (issue #2459).
    _GRAPH_REFERENCE_KEYS = (*_GRAPH_SITE_KEYS, cs.KEY_VIA_PARAM)
    # A Go override matched by name and arity says so (issue #2483).
    _GRAPH_OVERRIDE_KEYS = (cs.KEY_RESOLUTION,)
    _GRAPH_IMPORT_KEYS = (
        cs.KEY_LINE,
        cs.KEY_COL,
        cs.KEY_END_LINE,
        cs.KEY_END_COL,
        cs.KEY_ALIAS,
        cs.KEY_IMPORTED_NAME,
    )

    def _graph_node_ids(self, qn: str) -> list[_NodeId]:
        return [
            (label, uid)
            for (label, uid) in self.nodes
            if uid == qn and label not in (_FILE_LABEL, _FOLDER_LABEL)
        ]

    def _in_project(self, node: _NodeId, prefix: str) -> bool:
        """`node.qualified_name STARTS WITH $project_prefix`, as every graph
        read filters the far endpoint. A File or Folder has no qualified
        name, so it never matches; an ExternalModule's does not carry the
        prefix. Without this the emulator returned rows production drops
        (issue #1604)."""
        label, uid = node
        return (
            node in self.nodes
            and label not in (_FILE_LABEL, _FOLDER_LABEL)
            and _str(uid).startswith(prefix)
        )

    def _graph_edge_row(
        self, edge: _EdgeKey, keys: tuple[str, ...], node: _NodeId
    ) -> ResultRow:
        label, uid = node
        props = self.nodes.get(node, {})
        edge_props = self.edge_props.get(edge, {})
        row: ResultRow = {
            cs.KEY_LABEL: label,
            cs.KEY_QUALIFIED_NAME: _result(uid),
            cs.KEY_PATH: _result(edge_props.get(cs.KEY_PATH) or props.get(cs.KEY_PATH)),
            cs.KEY_REL_TYPE: edge[2],
        }
        for key in keys:
            row[key] = _result(edge_props.get(key))
        return row

    def _graph_call_row(self, edge: _EdgeKey, node: _NodeId) -> ResultRow:
        """A CALLS site as both call reads return it: `node` is the endpoint
        the row names, but `path` is always the caller's file, where the
        site is, and `callee_path` the callee's (issue #2460)."""
        row = self._graph_edge_row(edge, self._GRAPH_SITE_KEYS, node)
        caller = self.nodes.get((edge[0], edge[1]), {})
        callee = self.nodes.get((edge[3], edge[4]), {})
        row[cs.KEY_PATH] = _result(caller.get(cs.KEY_PATH))
        row[cs.KEY_CALLEE_PATH] = _result(callee.get(cs.KEY_PATH))
        return row

    def _graph_level_call_rows(
        self, query: str, params: PropertyDict
    ) -> list[ResultRow]:
        """One level of the callers / callees walk past its start: the CALLS
        sites of every frontier node in `$qns`, each row naming the node it
        hangs off. The frontier is matched under the definition labels alone,
        as production looks it up through their indexes (issue #2597)."""
        prefix = _str(params.get(cs.KEY_PROJECT_PREFIX))
        qns = params.get(cs.KEY_QNS)
        callers = query == cq.CYPHER_GRAPH_CALLERS_OF
        through_key = cs.KEY_TO_QN if callers else cs.KEY_FROM_QN
        calls = cs.RelationshipType.CALLS.value
        rows: list[ResultRow] = []
        for qn in qns if isinstance(qns, list) else []:
            for node in self._graph_node_ids(_str(qn)):
                if node[0] not in self._GRAPH_RESOLVE_LABELS:
                    continue
                edges = self._in.get(node, ()) if callers else self._out.get(node, ())
                for edge in edges:
                    other = (edge[0], edge[1]) if callers else (edge[3], edge[4])
                    if edge[2] != calls or not self._in_project(other, prefix):
                        continue
                    row = self._graph_call_row(edge, other)
                    row[through_key] = _result(node[1])
                    rows.append(row)
        return rows

    def _graph_importer_rows(self, params: PropertyDict) -> list[ResultRow]:
        """One hop of an importer walk: the IMPORTS edges from a project
        Module into a Module in `$qns`, each row naming that one as `to_qn`
        (the re-export walk, #2573; the C/C++ includer walk, #3802)."""
        prefix = _str(params.get(cs.KEY_PROJECT_PREFIX))
        qns = params.get(cs.KEY_QNS)
        imports = cs.RelationshipType.IMPORTS.value
        rows: list[ResultRow] = []
        for qn in qns if isinstance(qns, list) else []:
            for edge in self._in.get((_MODULE_LABEL, _str(qn)), ()):
                source = (edge[0], edge[1])
                if (
                    edge[2] != imports
                    or source[0] != _MODULE_LABEL
                    or not self._in_project(source, prefix)
                ):
                    continue
                row = self._graph_edge_row(edge, self._GRAPH_IMPORT_KEYS, source)
                row[cs.KEY_TO_QN] = _result(qn)
                rows.append(row)
        return rows

    def _project_root_rows(self, params: PropertyDict) -> list[ResultRow]:
        """The Project node's stored root, as `source_root_for` reads it."""
        name = _str(params.get(cs.KEY_PROJECT_NAME))
        props = self.nodes.get((cs.NodeLabel.PROJECT.value, name))
        if props is None:
            return []
        return [{cs.KEY_ROOT_PATH: _result(props.get(cs.KEY_ROOT_PATH))}]

    def _claim_project_root(self, params: PropertyDict) -> list[ResultRow]:
        """The MERGE's ON CREATE: only a name nobody holds takes this root."""
        name = _str(params.get(cs.KEY_PROJECT_NAME))
        key = (cs.NodeLabel.PROJECT.value, name)
        created = key not in self.nodes
        if created:
            self.nodes[key] = {
                cs.KEY_NAME: name,
                cs.KEY_ROOT_PATH: params.get(cs.KEY_ROOT_PATH),
            }
        return [
            {**row, cs.KEY_CREATED: created} for row in self._project_root_rows(params)
        ]

    def _mark_claimed_project(self, params: PropertyDict) -> list[ResultRow]:
        # Its marker is not kept (see CYPHER_PROJECT_IS_INCOMPLETE below):
        # only whether the claim still holds, and the root it holds.
        rows = self._claim_project_root(params)
        roots = params.get(cs.KEY_ROOT_PATHS)
        held = [row.get(cs.KEY_ROOT_PATH) for row in rows]
        if not isinstance(roots, list) or not set(held) & set(roots):
            return []
        return [{cs.KEY_ROOT_PATH: root} for root in held]

    def _release_project_claim(self, params: PropertyDict) -> None:
        # Never holds an incomplete-run marker (see CYPHER_PROJECT_IS_INCOMPLETE
        # below), so only the root and the Project's edges decide.
        key = (cs.NodeLabel.PROJECT.value, _str(params.get(cs.KEY_PROJECT_NAME)))
        props = self.nodes.get(key)
        if props is None or props.get(cs.KEY_ROOT_PATH) != params.get(cs.KEY_ROOT_PATH):
            return
        if self._out.get(key) or self._in.get(key):
            return
        del self.nodes[key]

    _GRAPH_RESOLVE_LABELS = frozenset(
        {
            cs.NodeLabel.FUNCTION.value,
            cs.NodeLabel.METHOD.value,
            cs.NodeLabel.CLASS.value,
            cs.NodeLabel.INTERFACE.value,
            cs.NodeLabel.ENUM.value,
            cs.NodeLabel.TYPE.value,
            cs.NodeLabel.UNION.value,
            cs.NodeLabel.MODULE.value,
        }
    )

    def _graph_callback_rows(self, params: PropertyDict) -> list[ResultRow]:
        """The CALLS into `$qn` that run it through a parameter (#2459)."""
        prefix = _str(params.get(cs.KEY_PROJECT_PREFIX))
        rows: list[ResultRow] = []
        for target in self._graph_node_ids(_str(params.get(cs.KEY_QN))):
            for edge in self._in.get(target, ()):
                props = self.edge_props.get(edge, {})
                if (
                    edge[2] != cs.RelationshipType.CALLS.value
                    or props.get(cs.KEY_VIA_PARAM) is None
                    or not self._in_project((edge[0], edge[1]), prefix)
                ):
                    continue
                rows.append(
                    {
                        cs.KEY_QUALIFIED_NAME: _result(edge[1]),
                        cs.KEY_LINE: _result(props.get(cs.KEY_LINE)),
                        cs.KEY_COL: _result(props.get(cs.KEY_COL)),
                        cs.KEY_VIA_PARAM: _result(props.get(cs.KEY_VIA_PARAM)),
                    }
                )
        return rows

    def _graph_resolve_rows(self, query: str, params: PropertyDict) -> list[ResultRow]:
        prefix = _str(params.get(cs.KEY_PROJECT_PREFIX))
        rows: list[ResultRow] = []
        for (label, uid), props in self.nodes.items():
            qn = _str(uid)
            if label not in self._GRAPH_RESOLVE_LABELS or not qn.startswith(prefix):
                continue
            if query == cq.CYPHER_GRAPH_RESOLVE_NAME:
                wanted = (
                    qn == _str(params.get(cs.KEY_QN))
                    or qn.endswith(_str(params.get(cs.KEY_SUFFIX)))
                    or props.get(cs.KEY_NAME) == params.get(cs.KEY_NAME)
                )
            else:
                start = props.get(cs.KEY_START_LINE)
                end = props.get(cs.KEY_END_LINE)
                line = params.get(cs.KEY_LINE)
                wanted = (
                    props.get(cs.KEY_PATH) == params.get(cs.KEY_PATH)
                    and isinstance(start, int)
                    and isinstance(end, int)
                    and isinstance(line, int)
                    and start <= line <= end
                )
            if wanted:
                rows.append(
                    {
                        cs.KEY_LABEL: label,
                        cs.KEY_QUALIFIED_NAME: _result(uid),
                        cs.KEY_PATH: _result(props.get(cs.KEY_PATH)),
                        cs.KEY_START_LINE: _result(props.get(cs.KEY_START_LINE)),
                        cs.KEY_END_LINE: _result(props.get(cs.KEY_END_LINE)),
                    }
                )
        return rows

    def _same_named_csharp_type_rows(self, params: PropertyDict) -> list[ResultRow]:
        prefix = _str(params.get(cs.KEY_PROJECT_PREFIX))
        return [
            {
                cs.KEY_LABEL: label,
                cs.KEY_QUALIFIED_NAME: _result(uid),
                cs.KEY_PATH: _result(props.get(cs.KEY_PATH)),
                cs.KEY_MODIFIERS: _result(props.get(cs.KEY_MODIFIERS)),
                cs.KEY_GENERIC_ARITY: _int(props.get(cs.KEY_GENERIC_ARITY)),
            }
            for (label, uid), props in self.nodes.items()
            if label in cs.CSHARP_PARTIAL_TYPE_LABELS
            and _str(uid).startswith(prefix)
            and props.get(cs.KEY_NAME) == params.get(cs.KEY_NAME)
        ]

    def _go_implementers_unknown_rows(self, params: PropertyDict) -> list[ResultRow]:
        # Interfaces marked `implementers_unknown` (#3360) that declare a
        # method `$name`, once each.
        prefix = _str(params.get(cs.KEY_PROJECT_PREFIX))
        interface = cs.NodeLabel.INTERFACE.value
        rows: dict[str, ResultRow] = {}
        for (label, uid), props in self.nodes.items():
            if (
                label != interface
                or not _str(uid).startswith(prefix)
                or not props.get(cs.KEY_IMPLEMENTERS_UNKNOWN)
            ):
                continue
            if any(
                edge[2] == cs.RelationshipType.DEFINES_METHOD.value
                and edge[3] == cs.NodeLabel.METHOD.value
                and self.nodes.get((edge[3], edge[4]), {}).get(cs.KEY_NAME)
                == params.get(cs.KEY_NAME)
                for edge in self._out.get((label, uid), ())
            ):
                rows[_str(uid)] = {
                    cs.KEY_QUALIFIED_NAME: _result(uid),
                    cs.KEY_PATH: _result(props.get(cs.KEY_PATH)),
                    cs.KEY_IMPLEMENTERS_UNKNOWN: _result(
                        props.get(cs.KEY_IMPLEMENTERS_UNKNOWN)
                    ),
                }
        return [rows[qn] for qn in sorted(rows)]

    def _rename_supertype_rows(self, params: PropertyDict) -> list[ResultRow]:
        prefix = _str(params.get(cs.KEY_PROJECT_PREFIX))
        wanted = params.get(cs.KEY_QNS)
        qns = {_str(q) for q in wanted} if isinstance(wanted, list) else set()
        rows: dict[tuple[str, str], ResultRow] = {}
        for (label, uid), edges in self._out.items():
            source = _str(self.nodes.get((label, uid), {}).get(cs.KEY_QUALIFIED_NAME))
            if source not in qns or not source.startswith(prefix):
                continue
            for edge in edges:
                if edge[2] not in (
                    cs.RelationshipType.INHERITS.value,
                    cs.RelationshipType.IMPLEMENTS.value,
                ):
                    continue
                target = _str(
                    self.nodes.get((edge[3], edge[4]), {}).get(
                        cs.KEY_QUALIFIED_NAME, edge[4]
                    )
                )
                rows[(source, target)] = {
                    cs.KEY_QUALIFIED_NAME: source,
                    cs.RENAME_FACT_SUPERTYPE: target,
                    cs.KEY_LABELS: list[ResultScalar]([str(edge[3])]),
                }
        return [rows[key] for key in sorted(rows)]

    def _rename_subtype_rows(self, params: PropertyDict) -> list[ResultRow]:
        prefix = _str(params.get(cs.KEY_PROJECT_PREFIX))
        wanted = params.get(cs.KEY_QNS)
        qns = {_str(q) for q in wanted} if isinstance(wanted, list) else set()
        sources: set[str] = set()
        for (label, uid), edges in self._out.items():
            source = _str(self.nodes.get((label, uid), {}).get(cs.KEY_QUALIFIED_NAME))
            if not source.startswith(prefix):
                continue
            for edge in edges:
                if edge[2] not in (
                    cs.RelationshipType.INHERITS.value,
                    cs.RelationshipType.IMPLEMENTS.value,
                ):
                    continue
                target = _str(
                    self.nodes.get((edge[3], edge[4]), {}).get(
                        cs.KEY_QUALIFIED_NAME, edge[4]
                    )
                )
                if target in qns:
                    sources.add(source)
        return [{cs.KEY_QUALIFIED_NAME: source} for source in sorted(sources)]

    def _project_rows(self) -> list[ResultRow]:
        return [
            {
                cs.KEY_NAME: _result(props.get(cs.KEY_NAME)),
                cs.KEY_ROOT_PATH: _result(props.get(cs.KEY_ROOT_PATH)),
            }
            for (label, _uid), props in self.nodes.items()
            if label == cs.NodeLabel.PROJECT.value
        ]

    def _project_sync_rows(self) -> list[ResultRow]:
        return sorted(
            (
                {
                    cs.KEY_NAME: _result(props.get(cs.KEY_NAME)),
                    cs.KEY_LAST_SYNCED_AT: _result(props.get(cs.KEY_LAST_SYNCED_AT)),
                    cs.KEY_CALL_PASS_FAILURES: _result(
                        props.get(cs.KEY_CALL_PASS_FAILURES)
                    ),
                }
                for (label, _uid), props in self.nodes.items()
                if label == cs.NodeLabel.PROJECT.value
            ),
            key=lambda row: str(row[cs.KEY_NAME]),
        )

    def _graph_rows(self, query: str, params: PropertyDict) -> list[ResultRow]:
        qn = _str(params.get(cs.KEY_QN))
        prefix = _str(params.get(cs.KEY_PROJECT_PREFIX))
        targets = self._graph_node_ids(qn)
        if query in (cq.CYPHER_GRAPH_RESOLVE_NAME, cq.CYPHER_GRAPH_RESOLVE_LOCATION):
            return self._graph_resolve_rows(query, params)
        if query in (cq.CYPHER_GRAPH_CALLERS_OF, cq.CYPHER_GRAPH_CALLEES_OF):
            return self._graph_level_call_rows(query, params)
        if query == cq.CYPHER_GRAPH_CALLEES:
            rows: list[ResultRow] = []
            for source in targets:
                for edge in self._out.get(source, ()):
                    callee = (edge[3], edge[4])
                    if edge[2] == cs.RelationshipType.CALLS.value and self._in_project(
                        callee, prefix
                    ):
                        rows.append(self._graph_call_row(edge, callee))
            return rows
        if query == cq.CYPHER_GRAPH_DEFINITION:
            # Label order first, as the real query's tiebreak: a TS type and
            # a value share one qualified name (issue #2520).
            for label, uid in sorted(targets):
                props = self.nodes[(label, uid)]
                row: ResultRow = {cs.KEY_LABEL: label}
                for key in self._GRAPH_DEFINITION_KEYS:
                    row[key] = _result(props.get(key))
                return [row]
            return []
        if query == cq.CYPHER_RENAME_OVERRIDE_FACTS:
            for target in targets:
                props = self.nodes[target]
                row = {
                    key: _result(props.get(key))
                    for key in (
                        cs.KEY_QUALIFIED_NAME,
                        cs.KEY_NAME,
                        cs.KEY_PATH,
                        cs.KEY_OVERRIDES_EXTERNAL,
                        cs.KEY_DECORATORS,
                        cs.KEY_MODIFIERS,
                    )
                }
                row[cs.KEY_LABEL] = target[0]
                row[cs.RENAME_FACT_BASES] = sum(
                    edge[2] == cs.RelationshipType.OVERRIDES.value
                    for edge in self._out.get(target, ())
                )
                owners = [
                    (edge[0], edge[1])
                    for edge in self._in.get(target, ())
                    if edge[2] == cs.RelationshipType.DEFINES_METHOD.value
                ]
                row[cs.RENAME_FACT_OUTSIDE_SUPERTYPES] = list[ResultScalar](
                    sorted(
                        {
                            str(edge[4])
                            for owner in owners
                            for edge in self._out.get(owner, ())
                            if edge[2]
                            in (
                                cs.RelationshipType.INHERITS.value,
                                cs.RelationshipType.IMPLEMENTS.value,
                            )
                            and (
                                edge[3] == cs.NodeLabel.EXTERNAL_MODULE.value
                                or not self._in_project((edge[3], edge[4]), prefix)
                            )
                        }
                    )
                )
                row[cs.RENAME_FACT_OWNER] = (
                    _result(self.nodes[min(owners)].get(cs.KEY_QUALIFIED_NAME))
                    if owners
                    else None
                )
                return [row]
            return []
        rows: list[ResultRow] = []
        if query in (
            cq.CYPHER_GRAPH_CALLERS,
            cq.CYPHER_GRAPH_REFERENCES,
            cq.CYPHER_GRAPH_TYPE_EDGES,
        ):
            wanted = {
                cq.CYPHER_GRAPH_CALLERS: {cs.RelationshipType.CALLS.value},
                cq.CYPHER_GRAPH_REFERENCES: {
                    cs.RelationshipType.REFERENCES.value,
                    cs.RelationshipType.INSTANTIATES.value,
                },
                cq.CYPHER_GRAPH_TYPE_EDGES: {
                    cs.RelationshipType.INHERITS.value,
                    cs.RelationshipType.IMPLEMENTS.value,
                    cs.RelationshipType.ACCEPTS.value,
                    cs.RelationshipType.RETURNS.value,
                },
            }[query]
            if query != cq.CYPHER_GRAPH_CALLERS and cs.KEY_LABEL in params:
                # The label-scoped reads keep only the renamed node's own
                # edges, as the real queries do (issue #2520).
                label = _str(params.get(cs.KEY_LABEL))
                targets = [target for target in targets if target[0] == label]
            for target in targets:
                for edge in self._in.get(target, ()):
                    source = (edge[0], edge[1])
                    if not (edge[2] in wanted and self._in_project(source, prefix)):
                        continue
                    if query == cq.CYPHER_GRAPH_CALLERS:
                        rows.append(self._graph_call_row(edge, source))
                    elif query == cq.CYPHER_GRAPH_REFERENCES:
                        rows.append(
                            self._graph_edge_row(
                                edge, self._GRAPH_REFERENCE_KEYS, source
                            )
                        )
                    else:
                        rows.append(
                            self._graph_edge_row(edge, self._GRAPH_SITE_KEYS, source)
                        )
        elif query == cq.CYPHER_GRAPH_IMPLEMENTORS:
            heritage = {
                cs.RelationshipType.INHERITS.value,
                cs.RelationshipType.IMPLEMENTS.value,
            }
            for target in targets:
                for edge in self._in.get(target, ()):
                    source = (edge[0], edge[1])
                    if edge[2] in heritage and self._in_project(source, prefix):
                        rows.append(self._graph_edge_row(edge, (), source))
        elif query == cq.CYPHER_GRAPH_OVERRIDES:
            overrides = cs.RelationshipType.OVERRIDES.value
            for target in targets:
                for edge in self._in.get(target, ()):
                    if edge[2] == overrides and self._in_project(
                        (edge[0], edge[1]), prefix
                    ):
                        rows.append(
                            self._graph_edge_row(
                                edge, self._GRAPH_OVERRIDE_KEYS, (edge[0], edge[1])
                            )
                        )
                for edge in self._out.get(target, ()):
                    if edge[2] == overrides and self._in_project(
                        (edge[3], edge[4]), prefix
                    ):
                        rows.append(
                            self._graph_edge_row(
                                edge, self._GRAPH_OVERRIDE_KEYS, (edge[3], edge[4])
                            )
                        )
        elif query == cq.CYPHER_GRAPH_IMPORTERS:
            for target in targets:
                for edge in self._in.get(target, ()):
                    source = (edge[0], edge[1])
                    if edge[
                        2
                    ] == cs.RelationshipType.IMPORTS.value and self._in_project(
                        source, prefix
                    ):
                        rows.append(
                            self._graph_edge_row(edge, self._GRAPH_IMPORT_KEYS, source)
                        )
        elif query == cq.CYPHER_GRAPH_IMPORTS_OF:
            for source in targets:
                for edge in self._out.get(source, ()):
                    if edge[2] != cs.RelationshipType.IMPORTS.value:
                        continue
                    row = self._graph_edge_row(
                        edge, self._GRAPH_IMPORT_KEYS, (edge[3], edge[4])
                    )
                    row[cs.KEY_TO_QN] = _result(edge[4])
                    rows.append(row)
        return rows

    # --- context slice reads (issue #1536) -----------------------------------

    def _context_rows(self, query: str, params: PropertyDict) -> list[ResultRow]:
        prefix = _str(params.get(cs.KEY_PROJECT_PREFIX))
        qn = _str(params.get(cs.KEY_QN))
        rows: list[ResultRow] = []
        if query == cq.CYPHER_CONTEXT_HOTNESS:
            for target in self._graph_node_ids(qn):
                for edge in self._in.get(target, ()):
                    if edge[2] != cs.RelationshipType.CALLS.value:
                        continue
                    count = self.edge_props.get(edge, {}).get(cs.TRACE_PROP_CALL_COUNT)
                    if isinstance(count, int) and _str(edge[1]).startswith(prefix):
                        rows.append(
                            {
                                cs.KEY_QUALIFIED_NAME: _result(edge[1]),
                                cs.TRACE_PROP_CALL_COUNT: count,
                            }
                        )
            return rows
        if query == cq.CYPHER_CONTEXT_TYPES:
            wanted = {
                cs.RelationshipType.RETURNS.value,
                cs.RelationshipType.ACCEPTS.value,
            }
            seen: set[tuple[str, str]] = set()
            for source in self._graph_node_ids(qn):
                for edge in self._out.get(source, ()):
                    target = (edge[3], edge[4])
                    if edge[2] not in wanted or not self._in_project(target, prefix):
                        continue
                    if (edge[2], _str(edge[4])) in seen:
                        continue
                    seen.add((edge[2], _str(edge[4])))
                    props = self.nodes[target]
                    rows.append(
                        {
                            cs.KEY_REL_TYPE: edge[2],
                            cs.KEY_QUALIFIED_NAME: _result(edge[4]),
                            cs.KEY_PATH: _result(props.get(cs.KEY_PATH)),
                            cs.KEY_START_LINE: _result(props.get(cs.KEY_START_LINE)),
                            cs.KEY_END_LINE: _result(props.get(cs.KEY_END_LINE)),
                        }
                    )
            return rows
        if query == cq.CYPHER_CONTEXT_LEXICAL_CANDIDATES:
            for (label, node_qn), props in self.nodes.items():
                if label not in _DEFINITION_LABELS:
                    continue
                if not _str(node_qn).startswith(prefix):
                    continue
                rows.append(
                    {
                        cs.KEY_LABEL: label,
                        cs.KEY_QUALIFIED_NAME: _result(node_qn),
                        cs.KEY_NAME: _result(props.get(cs.KEY_NAME)),
                        cs.KEY_PATH: _result(props.get(cs.KEY_PATH)),
                        cs.KEY_DOCSTRING: _result(props.get(cs.KEY_DOCSTRING)),
                    }
                )
            return rows
        absolute = _str(params.get(cs.KEY_ABSOLUTE_PATH))
        module = cs.NodeLabel.MODULE.value
        for doc_id, edges in self._out.items():
            doc_label, doc_qn = doc_id
            if doc_label != module or not _str(doc_qn).startswith(prefix):
                continue
            if not self._document_links_to(doc_id, absolute):
                continue
            for e in edges:
                if e[2] != cs.RelationshipType.CONTAINS_SECTION.value:
                    continue
                section = self.nodes.get((e[3], e[4]), {})
                rows.append(
                    {
                        cs.KEY_FROM_QN: _result(doc_qn),
                        cs.KEY_QUALIFIED_NAME: _result(e[4]),
                        cs.KEY_NAME: _result(section.get(cs.KEY_NAME)),
                        cs.KEY_PATH: _result(section.get(cs.KEY_PATH)),
                        cs.KEY_START_LINE: _result(section.get(cs.KEY_START_LINE)),
                        cs.KEY_END_LINE: _result(section.get(cs.KEY_END_LINE)),
                    }
                )
        return rows

    def _delta_rows(self, query: str, params: PropertyDict) -> list[ResultRow]:
        prefix = _str(params.get(cs.KEY_PROJECT_PREFIX))
        raw_longer = params.get(cs.KEY_LONGER_PROJECT_PREFIXES)
        longer_project_prefixes = (
            {str(value) for value in raw_longer if isinstance(value, str)}
            if isinstance(raw_longer, list)
            else set()
        )
        raw_paths = params.get(cs.CYPHER_PARAM_PATHS)
        paths = set(raw_paths) if isinstance(raw_paths, list) else set()
        module = cs.NodeLabel.MODULE.value
        if query == cq.CYPHER_DELTA_HTTP_ROUTES:
            return [
                {
                    cs.KEY_HANDLER: _str(handler),
                    cs.KEY_ENDPOINT: _str(props.get(cs.KEY_NAME)),
                }
                for _, handler, rel, label, resource in self.edges
                if rel == cs.RelationshipType.EXPOSES
                and _str(handler).startswith(prefix)
                and (props := self.nodes.get((label, resource)))
                and props.get(cs.KEY_KIND) == "ENDPOINT"
            ]
        if query == cq.CYPHER_DELTA_CALLERS_OF:
            raw_qns = params.get(cs.KEY_QNS)
            return self._delta_callers_of(
                prefix,
                {str(q) for q in raw_qns} if isinstance(raw_qns, list) else set(),
                longer_project_prefixes,
            )
        if query in (
            cq.CYPHER_DELTA_REMOTE_CALLERS_OF,
            cq.CYPHER_DELTA_REMOTE_DIRECT_CALLERS_OF,
        ):
            raw_qns = params.get(cs.KEY_QNS)
            return self._delta_remote_callers_of(
                prefix,
                {str(q) for q in raw_qns} if isinstance(raw_qns, list) else set(),
                direct=query == cq.CYPHER_DELTA_REMOTE_DIRECT_CALLERS_OF,
            )
        if query == cq.CYPHER_DELTA_RUST_MODULES:
            return [
                self._delta_node_row(label, props)
                for (label, _uid), props in self.nodes.items()
                if label == module
                and (
                    _str(props.get(cs.KEY_PATH)).endswith(cs.EXT_RS)
                    or _str(props.get(cs.KEY_PATH)).startswith(
                        cs.INLINE_MODULE_PATH_PREFIX
                    )
                )
                and _str(props.get(cs.KEY_QUALIFIED_NAME)).startswith(prefix)
                and not _shadowed_by_longer_owner(
                    _str(props.get(cs.KEY_QUALIFIED_NAME)), longer_project_prefixes
                )
            ]
        if query == cq.CYPHER_DELTA_RUST_TEST_FNS:
            return [
                self._delta_node_row(label, props)
                for (label, _uid), props in self.nodes.items()
                if label in (cs.NodeLabel.FUNCTION.value, cs.NodeLabel.METHOD.value)
                and props.get(cs.KEY_PATH) in paths
                and _str(props.get(cs.KEY_QUALIFIED_NAME)).startswith(prefix)
                and not _shadowed_by_longer_owner(
                    _str(props.get(cs.KEY_QUALIFIED_NAME)), longer_project_prefixes
                )
            ]
        if query == cq.CYPHER_DELTA_DEFINITIONS:
            return self._delta_definitions(prefix, paths, None, longer_project_prefixes)
        if query == cq.CYPHER_DELTA_DEFINITIONS_BY_QN:
            raw_qns = params.get(cs.KEY_QNS)
            wanted = {str(q) for q in raw_qns} if isinstance(raw_qns, list) else set()
            return self._delta_definitions(
                prefix, None, wanted, longer_project_prefixes
            )
        if query == cq.CYPHER_DELTA_SITES:
            return self._delta_sites(prefix, paths, longer_project_prefixes)
        if query == cq.CYPHER_DELTA_MODULE_IMPORTS:
            return self._delta_module_imports(prefix, longer_project_prefixes)
        if query == cq.CYPHER_DELTA_NAMED_IMPORTS:
            return self._delta_named_imports(prefix, paths, longer_project_prefixes)
        if query == cq.CYPHER_DELTA_MODULES:
            return [
                {
                    cs.KEY_QUALIFIED_NAME: _result(props.get(cs.KEY_QUALIFIED_NAME)),
                    cs.KEY_PATH: _result(props.get(cs.KEY_PATH)),
                }
                for (label, _uid), props in self.nodes.items()
                if label == module
                and props.get(cs.KEY_PATH) in paths
                and _str(props.get(cs.KEY_QUALIFIED_NAME)).startswith(prefix)
                and not _shadowed_by_longer_owner(
                    _str(props.get(cs.KEY_QUALIFIED_NAME)), longer_project_prefixes
                )
            ]
        if query == cq.CYPHER_DELTA_MODULE_IMPORTERS:
            return self._delta_module_importers(prefix, paths, longer_project_prefixes)
        if query == cq.CYPHER_DELTA_BASES:
            raw_qns = params.get(cs.KEY_QNS)
            return self._delta_bases(
                {str(q) for q in raw_qns} if isinstance(raw_qns, list) else set()
            )
        if query == cq.CYPHER_DEAD_CODE_RELS:
            return [
                {
                    cs.KEY_FROM_LABEL: _result(fl),
                    cs.KEY_FROM_QN: _result(fv),
                    cs.KEY_REL_TYPE: _result(rel),
                    cs.KEY_TO_LABEL: _result(tl),
                    cs.KEY_TO_QN: _result(tv),
                    cs.KEY_RESOLUTION: _result(props.get(cs.KEY_RESOLUTION)),
                    cs.KEY_CANDIDATES: _result(props.get(cs.KEY_CANDIDATES)),
                    cs.KEY_HEURISTIC_KIND: _result(props.get(cs.KEY_HEURISTIC_KIND)),
                }
                for edge in self.keyed_edges
                for fl, fv, rel, tl, tv, _ in (edge,)
                if _str(fv).startswith(prefix)
                for props in (self.edge_props.get(edge, {}),)
            ]
        # Both reports need generated module paths alongside the definitions,
        # including root `__init__.py`/`mod.rs` modules whose qualified_name
        # equals the bare project name.
        project_root = prefix.removesuffix(cs.SEPARATOR_DOT)
        return [
            self._delta_node_row(label, props)
            for (label, _uid), props in self.nodes.items()
            if (
                (
                    label not in self._DELTA_SKIPPED_LABELS
                    and _str(props.get(cs.KEY_QUALIFIED_NAME)).startswith(prefix)
                )
                or (
                    label == module
                    and props.get(cs.KEY_GENERATED)
                    and (
                        _str(props.get(cs.KEY_QUALIFIED_NAME)).startswith(prefix)
                        or _str(props.get(cs.KEY_QUALIFIED_NAME)) == project_root
                    )
                )
            )
            and not _shadowed_by_longer_owner(
                _str(props.get(cs.KEY_QUALIFIED_NAME)), longer_project_prefixes
            )
        ]

    def _is_topic(self, node: _NodeId) -> bool:
        return (
            node[0] == _RESOURCE_LABEL
            and self.nodes.get(node, {}).get(cs.KEY_KIND) == "TOPIC"
        )

    def _message_sites(self) -> list[ResultRow]:
        rows: list[ResultRow] = []
        for edge in self.keyed_edges:
            label, source, role, target, destination, _ = edge
            if role not in (
                cs.RelationshipType.PUBLISHES_TO,
                cs.RelationshipType.CONSUMES_FROM,
            ):
                continue
            if not self._is_topic((target, destination)):
                continue
            rows.append(
                {
                    **_result_props(self.props_for(edge)),
                    "topic": _text(self.nodes[target, destination].get(cs.KEY_NAME)),
                    "label": label,
                    "caller": _text(source),
                    "role": role,
                    "file": _text(self.nodes.get((label, source), {}).get(cs.KEY_PATH)),
                }
            )
        return rows

    def _clear_messages(self, query: str, params: PropertyDict) -> None:
        paths = params.get("paths")
        for edge in self.keyed_edges:
            label, source, role, target, destination, _ = edge
            src, dst = (label, source), (target, destination)
            props = self.edge_props.get(edge, {})
            if query == topic_linking._CLEAR_LINKS:
                remove = role == cs.RelationshipType.RESOLVES_TO and self._is_topic(src)
            elif query == topic_linking._STALE_DELIVERIES:
                remove = (
                    role == _FLOWS_TO
                    and self._is_topic(src)
                    and not any(
                        incoming[2] == cs.RelationshipType.CONSUMES_FROM
                        and incoming[1] == props.get(KEY_SCOPE)
                        and self.edge_props.get(incoming, {}).get("parameter")
                        is not None
                        for incoming in self._in.get(src, ())
                    )
                )
            else:
                remove = (
                    role
                    in (
                        cs.RelationshipType.PUBLISHES_TO,
                        cs.RelationshipType.CONSUMES_FROM,
                    )
                    and props.get(cs.KEY_PROJECT) == params.get(cs.KEY_PROJECT)
                    and (not isinstance(paths, list) or props.get(cs.KEY_PATH) in paths)
                )
            if remove:
                self.edge_props.pop(edge, None)
                self._out.get(src, set()).discard(edge)
                self._in.get(dst, set()).discard(edge)

    def reset_edges(self) -> None:
        self.edge_props = {}
        self._out = {}
        self._in = {}

    def flush_all(self) -> None:
        return None

    def fetch_all(
        self, query: str, params: PropertyDict | None = None
    ) -> list[ResultRow]:
        _require_bound_params(query, params)
        node = self._node_addressed_by(query, params or {}, cq.build_node_props_query)
        if node is not None:
            props = self.nodes.get(node)
            return [] if props is None else [{cs.KEY_PROPS: _result_props(props)}]
        match query:
            case cq.CYPHER_LIST_PROJECTS:
                return self._project_rows()
            case cq.CYPHER_TOPIC_BINDINGS:
                return [
                    {
                        "project": _text(uid),
                        "bindings": _result_props(props)["_topic_bindings"],
                    }
                    for (label, uid), props in self.nodes.items()
                    if label == cs.NodeLabel.PROJECT
                    and props.get("_topic_bindings") is not None
                ]
            case topic_linking._SITES | topic_queries._SITES:
                return self._message_sites()
            case topic_queries._BINDINGS:
                return [
                    {
                        "receiver": _text(self.nodes[src].get(cs.KEY_NAME)),
                        "source": _text(self.nodes[dst].get(cs.KEY_NAME)),
                    }
                    for src, dst in self._matched_edges(cs.RelationshipType.RESOLVES_TO)
                    if self._is_topic(src) and self._is_topic(dst)
                ]
            case source_symbols._SYMBOLS:
                prefix = _str(params.get(cs.KEY_PROJECT_PREFIX)) if params else ""
                project = _str(params.get(cs.KEY_PROJECT_NAME)) if params else ""
                return [
                    {"label": label, **_result_props(props)}
                    for (label, qn), props in self.nodes.items()
                    if label in source_symbols._LABELS
                    and (qn == project or _str(qn).startswith(prefix))
                ]
            case cq.CYPHER_DEPLOYMENT_PRESENT:
                for label, uid in self.nodes:
                    if label == cs.NodeLabel.ENVIRONMENT:
                        return [{cs.KEY_QUALIFIED_NAME: _text(uid)}]
                return []
            case cq.CYPHER_PROJECT_SYNC_TIMES:
                return self._project_sync_rows()
            case cs.CYPHER_ALL_FILE_PATHS:
                return self._path_rows(_FILE_LABEL)
            case cs.CYPHER_MODULE_RESOURCE_FLOWS:
                return self._module_resource_flow_rows(params or {})
            case cs.CYPHER_MODULE_RESOURCE_FLOWS_BY_PATH:
                return self._module_resource_flow_rows(params or {}, by_path=True)
            case cs.CYPHER_PROJECT_CAPTURED_RELATIONSHIPS:
                name = (params or {}).get(cs.KEY_PROJECT_NAME)
                props = self.nodes.get((cs.NodeLabel.PROJECT.value, name))
                if props is None:
                    return []
                return [
                    {
                        cs.KEY_CAPTURED_RELATIONSHIPS: _result(
                            props.get(cs.KEY_CAPTURED_RELATIONSHIPS)
                        )
                    }
                ]
            case (
                cq.CYPHER_DELTA_DEFINITIONS
                | cq.CYPHER_DELTA_DEFINITIONS_BY_QN
                | cq.CYPHER_DELTA_SITES
                | cq.CYPHER_DELTA_MODULE_IMPORTS
                | cq.CYPHER_DELTA_NAMED_IMPORTS
                | cq.CYPHER_DELTA_MODULES
                | cq.CYPHER_DELTA_MODULE_IMPORTERS
                | cq.CYPHER_DELTA_BASES
                | cq.CYPHER_DELTA_CALLERS_OF
                | cq.CYPHER_DELTA_HTTP_ROUTES
                | cq.CYPHER_DELTA_REMOTE_CALLERS_OF
                | cq.CYPHER_DELTA_REMOTE_DIRECT_CALLERS_OF
                | cq.CYPHER_DELTA_RUST_MODULES
                | cq.CYPHER_DELTA_RUST_TEST_FNS
                | cq.CYPHER_DUPLICATE_FINGERPRINTS
                | cq.CYPHER_DEAD_CODE_NODES
                | cq.CYPHER_DEAD_CODE_RELS
            ):
                return self._delta_rows(query, params or {})
            case cq.CYPHER_PROJECT_CAPTURE:
                name = _str((params or {}).get(cs.KEY_PROJECT_NAME))
                project = self.nodes.get((cs.NodeLabel.PROJECT.value, name))
                if project is None:
                    return []
                props = _result_props(project)
                return [
                    {
                        key: props.get(key)
                        for key in (
                            cs.KEY_ROOT_PATH,
                            cs.KEY_CAPTURED_RELATIONSHIPS,
                            cs.KEY_PYTHON_FRONTEND,
                        )
                    }
                ]
            case cq.CYPHER_PROJECT_ROOT_PATH:
                return self._project_root_rows(params or {})
            case cq.CYPHER_GRAPH_NODE_EXISTS:
                # Any node in any project: the unknown-target refusal asks
                # whether the name is in the graph at all (issue #3244).
                wanted = _str((params or {}).get(cs.KEY_QN))
                rows: list[ResultRow] = [
                    {cs.KEY_QUALIFIED_NAME: wanted}
                    for props in self.nodes.values()
                    if props.get(cs.KEY_QUALIFIED_NAME) == wanted
                ]
                return rows[:1]
            case cq.CYPHER_CLAIM_PROJECT_ROOT:
                return self._claim_project_root(params or {})
            case cq.CYPHER_MARK_CLAIMED_PROJECT_INCOMPLETE:
                return self._mark_claimed_project(params or {})
            case (
                cq.CYPHER_GRAPH_DEFINITION
                | cq.CYPHER_RENAME_OVERRIDE_FACTS
                | cq.CYPHER_GRAPH_CALLERS
                | cq.CYPHER_GRAPH_REFERENCES
                | cq.CYPHER_GRAPH_TYPE_EDGES
                | cq.CYPHER_GRAPH_IMPLEMENTORS
                | cq.CYPHER_GRAPH_OVERRIDES
                | cq.CYPHER_GRAPH_IMPORTERS
                | cq.CYPHER_GRAPH_IMPORTS_OF
                | cq.CYPHER_GRAPH_RESOLVE_NAME
                | cq.CYPHER_GRAPH_RESOLVE_LOCATION
                | cq.CYPHER_GRAPH_CALLEES
                | cq.CYPHER_GRAPH_CALLERS_OF
                | cq.CYPHER_GRAPH_CALLEES_OF
            ):
                return self._graph_rows(query, params or {})
            case cq.CYPHER_GRAPH_IMPORTERS_OF:
                return self._graph_importer_rows(params or {})
            case cs.CYPHER_SAME_NAMED_CSHARP_TYPES:
                return self._same_named_csharp_type_rows(params or {})
            case cq.CYPHER_GRAPH_GO_IMPLEMENTERS_UNKNOWN:
                return self._go_implementers_unknown_rows(params or {})
            case cq.CYPHER_RENAME_SUPERTYPES:
                return self._rename_supertype_rows(params or {})
            case cq.CYPHER_RENAME_SUBTYPES:
                return self._rename_subtype_rows(params or {})
            case (
                cq.CYPHER_CONTEXT_HOTNESS
                | cq.CYPHER_CONTEXT_TYPES
                | cq.CYPHER_CONTEXT_DOC_SECTIONS
                | cq.CYPHER_CONTEXT_LEXICAL_CANDIDATES
            ):
                return self._context_rows(query, params or {})
            case cs.CYPHER_ALL_FOLDER_PATHS:
                return self._path_rows(_FOLDER_LABEL)
            case cq.CYPHER_GRAPH_CALLBACK_SITES:
                return self._graph_callback_rows(params or {})
            case cs.CYPHER_ALL_PACKAGE_PATHS:
                return self._path_rows(_PACKAGE_LABEL)
            case cs.CYPHER_REPO_FILE_PATHS:
                return self._repo_path_rows(_FILE_LABEL, params or {})
            case cs.CYPHER_REPO_FOLDER_PATHS:
                return self._repo_path_rows(_FOLDER_LABEL, params or {})
            case cs.CYPHER_PROJECT_PACKAGE_PATHS:
                name = _text(params.get(cs.KEY_PROJECT_NAME)) if params else None
                prefix = _text(params.get(cs.KEY_PROJECT_PREFIX)) if params else None
                return [
                    row
                    for row in self._path_rows(_PACKAGE_LABEL)
                    if isinstance(qn := row.get(cs.KEY_QUALIFIED_NAME), str)
                    and (qn == name or (prefix is not None and qn.startswith(prefix)))
                ]
            case cs.CYPHER_PROJECT_PRUNABLE_MODULES:
                name = _text(params.get(cs.KEY_PROJECT_NAME)) if params else None
                prefix = _text(params.get(cs.KEY_PROJECT_PREFIX)) if params else None
                prunable: list[ResultRow] = []
                for (label, _uid), props in self.nodes.items():
                    qn = _text(props.get(cs.KEY_QUALIFIED_NAME))
                    path = _text(props.get(cs.KEY_PATH))
                    if label != _MODULE_LABEL or qn is None or path is None:
                        continue
                    if qn == name or (prefix is not None and qn.startswith(prefix)):
                        prunable.append({cs.KEY_PATH: path, cs.KEY_QUALIFIED_NAME: qn})
                return prunable
            case cs.CYPHER_PROJECT_OUTSIDE_FILE_KEYS:
                return self._project_outside_file_keys(params or {})
            case cs.CYPHER_FILE_CONTAINERS:
                return self._file_containers(params or {})
            case cs.CYPHER_CONTAINER_KIND:
                # Which container kind the graph records for one directory.
                # Matches on absolute_path across BOTH labels, as the real
                # query does, so a directory holding two container nodes (the
                # very defect #1798 is about) returns both rows rather than
                # silently picking one.
                wanted = _text(params.get(cs.KEY_PATH)) if params else ""
                return [
                    {"labels": [node_label]}
                    for (node_label, _uid), props in self.nodes.items()
                    if node_label in (_PACKAGE_LABEL, _FOLDER_LABEL)
                    and _text(props.get(cs.KEY_ABSOLUTE_PATH)) == wanted
                ]
            case cq.CYPHER_PROJECT_IS_INCOMPLETE:
                # Outstanding incomplete-run markers for a project. This
                # double never writes one, so the honest answer is "none".
                # Modelled rather than left to the not-emulated assertion
                # because `_persisted_incomplete` treats an unreadable store
                # as "cannot tell -> refuse", so an unmodelled query makes
                # every marker-consulting path refuse and looks exactly like
                # a production guard firing (PR #1547).
                return []
            case cq.CYPHER_CLI_SYNC_MARKER_OWNER:
                # The CLI sync's own marker, which `cgr watch` reads before
                # each scoped write (review of PR 3365). Never kept here, for
                # the reason above: unmodelled, that read would fail and the
                # watcher would refuse every edit it is handed.
                return []
            case cq.CYPHER_CHECK_SCOPE_NODES:
                return [
                    {
                        cs.KEY_LABEL: label,
                        cs.KEY_PROPS: _result_props(self.nodes[(label, uid)]),
                    }
                    for (label, uid) in sorted(
                        self._check_scope(params or {}),
                        key=lambda n: (n[0], _str(n[1])),
                    )
                ]
            case cq.CYPHER_CHECK_PROJECT_IO_LINKS:
                return self._check_project_io_links(params or {})
            case cq.CYPHER_CHECK_SHARED_NODES:
                return [
                    {
                        cs.KEY_LABEL: label,
                        cs.KEY_PROPS: _result_props(props),
                        cs.KEY_INBOUND: len(self._in.get((label, uid), ())),
                    }
                    for (label, uid), props in self.nodes.items()
                    if label in _SHARED_ORPHAN_LABELS
                ]
            case cq.CYPHER_CHECK_SCOPE_EDGES:
                return self._check_scope_edges(params or {})
            case cs.CYPHER_INBOUND_EDGES:
                return self._inbound_edge_rows(params or {})
            case cs.CYPHER_INBOUND_EDGES_BY_PATH:
                return self._inbound_edge_rows(params or {}, by_path=True)
            case cq.CYPHER_TRACE_EDGES_AT_PATHS:
                # Trace-derived CALLS edges touching the re-parsed files, in
                # both directions (issue #2429). Only an edge a test wrote
                # with `dynamic` set matches, as in the store. The carry's
                # follow-up reads are issued only for edges this returned,
                # so they are deliberately not modelled: a test reaching
                # them needs a real case here.
                raw_paths = params.get(cs.CYPHER_PARAM_PATHS) if params else None
                return self._trace_edge_rows(
                    set(raw_paths) if isinstance(raw_paths, list) else set(),
                    _str((params or {}).get(cs.KEY_PREFIX)),
                )
            case cs.CYPHER_AFFECTED_CALLER_PATHS:
                raw_paths = params.get(cs.CYPHER_PARAM_PATHS) if params else None
                prefix = str(params.get(cs.KEY_PROJECT_PREFIX, "")) if params else ""
                reindexed: set[str] = (
                    set(raw_paths) if isinstance(raw_paths, list) else set()
                )
                callers: set[str] = set()
                for (
                    from_label,
                    from_val,
                    rel_type,
                    to_label,
                    to_val,
                    _site,
                ) in self._edges_into(reindexed):
                    if rel_type not in _AFFECTED_CALLER_RELS:
                        continue
                    caller = self.nodes.get((from_label, from_val))
                    if caller is None:
                        continue
                    caller_path = caller.get(cs.KEY_PATH)
                    if (
                        not isinstance(caller_path, str)
                        or caller_path in reindexed
                        or not str(_text(from_val)).startswith(prefix)
                        or not str(_text(to_val)).startswith(prefix)
                    ):
                        continue
                    callers.add(caller_path)
                return [{cs.KEY_CALLER_PATH: path} for path in sorted(callers)]
            case cs.CYPHER_PYTHON_MODULE_IMPORTERS:
                raw_paths = params.get(cs.CYPHER_PARAM_PATHS) if params else None
                return self._python_module_importer_rows(
                    set(raw_paths) if isinstance(raw_paths, list) else set(),
                    _str((params or {}).get(cs.KEY_PROJECT_NAME)),
                    _str((params or {}).get(cs.KEY_PROJECT_PREFIX)),
                )
            case cs.CYPHER_PYTHON_SHADOWED_REEXPORTERS:
                return self._python_shadowed_reexporter_rows(
                    _str((params or {}).get(cs.KEY_PROJECT_NAME)),
                    _str((params or {}).get(cs.KEY_PROJECT_PREFIX)),
                )
            case cs.CYPHER_MODULE_PATHS_BY_QN:
                raw_qns = params.get(cs.CYPHER_PARAM_QNS) if params else None
                return self._module_paths_by_qn_rows(
                    set(raw_qns) if isinstance(raw_qns, list) else set()
                )
            case cs.CYPHER_FLOW_NODES:
                return self._flow_node_rows(
                    _str((params or {}).get(cs.KEY_PROJECT_PREFIX))
                )
            case cs.CYPHER_FLOW_FILE_PAIRS:
                raw_longer = (params or {}).get(cs.KEY_LONGER_PROJECT_PREFIXES)
                longer_project_prefixes = (
                    {str(value) for value in raw_longer if isinstance(value, str)}
                    if isinstance(raw_longer, list)
                    else set()
                )
                return self._flow_file_pairs(
                    _str((params or {}).get(cs.KEY_PROJECT_PREFIX)),
                    longer_project_prefixes,
                )
            case cs.CYPHER_FLOW_REFERENCES:
                return self._flow_reference_rows(
                    _str((params or {}).get(cs.KEY_PROJECT_PREFIX))
                )
            case cs.CYPHER_FLOW_DEFINITIONS:
                return self._flow_definition_rows(
                    _str((params or {}).get(cs.KEY_PROJECT_PREFIX))
                )
            case cs.CYPHER_FLOW_CALLABLES:
                return self._flow_callable_name_rows(
                    _str((params or {}).get(cs.KEY_PROJECT_PREFIX))
                )
            case cs.CYPHER_MEMBER_OWNER_PATHS | cs.CYPHER_MEMBER_OWNER_PATHS_BY_PATH:
                raw_paths = params.get(cs.CYPHER_PARAM_PATHS) if params else None
                return self._member_owner_rows(
                    set(raw_paths) if isinstance(raw_paths, list) else set(),
                    _text(params.get(cs.KEY_PROJECT_NAME)) if params else None,
                    _text(params.get(cs.KEY_PROJECT_PREFIX)) if params else None,
                    by_path=query == cs.CYPHER_MEMBER_OWNER_PATHS_BY_PATH,
                )
            case cs.CYPHER_OUT_OF_LINE_METHOD_PATHS:
                raw_paths = params.get(cs.CYPHER_PARAM_PATHS) if params else None
                return self._out_of_line_method_rows(
                    set(raw_paths) if isinstance(raw_paths, list) else set(),
                    _str((params or {}).get(cs.KEY_PROJECT_PREFIX)),
                )
            case (
                cs.CYPHER_FOREIGN_MEMBER_PATHS | cs.CYPHER_FOREIGN_MEMBER_PATHS_BY_PATH
            ):
                raw_paths = params.get(cs.CYPHER_PARAM_PATHS) if params else None
                return self._foreign_member_rows(
                    set(raw_paths) if isinstance(raw_paths, list) else set(),
                    _text(params.get(cs.KEY_PROJECT_NAME)) if params else None,
                    _text(params.get(cs.KEY_PROJECT_PREFIX)) if params else None,
                    by_path=query == cs.CYPHER_FOREIGN_MEMBER_PATHS_BY_PATH,
                )
            case cs.CYPHER_PROJECT_DEFINITION_QNS:
                return self._project_definition_qns(
                    _str((params or {}).get(cs.KEY_PROJECT_PREFIX))
                )
            case cs.CYPHER_ALL_DEFINITION_QNS:
                prefix = _str((params or {}).get(cs.KEY_PROJECT_PREFIX))
                defs: list[ResultRow] = []
                for (label, uid), props in self.nodes.items():
                    if label not in _DEFINITION_LABELS:
                        continue
                    qn = props.get(cs.KEY_QUALIFIED_NAME, uid)
                    if not _str(qn).startswith(prefix):
                        continue
                    row: ResultRow = {
                        cs.KEY_QUALIFIED_NAME: _text(qn),
                        cs.KEY_LABEL: label,
                        cs.KEY_NAME: _text(props.get(cs.KEY_NAME)),
                        cs.KEY_IS_PROPERTY: bool(props.get(cs.KEY_IS_PROPERTY)),
                        cs.KEY_MEMBER_ALIASES: [_text(a) for a in raw_aliases]
                        if isinstance(
                            raw_aliases := props.get(cs.KEY_MEMBER_ALIASES), list
                        )
                        else None,
                        cs.KEY_NON_METHOD_MEMBERS: [_text(n) for n in raw_values]
                        if isinstance(
                            raw_values := props.get(cs.KEY_NON_METHOD_MEMBERS), list
                        )
                        else None,
                        cs.KEY_IS_MACRO: bool(props.get(cs.KEY_IS_MACRO)),
                        cs.KEY_IS_BODY_SCOPED_NAME: bool(
                            props.get(cs.KEY_IS_BODY_SCOPED_NAME)
                        ),
                        cs.KEY_PATH: _text(props.get(cs.KEY_PATH)),
                        cs.KEY_START_LINE: _int(props.get(cs.KEY_START_LINE)),
                        cs.KEY_START_COL: _int(props.get(cs.KEY_START_COL)),
                        cs.KEY_END_LINE: _int(props.get(cs.KEY_END_LINE)),
                        cs.KEY_MODIFIERS: [_text(m) for m in raw_modifiers]
                        if isinstance(
                            raw_modifiers := props.get(cs.KEY_MODIFIERS), list
                        )
                        else None,
                        cs.KEY_DECORATORS: [_text(d) for d in raw_decorators]
                        if isinstance(
                            raw_decorators := props.get(cs.KEY_DECORATORS), list
                        )
                        else None,
                        cs.KEY_RETURN_TYPE: _text(props[cs.KEY_RETURN_TYPE])
                        if cs.KEY_RETURN_TYPE in props
                        else None,
                        cs.KEY_PARAM_TYPES: [_text(p) for p in raw_param_types]
                        if isinstance(
                            raw_param_types := props.get(cs.KEY_PARAM_TYPES), list
                        )
                        else None,
                        cs.KEY_FIRST_RETURN_TYPE: _text(
                            props.get(cs.KEY_FIRST_RETURN_TYPE)
                        ),
                        cs.KEY_CHAIN_RETURN_TYPE: _text(
                            props.get(cs.KEY_CHAIN_RETURN_TYPE)
                        ),
                        cs.KEY_NAMESPACE: _text(props[cs.KEY_NAMESPACE])
                        if cs.KEY_NAMESPACE in props
                        else None,
                        cs.KEY_EXTENSION_RECEIVER: _text(
                            props.get(cs.KEY_EXTENSION_RECEIVER)
                        ),
                        cs.KEY_EXTENSION_NAMESPACE: _text(
                            props.get(cs.KEY_EXTENSION_NAMESPACE)
                        ),
                        cs.KEY_EXTENSION_RECEIVER_ARITY: arity
                        if isinstance(
                            arity := props.get(cs.KEY_EXTENSION_RECEIVER_ARITY), int
                        )
                        else None,
                        cs.KEY_IS_OBJECT_MEMBER: bool(
                            props.get(cs.KEY_IS_OBJECT_MEMBER)
                        ),
                        cs.KEY_OBJECT_BINDING: _text(props[cs.KEY_OBJECT_BINDING])
                        if cs.KEY_OBJECT_BINDING in props
                        else None,
                        cs.KEY_SIGNATURE: _text(props[cs.KEY_SIGNATURE])
                        if cs.KEY_SIGNATURE in props
                        else None,
                        cs.KEY_DECLARED_IN_CLASS: bool(
                            props.get(cs.KEY_DECLARED_IN_CLASS)
                        ),
                        cs.KEY_GENERIC_ARITY: _int(props.get(cs.KEY_GENERIC_ARITY)),
                        cs.KEY_IS_EXPORTED: bool(props[cs.KEY_IS_EXPORTED])
                        if cs.KEY_IS_EXPORTED in props
                        else None,
                        cs.KEY_RUST_VISIBILITY: _text(
                            props.get(cs.KEY_RUST_VISIBILITY)
                        ),
                        cs.KEY_EMBEDS: _texts(props.get(cs.KEY_EMBEDS)),
                        cs.KEY_CALLABLE_FIELDS: _texts(
                            props.get(cs.KEY_CALLABLE_FIELDS)
                        ),
                        cs.KEY_FIELD_TYPES: _texts(props.get(cs.KEY_FIELD_TYPES)),
                    }
                    row.update(_csharp_ranking_columns(props))
                    defs.append(row)
                return defs
            case cs.CYPHER_PROJECT_TYPE_EDGE_TARGETS:
                # The type edges an incremental run leaves resolved on its
                # requeued annotations (issue #3007).
                prefix = _str((params or {}).get(cs.KEY_PROJECT_PREFIX))
                callables = {cs.NodeLabel.FUNCTION.value, cs.NodeLabel.METHOD.value}
                type_rels = {
                    cs.RelationshipType.RETURNS.value,
                    cs.RelationshipType.ACCEPTS.value,
                }
                return [
                    {
                        cs.KEY_QUALIFIED_NAME: _text(fv),
                        cs.KEY_REL_TYPE: rel,
                        cs.KEY_TARGET_QN: _text(tv),
                    }
                    for (fl, fv, rel, _tl, tv) in sorted(self.edges, key=str)
                    if fl in callables
                    and rel in type_rels
                    and _str(fv).startswith(prefix)
                ]
            case cs.CYPHER_PROJECT_PARAMETER_TYPES:
                prefix = _str((params or {}).get(cs.KEY_PROJECT_PREFIX))
                return [
                    {
                        cs.KEY_QUALIFIED_NAME: _text(props.get(cs.KEY_QUALIFIED_NAME)),
                        cs.KEY_TYPE_NAME: _text(props[cs.KEY_TYPE_NAME]),
                        cs.KEY_PATH: _text(props.get(cs.KEY_PATH)),
                    }
                    for (label, _uid), props in self.nodes.items()
                    if label == cs.NodeLabel.PARAMETER.value
                    and cs.KEY_TYPE_NAME in props
                    and (_text(props.get(cs.KEY_QUALIFIED_NAME)) or "").startswith(
                        prefix
                    )
                ]
            case cs.CYPHER_PROJECT_FIELD_TYPES:
                # The Field counterpart (issue #1805), read by the incremental
                # requeue for the same reason as the Parameter query above.
                prefix = _str((params or {}).get(cs.KEY_PROJECT_PREFIX))
                return [
                    {
                        cs.KEY_QUALIFIED_NAME: _text(props.get(cs.KEY_QUALIFIED_NAME)),
                        cs.KEY_TYPE_NAME: _text(props[cs.KEY_TYPE_NAME]),
                        cs.KEY_PATH: _text(props.get(cs.KEY_PATH)),
                    }
                    for (label, _uid), props in self.nodes.items()
                    if label == cs.NodeLabel.FIELD.value
                    and cs.KEY_TYPE_NAME in props
                    and (_text(props.get(cs.KEY_QUALIFIED_NAME)) or "").startswith(
                        prefix
                    )
                ]
            case cs.CYPHER_PROJECT_CONSTANT_TYPES:
                # The Constant counterpart (issue #1806), for the same reason.
                prefix = _str((params or {}).get(cs.KEY_PROJECT_PREFIX))
                return [
                    {
                        cs.KEY_QUALIFIED_NAME: _text(props.get(cs.KEY_QUALIFIED_NAME)),
                        cs.KEY_TYPE_NAME: _text(props[cs.KEY_TYPE_NAME]),
                        cs.KEY_PATH: _text(props.get(cs.KEY_PATH)),
                    }
                    for (label, _uid), props in self.nodes.items()
                    if label == cs.NodeLabel.CONSTANT.value
                    and cs.KEY_TYPE_NAME in props
                    and (_text(props.get(cs.KEY_QUALIFIED_NAME)) or "").startswith(
                        prefix
                    )
                ]
            case cs.CYPHER_ALL_IMPLEMENTS:
                return self._implements_rows(
                    _str((params or {}).get(cs.KEY_PROJECT_PREFIX))
                )
            case cs.CYPHER_ALL_RUST_OVERRIDES:
                return self._rust_override_rows(
                    _str((params or {}).get(cs.KEY_PROJECT_PREFIX))
                )
            case cs.CYPHER_RUST_TRAITS_WITH_REQUIRED_METHODS:
                return self._rust_required_trait_rows(
                    _str((params or {}).get(cs.KEY_PROJECT_PREFIX))
                )
            case cs.CYPHER_ALL_INHERITS:
                prefix = _str((params or {}).get(cs.KEY_PROJECT_PREFIX))
                inherits: list[tuple[str, int, ResultRow]] = []
                for edge in self.keyed_edges:
                    _from_label, from_val, rel_type, _to_label, to_val, _site = edge
                    if rel_type != _INHERITS_REL or not _str(from_val).startswith(
                        prefix
                    ):
                        continue
                    raw_index = self.edge_props.get(edge, {}).get(cs.KEY_BASE_INDEX)
                    index = raw_index if isinstance(raw_index, int) else None
                    inherits.append(
                        (
                            str(_text(from_val)),
                            index if index is not None else 0,
                            {
                                cs.KEY_CHILD_QN: _text(from_val),
                                cs.KEY_BASE_QN: _text(to_val),
                                cs.KEY_BASE_INDEX: index,
                            },
                        )
                    )
                inherits.sort(key=lambda item: (item[0], item[1]))
                return [row for _child, _index, row in inherits]
            case cs.CYPHER_DISPATCH_CLASS_QNS:
                # Mirrors CYPHER_DISPATCH_CLASS_QNS (issue #3338): every
                # class and interface node the project owns.
                prefix = _str((params or {}).get(cs.KEY_PROJECT_PREFIX))
                class_qns = {
                    _str(props.get(cs.KEY_QUALIFIED_NAME))
                    for (label, _uid), props in self.nodes.items()
                    if label in (cs.NodeLabel.CLASS.value, cs.NodeLabel.INTERFACE.value)
                    and _str(props.get(cs.KEY_QUALIFIED_NAME)).startswith(prefix)
                }
                return [{cs.KEY_QUALIFIED_NAME: _text(qn)} for qn in sorted(class_qns)]
            case cs.CYPHER_DISPATCH_PROTOCOL_METHODS:
                # Mirrors CYPHER_DISPATCH_PROTOCOL_METHODS (issue #3338):
                # the methods each Protocol-typed class declares.
                prefix = _str((params or {}).get(cs.KEY_PROJECT_PREFIX))
                protocol_classes: set[str] = set()
                for edge in self.keyed_edges:
                    _fl, from_val, rel_type, _tl, to_val, _site = edge
                    if rel_type != _INHERITS_REL:
                        continue
                    proto_qn = _str(to_val)
                    if proto_qn.endswith(".Protocol") or proto_qn == "Protocol":
                        protocol_classes.add(_str(from_val))
                return [
                    {
                        cs.KEY_CLASS_QN: _text(from_val),
                        cs.KEY_METHOD_QN: _text(to_val),
                    }
                    for from_label, from_val, rel_type, _tl, to_val, _site in self.keyed_edges
                    if rel_type == cs.RelationshipType.DEFINES_METHOD.value
                    and from_label == cs.NodeLabel.CLASS.value
                    and _str(from_val) in protocol_classes
                    and _str(from_val).startswith(prefix)
                ]
            case cs.CYPHER_DISPATCH_CLASS_METHODS:
                # Mirrors CYPHER_DISPATCH_CLASS_METHODS (issue #3338):
                # the methods of the given names each project class defines.
                prefix = _str((params or {}).get(cs.KEY_PROJECT_PREFIX))
                raw_names = (params or {}).get(cs.CYPHER_PARAM_NAMES)
                names = (
                    [str(name) for name in raw_names]
                    if isinstance(raw_names, list)
                    else []
                )
                return [
                    {
                        cs.KEY_CLASS_QN: _text(from_val),
                        cs.KEY_METHOD_QN: _text(to_val),
                    }
                    for from_label, from_val, rel_type, _tl, to_val, _site in self.keyed_edges
                    if rel_type == cs.RelationshipType.DEFINES_METHOD.value
                    and from_label == cs.NodeLabel.CLASS.value
                    and _str(from_val).startswith(prefix)
                    and any(
                        _str(to_val).endswith(f".{name}") or f".{name}@" in _str(to_val)
                        for name in names
                    )
                ]
            case cs.CYPHER_DISPATCH_METHODS_FOR_CLASSES:
                # Mirrors CYPHER_DISPATCH_METHODS_FOR_CLASSES (issue
                # #3338): every method the named classes define.
                raw_qns = (params or {}).get(cs.KEY_QNS)
                wanted = (
                    {str(qn) for qn in raw_qns} if isinstance(raw_qns, list) else set()
                )
                return [
                    {
                        cs.KEY_CLASS_QN: _text(from_val),
                        cs.KEY_METHOD_QN: _text(to_val),
                    }
                    for from_label, from_val, rel_type, _tl, to_val, _site in self.keyed_edges
                    if rel_type == cs.RelationshipType.DEFINES_METHOD.value
                    and from_label == cs.NodeLabel.CLASS.value
                    and _str(from_val) in wanted
                ]
            case (
                cs.CYPHER_FIXTURE_REQUESTS
                | cs.CYPHER_PYTEST_FUNCTIONS
                | cs.CYPHER_CONFTESTS_IMPORTING
            ):
                return self._fixture_rows(query, params or {})
            case (
                cs.CYPHER_DISPATCH_CALLER_PATHS
                | cs.CYPHER_DISPATCH_CALLER_PATHS_FALLBACK
            ):
                # Mirrors CYPHER_DISPATCH_CALLER_PATHS (issue #3338):
                # files holding a CALLS edge into a dispatch target.
                raw_paths = params.get(cs.CYPHER_PARAM_PATHS) if params else None
                excluded: set[str] = (
                    set(raw_paths) if isinstance(raw_paths, list) else set()
                )
                prefix = str(params.get(cs.KEY_PROJECT_PREFIX, "")) if params else ""
                raw_prefixes = (params or {}).get(cs.CYPHER_PARAM_TARGET_PREFIXES)
                target_prefixes: set[str] = (
                    set(raw_prefixes) if isinstance(raw_prefixes, list) else set()
                )
                callers: set[str] = set()
                for edge in self.keyed_edges:
                    from_label, from_val, rel_type, _to_label, to_val, _site = edge
                    if rel_type != cs.RelationshipType.CALLS.value:
                        continue
                    caller = self.nodes.get((from_label, from_val))
                    if caller is None:
                        continue
                    caller_path = caller.get(cs.KEY_PATH)
                    target_qn = _str(to_val)
                    if (
                        not isinstance(caller_path, str)
                        or caller_path in excluded
                        or not _str(from_val).startswith(prefix)
                        or not target_qn.startswith(prefix)
                    ):
                        continue
                    if target_qn in target_prefixes or any(
                        target_qn.startswith(target_prefix + cs.DUP_QN_MARKER)
                        for target_prefix in target_prefixes
                    ):
                        callers.add(caller_path)
                return [{cs.KEY_CALLER_PATH: path} for path in sorted(callers)]
            case cs.CYPHER_DISPATCH_BASE_PATHS:
                # Mirrors CYPHER_DISPATCH_BASE_PATHS (issue #3338): the
                # files defining the named base classes.
                raw_qns = (params or {}).get(cs.KEY_QNS)
                wanted = (
                    {str(qn) for qn in raw_qns} if isinstance(raw_qns, list) else set()
                )
                found: set[str] = set()
                for (label, _uid), props in self.nodes.items():
                    if label != cs.NodeLabel.CLASS.value:
                        continue
                    qn = _str(props.get(cs.KEY_QUALIFIED_NAME))
                    path = _text(props.get(cs.KEY_PATH))
                    if qn in wanted and path is not None:
                        found.add(path)
                return [{cs.KEY_CALLER_PATH: path} for path in sorted(found)]
            case cs.CYPHER_ALL_MODULE_QNS:
                prefix = _str((params or {}).get(cs.KEY_PROJECT_PREFIX))
                module_rows: list[ResultRow] = []
                for (label, _uid), props in self.nodes.items():
                    if label not in _MODULE_QN_LABELS or not _str(
                        props.get(cs.KEY_QUALIFIED_NAME)
                    ).startswith(prefix):
                        continue
                    module_row: ResultRow = {
                        cs.KEY_QUALIFIED_NAME: _text(props.get(cs.KEY_QUALIFIED_NAME)),
                        cs.KEY_LABEL: label,
                        cs.KEY_GO_PACKAGE: _text(props.get(cs.KEY_GO_PACKAGE)),
                        cs.KEY_PHP_NAMESPACE: _text(props.get(cs.KEY_PHP_NAMESPACE)),
                        # The read-back leaves out the modules of files
                        # parsing registers none of, told by this (#3790).
                        cs.KEY_PATH: _text(props.get(cs.KEY_PATH)),
                    }
                    module_rows.append(module_row)
                return module_rows
            case cs.CYPHER_PROJECT_MODULE_PATHS:
                project_name = (
                    _text(params.get(cs.KEY_PROJECT_NAME)) if params else None
                )
                prefix = _text(params.get(cs.KEY_PROJECT_PREFIX)) if params else None
                project_rows: list[ResultRow] = []
                for (label, _uid), props in self.nodes.items():
                    if label != _MODULE_LABEL:
                        continue
                    qn = _text(props.get(cs.KEY_QUALIFIED_NAME)) or ""
                    if qn == project_name or (prefix and qn.startswith(prefix)):
                        project_rows.append(
                            {
                                cs.KEY_PATH: _text(props.get(cs.KEY_PATH)),
                                cs.KEY_QUALIFIED_NAME: qn,
                            }
                        )
                return project_rows
            case cq.CYPHER_LIST_PROJECTS:
                # Every Project node, by name (issue #1970): the updater
                # decides ownership of a prefix-scoped row by the longest
                # registered name.
                return sorted(
                    (
                        {
                            cs.KEY_NAME: _str(uid),
                            cs.KEY_ROOT_PATH: _result(props.get(cs.KEY_ROOT_PATH)),
                        }
                        for (label, uid), props in self.nodes.items()
                        if label == cs.NodeLabel.PROJECT.value
                    ),
                    key=lambda row: str(row[cs.KEY_NAME]),
                )
            case cs.CYPHER_ALL_MODULE_PATHS_INTERNAL:
                rows: list[ResultRow] = []
                for (label, _uid), props in self.nodes.items():
                    if label != _MODULE_LABEL:
                        continue
                    row: ResultRow = {
                        cs.KEY_PATH: _text(props.get(cs.KEY_PATH)),
                        cs.KEY_QUALIFIED_NAME: _text(props.get(cs.KEY_QUALIFIED_NAME)),
                    }
                    rows.append(row)
                return rows
            case gu.CYPHER_PROJECT_MODULES | gu.CYPHER_PROJECT_PY_MODULES:
                # Route rehydration. These MUST be emulated rather than left to
                # the refusal below: their readers wrap the call in
                # `except Exception: return []`, so a raise is caught and
                # turned straight back into an empty result -- the fail-closed
                # default defeated one layer down, invisibly (raised on #1716).
                prefix = _text(params.get(cs.KEY_PROJECT_PREFIX)) if params else None
                raw_exts = params.get("extensions") if params else None
                # CYPHER_PROJECT_MODULES filters on a passed extension list;
                # the PY variant hardcodes `.py` in its Cypher.
                suffixes = (
                    tuple(e for e in raw_exts if isinstance(e, str))
                    if isinstance(raw_exts, list)
                    else (".py",)
                )
                return [
                    {cs.KEY_QUALIFIED_NAME: qn, cs.KEY_PATH: path}
                    for (label, _uid), props in self.nodes.items()
                    if label == _MODULE_LABEL
                    and (qn := _text(props.get(cs.KEY_QUALIFIED_NAME)) or "")
                    and prefix
                    and qn.startswith(prefix)
                    and (path := _text(props.get(cs.KEY_PATH)) or "").endswith(suffixes)
                ]
            case gu.CYPHER_PROJECT_ROUTE_HANDLERS:
                prefix = _text(params.get(cs.KEY_PROJECT_PREFIX)) if params else None
                return [
                    {
                        cs.KEY_LABELS: [label],
                        cs.KEY_QUALIFIED_NAME: qn,
                        "decorators": [d for d in decorators if isinstance(d, str)],
                    }
                    for (label, _uid), props in self.nodes.items()
                    if label in _ROUTE_HANDLER_LABELS
                    and (qn := _text(props.get(cs.KEY_QUALIFIED_NAME)) or "")
                    and prefix
                    and qn.startswith(prefix)
                    and isinstance(decorators := props.get("decorators"), list)
                    and decorators
                ]
            case cs.CYPHER_UNRESOLVED_IMPORTER_PATHS:
                # Importers whose IMPORTS edge points at an UNRESOLVED target
                # named after one of the given modules (issue #1682). Emulated
                # for the same reason as the specifier query below: falling
                # through returned [], which reads as "no waiters" and is why
                # that issue's tests could only cover the query layer.
                names = params.get(cs.CYPHER_PARAM_MODULE_NAMES) if params else None
                prefix = _text(params.get(cs.KEY_PROJECT_PREFIX)) if params else None
                wanted_names = (
                    [n for n in names if isinstance(n, str)]
                    if isinstance(names, list)
                    else []
                )
                importer_rows: list[ResultRow] = []
                if not wanted_names or not prefix:
                    return importer_rows
                seen_paths: set[str] = set()
                for from_label, from_val, rel_type, _to_label, to_val in self.edges:
                    if rel_type != cs.RelationshipType.IMPORTS.value:
                        continue
                    importer = self.nodes.get((from_label, from_val))
                    if importer is None:
                        continue
                    importer_path = _text(importer.get(cs.KEY_PATH))
                    importer_qn = _text(importer.get(cs.KEY_QUALIFIED_NAME)) or ""
                    if not importer_path or not importer_qn.startswith(prefix):
                        continue
                    target_qn = _text(to_val) or ""
                    # The target must be UNRESOLVED: a first-party one is a
                    # real module and its importer is found by the inbound
                    # edge lookup instead.
                    if target_qn.startswith(prefix):
                        continue
                    if any(
                        target_qn == name
                        or target_qn.startswith(f"{name}{cs.SEPARATOR_DOT}")
                        for name in wanted_names
                    ):
                        if importer_path not in seen_paths:
                            seen_paths.add(importer_path)
                            importer_rows.append({cs.KEY_CALLER_PATH: importer_path})
                return importer_rows
            case cs.CYPHER_UNRESOLVED_REFERENCE_WAITERS:
                # Modules whose recorded unresolved references an added file
                # satisfies, by an exact name or under a qn prefix (issue
                # #1568). Emulated for the same reason as the specifier
                # lookup below: an unanswered query reads as "no waiters".
                prefix = _text(params.get(cs.KEY_PROJECT_PREFIX)) if params else None
                own_name = _text(params.get(cs.KEY_PROJECT_NAME)) if params else None
                raw_names = params.get(cs.CYPHER_PARAM_NAMES) if params else None
                raw_prefixes = params.get(cs.CYPHER_PARAM_PREFIXES) if params else None
                wanted = (
                    {n for n in raw_names if isinstance(n, str)}
                    if isinstance(raw_names, list)
                    else set()
                )
                wanted_prefixes = (
                    [p for p in raw_prefixes if isinstance(p, str)]
                    if isinstance(raw_prefixes, list)
                    else []
                )
                waiting: set[str] = set()
                for (label, _uid), props in self.nodes.items():
                    if label != _MODULE_LABEL:
                        continue
                    path = _text(props.get(cs.KEY_PATH))
                    qn = _text(props.get(cs.KEY_QUALIFIED_NAME)) or ""
                    recorded = props.get(cs.KEY_UNRESOLVED_REFERENCES)
                    in_project = (prefix and qn.startswith(prefix)) or qn == own_name
                    if not path or not in_project:
                        continue
                    if not isinstance(recorded, list):
                        continue
                    if any(
                        n in wanted
                        or any(str(n).startswith(p) for p in wanted_prefixes)
                        for n in recorded
                    ):
                        waiting.add(path)
                return [{cs.KEY_CALLER_PATH: p} for p in sorted(waiting)]
            case cs.CYPHER_LINKING_DOCUMENT_PATHS:
                return self._linking_document_rows(params or {})
            case cs.CYPHER_PACKAGE_URI_IMPORTS:
                return self._package_uri_import_rows(params or {})
            case cs.CYPHER_LEAN_MODULES:
                return self._lean_module_rows(params or {})
            case (
                cs.CYPHER_INTERFACE_FINGERPRINTS
                | cs.CYPHER_INTERFACE_BOUNDARY_EDGES
                | cs.CYPHER_INTERFACE_FLOW_SOURCE_PATHS
            ):
                return self._interface_rows(query, params or {})
            case cs.CYPHER_BROKEN_LINK_DOCUMENTS:
                return self._broken_link_rows(params or {})
            case cs.CYPHER_UNRESOLVED_SPECIFIER_IMPORTERS:
                # Modules carrying an unresolved specifier (issue #1714).
                # Emulated rather than left to fall through: an unanswered
                # query returns [] here, which is indistinguishable from "no
                # waiters" and would let an end-to-end test pass against a
                # lookup that never ran.
                prefix = _text(params.get(cs.KEY_PROJECT_PREFIX)) if params else None
                waiter_rows: list[ResultRow] = []
                for (label, _uid), props in self.nodes.items():
                    if label != _MODULE_LABEL:
                        continue
                    path = _text(props.get(cs.KEY_PATH))
                    qn = _text(props.get(cs.KEY_QUALIFIED_NAME)) or ""
                    specifiers = props.get(cs.KEY_UNRESOLVED_SPECIFIERS)
                    if not path or not (prefix and qn.startswith(prefix)):
                        continue
                    if not isinstance(specifiers, list) or not specifiers:
                        continue
                    waiter_rows.append(
                        {
                            cs.KEY_CALLER_PATH: path,
                            cs.KEY_QUALIFIED_NAME: qn,
                            cs.CYPHER_KEY_SPECIFIERS: list(specifiers),
                        }
                    )
                return waiter_rows
            case cs.CYPHER_COUNT_PROJECT_MODULES:
                # A COUNT query yields exactly ONE row. Falling through to []
                # was the sharpest of the gaps: its caller reads `rows[0]
                # ["count"]`, so an empty list raises IndexError, the handler
                # returns, and the orphaned-hash-cache check never runs at all
                # (issue #1716).
                project_name = (
                    _text(params.get(cs.KEY_PROJECT_NAME)) if params else None
                )
                prefix = _text(params.get(cs.KEY_PROJECT_PREFIX)) if params else None
                total = sum(
                    1
                    for (label, _uid), props in self.nodes.items()
                    if label == _MODULE_LABEL
                    and (
                        (qn := _text(props.get(cs.KEY_QUALIFIED_NAME)) or "")
                        == project_name
                        or (prefix and qn.startswith(prefix))
                    )
                )
                return [{cs.KEY_COUNT: total}]
            case cs.CYPHER_ALL_CSHARP_TYPE_LOCATIONS:
                prefix = _text(params.get(cs.KEY_PROJECT_PREFIX)) if params else None
                return [
                    {
                        cs.KEY_QUALIFIED_NAME: qn,
                        cs.KEY_PATH: path,
                        cs.KEY_START_LINE: _int(props.get(cs.KEY_START_LINE)),
                        cs.KEY_START_COL: _int(props.get(cs.KEY_START_COL)),
                        cs.KEY_MODIFIERS: _result(props.get(cs.KEY_MODIFIERS)),
                    }
                    for (label, _uid), props in self.nodes.items()
                    if label in _CSHARP_TYPE_LABELS
                    and (qn := _text(props.get(cs.KEY_QUALIFIED_NAME)) or "")
                    and prefix
                    and qn.startswith(prefix)
                    and (path := _text(props.get(cs.KEY_PATH)) or "").endswith(
                        cs.EXT_CS
                    )
                ]
            case cs.CYPHER_ROSLYN_GENERATED_METHODS:
                prefix = _text(params.get(cs.KEY_PROJECT_PREFIX)) if params else None
                return [
                    {cs.KEY_QUALIFIED_NAME: qn}
                    for (label, _uid), props in self.nodes.items()
                    if label == cs.NodeLabel.METHOD
                    and props.get(cs.KEY_GENERATOR) == cs.CSharpFrontend.ROSLYN
                    and (qn := _text(props.get(cs.KEY_QUALIFIED_NAME)) or "")
                    and prefix
                    and qn.startswith(prefix)
                ]
            case cs.CYPHER_ALL_GO_TYPE_LOCATIONS:
                prefix = _text(params.get(cs.KEY_PROJECT_PREFIX)) if params else None
                return [
                    {
                        cs.KEY_LABEL: label,
                        cs.KEY_QUALIFIED_NAME: qn,
                        cs.KEY_PATH: _text(props.get(cs.KEY_PATH)),
                        cs.KEY_START_LINE: _int(props.get(cs.KEY_START_LINE)),
                        cs.KEY_START_COL: _int(props.get(cs.KEY_START_COL)),
                    }
                    for (label, _uid), props in self.nodes.items()
                    if label in _GO_TYPE_LABELS
                    and (qn := _text(props.get(cs.KEY_QUALIFIED_NAME)) or "")
                    and prefix
                    and qn.startswith(prefix)
                ]
            case cs.CYPHER_ALL_FUNCTION_LOCATIONS:
                prefix = _text(params.get(cs.KEY_PROJECT_PREFIX)) if params else None
                return self._definition_location_rows(
                    prefix, cs.NodeLabel.FUNCTION.value
                )
            case cs.CYPHER_ALL_METHOD_LOCATIONS:
                prefix = _text(params.get(cs.KEY_PROJECT_PREFIX)) if params else None
                return self._definition_location_rows(prefix, cs.NodeLabel.METHOD.value)
            case django_routes.CYPHER_PREVIOUS:
                return self._django_exposes_handlers(params or {})
            case _:
                if query in _NOT_MODELLED:
                    return []
                # Fail CLOSED. An unemulated query answered [] is
                # indistinguishable from a genuinely empty result, so a test
                # can pass because a lookup silently returned nothing -- which
                # is how #1682's waiting-importer path went uncovered for a
                # whole release (issue #1716). A new query must be emulated
                # here, or named in _NOT_MODELLED with a reason.
                #
                # When you hit this, read it as "the double is missing a
                # case", not as a defect in the code under test. Some callers
                # catch a failed read and treat it as "cannot tell -> refuse"
                # (`_persisted_incomplete` does), so this assertion surfaces
                # as a REFUSAL from production rather than as an error naming
                # the double -- a real guard firing and a missing case here
                # look exactly alike from the test's side. Twice in one
                # session (PR #1835, PR #1547) that cost a wrong diagnosis
                # before the stack was read.
                raise AssertionError(
                    f"{type(self).__name__} does not emulate this query, and it "
                    f"is not in _NOT_MODELLED. Add a case or a reason:\n{query}"
                )

    def _definition_location_rows(
        self, prefix: str | None, target_label: str
    ) -> list[ResultRow]:
        """Rows for the Function/Method location rehydration queries.

        Both walk Module -[:DEFINES]-> ... to the definition; the Method form
        has one more hop through its container and returns `container_qn`.
        Shared so the two cannot drift apart in what counts as "in project".
        """
        if not prefix:
            return []
        rows: list[ResultRow] = []
        for from_label, from_val, rel, to_label, to_val in self.edges:
            if rel != cs.RelationshipType.DEFINES.value:
                continue
            if from_label != _MODULE_LABEL:
                continue
            module_qn = _text(from_val) or ""
            if not module_qn.startswith(prefix):
                continue
            if target_label == cs.NodeLabel.FUNCTION.value:
                if to_label != target_label:
                    continue
                pairs = [(None, (to_label, to_val))]
            else:
                # Module -DEFINES-> container -DEFINES_METHOD-> Method, read
                # from the container's own adjacency: scanning every edge per
                # container made this quadratic (issue #2116). A method
                # reached through several sites appears once, as in `edges`.
                pairs = [
                    (to_val, method)
                    for method in {
                        (m_label, m_val)
                        for _cl, _cv, m_rel, m_label, m_val, _site in self._out.get(
                            (to_label, to_val), ()
                        )
                        if m_rel == cs.RelationshipType.DEFINES_METHOD.value
                        and m_label == target_label
                    }
                ]
            for container_qn, node_id in pairs:
                props = self.nodes.get(node_id)
                if props is None:
                    continue
                row: ResultRow = {
                    cs.KEY_LABEL: node_id[0],
                    cs.KEY_QUALIFIED_NAME: _text(props.get(cs.KEY_QUALIFIED_NAME)),
                    cs.KEY_MODULE_QN: module_qn,
                    cs.KEY_START_LINE: _int(props.get(cs.KEY_START_LINE)),
                    cs.KEY_START_COL: _int(props.get(cs.KEY_START_COL)),
                    cs.KEY_NAME_START_LINE: _int(props.get(cs.KEY_NAME_START_LINE)),
                    cs.KEY_NAME_START_COL: _int(props.get(cs.KEY_NAME_START_COL)),
                }
                if container_qn is not None:
                    row[cs.KEY_CONTAINER_QN] = _text(container_qn)
                    row[cs.KEY_PATH] = _text(props.get(cs.KEY_PATH))
                rows.append(row)
        return rows

    def execute_write(self, query: str, params: PropertyDict | None = None) -> None:
        _require_bound_params(query, params)
        path = params.get(cs.KEY_PATH) if params else None
        if self._remove_node_keys(query, params or {}):
            return None
        match query:
            case topic_linking._SET_RULES if params:
                node = self.nodes.get((_PROJECT_LABEL, params[cs.KEY_PROJECT]))
                if node is not None:
                    node["_topic_bindings"] = params.get("bindings")
            case (
                topic_graph.CLEAR_PATHS
                | topic_graph.CLEAR_PROJECT
                | topic_linking._CLEAR_LINKS
                | topic_linking._STALE_DELIVERIES
            ):
                self._clear_messages(query, params or {})
            case topic_graph._ORPHANS:
                self._detach_delete(
                    {
                        node
                        for node in self.nodes
                        if self._is_topic(node)
                        and not any(
                            e[2]
                            in (
                                cs.RelationshipType.PUBLISHES_TO,
                                cs.RelationshipType.CONSUMES_FROM,
                            )
                            for e in self._in.get(node, ())
                        )
                    }
                )
            case cq.CYPHER_RECORD_PROJECT_SYNC if params:
                # MATCH, not MERGE: a project that is not there stays absent.
                project_key = (cs.NodeLabel.PROJECT.value, params[cs.KEY_PROJECT_NAME])
                if (project := self.nodes.get(project_key)) is not None:
                    project[cs.KEY_LAST_SYNCED_AT] = params[cs.KEY_LAST_SYNCED_AT]
                    if (frontend := params.get(cs.KEY_PYTHON_FRONTEND)) is not None:
                        project[cs.KEY_PYTHON_FRONTEND] = frontend
                    if failed := params.get(cs.KEY_CALL_PASS_FAILURES):
                        project[cs.KEY_CALL_PASS_FAILURES] = failed
                    else:
                        project.pop(cs.KEY_CALL_PASS_FAILURES, None)
            case cq.CYPHER_RELEASE_PROJECT_CLAIM:
                self._release_project_claim(params or {})
            case cs.CYPHER_CLEAR_UNRESOLVED_REFERENCES:
                # Modules with nothing unresolved this parse (issue #1568).
                raw_qns = params.get(cs.KEY_QNS) if params else None
                for qn in raw_qns if isinstance(raw_qns, list) else []:
                    node = self.nodes.get((_MODULE_LABEL, qn))
                    if node is not None:
                        node[cs.KEY_UNRESOLVED_REFERENCES] = []
            case cs.CYPHER_SET_UNRESOLVED_REFERENCES:
                # Each module's list, its names joined by `$separator` and
                # split again, replaced so a resolved name leaves it.
                self._set_unresolved_references(params or {})
            case cs.CYPHER_DELETE_MODULE:
                self._delete_module_subtree(
                    path,
                    _text(params.get(cs.KEY_PROJECT_NAME)) if params else None,
                    _text(params.get(cs.KEY_PROJECT_PREFIX)) if params else None,
                    params.get(cs.KEY_NESTED_PROJECTS) if params else None,
                )
            case cs.CYPHER_DELETE_FILE_DEFINITIONS:
                self._delete_module_subtree(
                    path,
                    _text(params.get(cs.KEY_PROJECT_NAME)) if params else None,
                    _text(params.get(cs.KEY_PROJECT_PREFIX)) if params else None,
                    params.get(cs.KEY_NESTED_PROJECTS) if params else None,
                    by_path=True,
                )
            case cs.CYPHER_DELETE_MODULES:
                self._delete_module_subtrees(params or {})
            case cs.CYPHER_DELETE_METHODS:
                raw_qns = params.get(cs.KEY_QNS) if params else None
                self._detach_delete(
                    {
                        (cs.NodeLabel.METHOD.value, qn)
                        for qn in (raw_qns if isinstance(raw_qns, list) else [])
                    }
                )
            case cs.CYPHER_DELETE_FILE:
                # Mirrors the real query: File/Folder delete keys on the
                # absolute path (issue #897).
                self._detach_delete(
                    self._nodes_at_path(_FILE_LABEL, path, key=cs.KEY_ABSOLUTE_PATH)
                )
            case cs.CYPHER_DELETE_FOLDER:
                self._detach_delete(
                    self._nodes_at_path(_FOLDER_LABEL, path, key=cs.KEY_ABSOLUTE_PATH)
                )
            case cq.CYPHER_RELEASE_FOLDER:
                self._release_entry(
                    params or {}, _FOLDER_LABEL, cs.RelationshipType.CONTAINS_FOLDER
                )
            case cq.CYPHER_RELEASE_FILE:
                self._release_entry(
                    params or {}, _FILE_LABEL, cs.RelationshipType.CONTAINS_FILE
                )
            case cq.CYPHER_DELETE_UNCLAIMED_FOLDER | cq.CYPHER_DELETE_UNCLAIMED_FILE:
                label = (
                    _FILE_LABEL
                    if query == cq.CYPHER_DELETE_UNCLAIMED_FILE
                    else _FOLDER_LABEL
                )
                entries = self._nodes_at_path(label, path, key=cs.KEY_ABSOLUTE_PATH)
                project_name = params.get(cs.KEY_PROJECT_NAME) if params else None
                self._detach_delete(
                    {
                        entry
                        for entry in entries
                        if not self._claimed_elsewhere(entry, project_name)
                    }
                )
            case cs.CYPHER_DELETE_PACKAGE_BY_QN:
                self._detach_delete(self._scoped_packages(params or {}))
            case cs.CYPHER_DELETE_PACKAGE:
                self._detach_delete(
                    self._nodes_at_path(_PACKAGE_LABEL, path, key=cs.KEY_ABSOLUTE_PATH)
                )
            case cq.CYPHER_RETIRE_PROJECT:
                self._retire_project(
                    params.get(cs.KEY_PROJECT_NAME) if params else None,
                    _str(params.get(cs.KEY_PROJECT_PREFIX)) if params else "",
                )
            case cs.CYPHER_DELETE_ORPHAN_EXTERNAL_MODULES:
                self._delete_orphan_external_modules()
            case cs.CYPHER_DELETE_PROJECT_DEPENDENCIES:
                self._delete_project_dependencies(
                    params.get(cs.KEY_PROJECT_NAME) if params else None
                )
            case cs.CYPHER_DELETE_ORPHAN_EXTERNAL_PACKAGES:
                self._detach_delete(
                    {
                        node
                        for node in self.nodes
                        if node[0] == _EXTERNAL_PACKAGE_LABEL and not self._in.get(node)
                    }
                )
            case cq.CYPHER_CHECK_DELETE_FINDINGS:
                self._delete_check_findings(params or {})
            case cq.CYPHER_CHECK_DELETE_SHARED_NODES:
                self._delete_created_shared_nodes(params or {})
            case django_routes.CYPHER_DROP:
                self._drop_django_exposes(params or {})
            case _:
                return None

    def _is_django_exposes_edge(self, edge: _EdgeKey) -> bool:
        if edge[2] != cs.RelationshipType.EXPOSES.value or edge[3] != _RESOURCE_LABEL:
            return False
        if self.nodes.get((edge[3], edge[4]), {}).get("kind") != "ENDPOINT":
            return False
        return self.edge_props.get(edge, {}).get(django_routes.ORIGIN) is True

    def _django_exposes_handlers(self, params: PropertyDict) -> list[ResultRow]:
        prefix = _text(params.get(cs.KEY_PROJECT_PREFIX))
        if not prefix:
            return []
        handlers = {
            qn
            for edge in self.keyed_edges
            if self._is_django_exposes_edge(edge)
            and isinstance(
                qn := self.nodes.get((edge[0], edge[1]), {}).get(cs.KEY_QUALIFIED_NAME)
                or edge[1],
                str,
            )
            and qn.startswith(prefix)
        }
        return [{cs.KEY_QUALIFIED_NAME: qn} for qn in sorted(handlers)]

    def _drop_django_exposes(self, params: PropertyDict) -> None:
        raw_qns = params.get(cs.KEY_QNS)
        qns = (
            {qn for qn in raw_qns if isinstance(qn, str)}
            if isinstance(raw_qns, list)
            else set()
        )
        if not qns:
            return
        doomed = [
            edge
            for edge in self.keyed_edges
            if self._is_django_exposes_edge(edge)
            and (
                self.nodes.get((edge[0], edge[1]), {}).get(cs.KEY_QUALIFIED_NAME)
                or edge[1]
            )
            in qns
        ]
        for edge in doomed:
            self.edge_props.pop(edge, None)
            self._out.get((edge[0], edge[1]), set()).discard(edge)
            self._in.get((edge[3], edge[4]), set()).discard(edge)

    # --- isolated check capture (issue #1718) --------------------------------

    def _check_scope_seeds(self, params: PropertyDict) -> set[_NodeId]:
        # The production query's entry points: project-scoped Modules at the
        # paths and the path-keyed nodes at the absolute paths.
        raw_paths = params.get(cs.CYPHER_PARAM_PATHS)
        paths = set(raw_paths) if isinstance(raw_paths, list) else set()
        raw_absolute = params.get(cs.CYPHER_PARAM_ABSOLUTE_PATHS)
        absolute = set(raw_absolute) if isinstance(raw_absolute, list) else set()
        project = _str(params.get(cs.KEY_PROJECT_NAME))
        prefix = _str(params.get(cs.KEY_PROJECT_PREFIX))
        seeds: set[_NodeId] = set()
        for node_id, props in self.nodes.items():
            label, _uid = node_id
            qn = _str(props.get(cs.KEY_QUALIFIED_NAME))
            scoped_module = (
                label == _MODULE_LABEL
                and props.get(cs.KEY_PATH) in paths
                and (qn == project or qn.startswith(prefix))
            )
            path_node = (
                label in _CHECK_PATH_LABELS
                and props.get(cs.KEY_ABSOLUTE_PATH) in absolute
            )
            if scoped_module or path_node:
                seeds.add(node_id)
        return seeds

    def _check_scope(self, params: PropertyDict) -> set[_NodeId]:
        # The seeds walked through the subtree relations exactly as the
        # delete walks them.
        scope = self._check_scope_seeds(params)
        frontier = list(scope)
        while frontier:
            node = frontier.pop()
            for _fl, _fv, rel_type, to_label, to_val, _site in self._out.get(node, ()):
                child = (to_label, to_val)
                # `child in self.nodes` because this store accepts an edge
                # without requiring its endpoints to exist, so an edge can
                # outlive the node it points at. A real graph cannot hold
                # that, and reading such a child would raise KeyError in
                # the scope-node branch (CodeRabbit, #1718).
                if (
                    rel_type in _MODULE_SUBTREE_RELS
                    and child not in scope
                    and child in self.nodes
                ):
                    scope.add(child)
                    frontier.append(child)
        return scope

    def _check_end_fields(self, node_id: _NodeId, prefix: str = "") -> ResultRow:
        # The three key fields the production query returns for an end; an
        # edge to a node never emitted (the emulator keeps such edges) still
        # answers with its own key, as the real MERGE would have matched it.
        label, uid = node_id
        props = self.nodes.get(node_id)
        fields: ResultRow = {prefix + cs.KEY_LABEL: label}
        for key in _CHECK_KEY_FIELDS:
            value = props.get(key) if props is not None else None
            if value is None and cs.NODE_UNIQUE_CONSTRAINTS.get(label) == key:
                value = uid
            fields[prefix + key] = _result(value)
        return fields

    def _check_project_io_links(self, params: PropertyDict) -> list[ResultRow]:
        # A FLOWS_TO / RESOLVES_TO edge on a Resource one of the project's
        # own (non-Resource) nodes touches, its root module included and a
        # registered project nested under its prefix left out.
        prefix = _str(params.get(cs.KEY_PROJECT_PREFIX))
        name = _str(params.get(cs.KEY_PROJECT_NAME))
        nested = {
            _str(uid)
            for label, uid in self.nodes
            if label == _PROJECT_LABEL and _str(uid).startswith(prefix)
        }
        resource = cs.NodeLabel.RESOURCE.value
        touched: set[_NodeId] = set()
        for fl, fv, _rel, tl, tv in self.edges:
            for (rl, rv), (ol, ov) in (((fl, fv), (tl, tv)), ((tl, tv), (fl, fv))):
                if rl != resource or ol == resource:
                    continue
                qn = self.nodes.get((ol, ov), {}).get(cs.KEY_QUALIFIED_NAME)
                if (
                    isinstance(qn, str)
                    and (qn == name or qn.startswith(prefix))
                    and not _shadowed_by_longer_owner(qn, nested)
                ):
                    touched.add((rl, rv))
        io = {cs.RelationshipType.FLOWS_TO.value, cs.RelationshipType.RESOLVES_TO.value}
        found = next(
            (
                rel
                for fl, fv, rel, tl, tv in sorted(self.edges, key=str)
                if rel in io and ((fl, fv) in touched or (tl, tv) in touched)
            ),
            None,
        )
        return [] if found is None else [{cs.KEY_REL: found}]

    def _check_scope_edges(self, params: PropertyDict) -> list[ResultRow]:
        rows: list[ResultRow] = []
        for node in sorted(self._check_scope(params), key=lambda n: (n[0], _str(n[1]))):
            touching = [(edge, True) for edge in self._out.get(node, ())] + [
                (edge, False) for edge in self._in.get(node, ())
            ]
            for edge, outgoing in touching:
                from_label, from_val, rel_type, to_label, to_val, _site = edge
                far = (to_label, to_val) if outgoing else (from_label, from_val)
                row = self._check_end_fields(node)
                row.update(self._check_end_fields(far, cs.FAR_END_PREFIX))
                row[cs.KEY_REL] = rel_type
                row[cs.KEY_OUTGOING] = outgoing
                row[cs.KEY_PROPS] = _result_props(self.edge_props.get(edge, {}))
                far_props = self.nodes.get(far)
                row[cs.KEY_FAR_PROPS] = (
                    _result_props(far_props)
                    if far[0] in _CHECK_FAR_PROP_LABELS and far_props is not None
                    else None
                )
                rows.append(row)
        return rows

    @staticmethod
    def _node_addressed_by(
        query: str, params: PropertyDict, builder: Callable[[str, str], str]
    ) -> _NodeId | None:
        # The per-node queries are generated per label, so they are
        # recognised by being exactly a builder's output for one label with
        # a unique key, not matched against a constant.
        for label, key in cs.NODE_UNIQUE_CONSTRAINTS.items():
            if query == builder(label, key):
                return (label, params.get(cs.KEY_ID))
        return None

    def _remove_node_keys(self, query: str, params: PropertyDict) -> bool:
        for label, key in cs.NODE_UNIQUE_CONSTRAINTS.items():
            prefix = cq.build_node_props_query(label, key).split(" RETURN ")[0]
            if not query.startswith(prefix + " REMOVE "):
                continue
            names = re.findall(r"n\.`([^`]+)`", query[len(prefix) :])
            props = self.nodes.get((label, params.get(cs.KEY_ID)))
            if props is not None:
                for name in names:
                    props.pop(name, None)
            return True
        return False

    def _delete_created_shared_nodes(self, params: PropertyDict) -> None:
        # The shared nodes the isolated check created, by key (#1718).
        labels = params.get(cs.CYPHER_PARAM_LABELS)
        names = params.get(cs.CYPHER_PARAM_QUALIFIED_NAMES)
        created = {
            (_str(label), name)
            for label, name in zip(
                labels if isinstance(labels, list) else [],
                names if isinstance(names, list) else [],
                strict=False,
            )
        }
        self._detach_delete(created & set(self.nodes))

    def _delete_check_findings(self, params: PropertyDict) -> None:
        raw_paths = params.get(cs.CYPHER_PARAM_PATHS)
        paths = set(raw_paths) if isinstance(raw_paths, list) else set()
        raw_keep = params.get(cs.CYPHER_PARAM_KEEP)
        keep = set(raw_keep) if isinstance(raw_keep, list) else set()
        # Project-scoped, as the real query is: `$paths` are repo-relative
        # and a sibling project in the shared graph can hold the same one.
        project = _str(params.get(cs.KEY_PROJECT_NAME))
        prefix = _str(params.get(cs.KEY_PROJECT_PREFIX))
        self._detach_delete(
            {
                (label, uid)
                for (label, uid), props in self.nodes.items()
                if label in _CHECK_FINDING_LABELS
                and props.get(cs.KEY_PATH) in paths
                and uid not in keep
                and (_str(uid) == project or _str(uid).startswith(prefix))
            }
        )

    def _matched_edges(self, rel_type: str) -> list[tuple[_NodeId, _NodeId]]:
        # Both ends of every `rel_type` edge whose two nodes exist, in a
        # stable order. This double keeps an edge written to a node it never
        # saw; a MATCH in the real store does not.
        edges = sorted((e for e in self.keyed_edges if e[2] == rel_type), key=repr)
        return [
            ((from_label, from_val), (to_label, to_val))
            for from_label, from_val, _rel, to_label, to_val, _site in edges
            if (from_label, from_val) in self.nodes and (to_label, to_val) in self.nodes
        ]

    def _qn_of(self, node_id: _NodeId) -> str:
        return _str(self.nodes[node_id].get(cs.KEY_QUALIFIED_NAME))

    def _implements_rows(self, prefix: str) -> list[ResultRow]:
        rows: list[ResultRow] = []
        for child, base in self._matched_edges(cs.RelationshipType.IMPLEMENTS.value):
            child_qn, base_qn = self._qn_of(child), self._qn_of(base)
            if child_qn.startswith(prefix) and child_qn and base_qn:
                rows.append({cs.KEY_CHILD_QN: child_qn, cs.KEY_BASE_QN: base_qn})
        return rows

    def _rust_override_rows(self, prefix: str) -> list[ResultRow]:
        method_label = cs.NodeLabel.METHOD.value
        rows: list[ResultRow] = []
        for method, base in self._matched_edges(cs.RelationshipType.OVERRIDES.value):
            method_qn = self._qn_of(method)
            if (
                method[0] == method_label
                and base[0] == method_label
                and method_qn.startswith(prefix)
                and _str(self.nodes[method].get(cs.KEY_PATH)).endswith(cs.EXT_RS)
            ):
                rows.append(
                    {cs.KEY_FROM_QN: method_qn, cs.KEY_TO_QN: self._qn_of(base)}
                )
        return rows

    def _rust_required_trait_rows(self, prefix: str) -> list[ResultRow]:
        traits: set[str] = set()
        for trait, method in self._matched_edges(
            cs.RelationshipType.DEFINES_METHOD.value
        ):
            trait_qn = self._qn_of(trait)
            if (
                trait[0] == cs.NodeLabel.INTERFACE.value
                and method[0] == cs.NodeLabel.METHOD.value
                and trait_qn.startswith(prefix)
                and _str(self.nodes[trait].get(cs.KEY_PATH)).endswith(cs.EXT_RS)
                and cs.KEY_AST_FINGERPRINT not in self.nodes[method]
            ):
                traits.add(trait_qn)
        return [{cs.KEY_QUALIFIED_NAME: qn} for qn in sorted(traits)]

    def _trace_edge_rows(self, paths: set[str], prefix: str) -> list[ResultRow]:
        touching: set[_EdgeKey] = set()
        for node_id, props in self.nodes.items():
            if props.get(cs.KEY_PATH) in paths:
                touching.update(self._in.get(node_id, ()))
                touching.update(self._out.get(node_id, ()))
        rows: list[ResultRow] = []
        for edge in sorted(touching, key=repr):
            from_label, from_val, rel_type, to_label, to_val, _site = edge
            props = self.edge_props.get(edge, {})
            caller = self.nodes.get((from_label, from_val))
            callee = self.nodes.get((to_label, to_val))
            if (
                rel_type != cs.RelationshipType.CALLS.value
                or props.get(cs.TRACE_PROP_DYNAMIC) is not True
                or caller is None
                or callee is None
                or not _str(from_val).startswith(prefix)
                or not _str(to_val).startswith(prefix)
            ):
                continue
            rows.append(
                {
                    cs.KEY_FROM_LABEL: from_label,
                    cs.KEY_FROM_QN: _text(from_val),
                    cs.KEY_FROM_PATH: _text(caller.get(cs.KEY_PATH)),
                    cs.KEY_FROM_HASH: _text(caller.get(cs.KEY_ANCHOR_HASH)),
                    cs.KEY_TO_LABEL: to_label,
                    cs.KEY_TO_QN: _text(to_val),
                    cs.KEY_TO_PATH: _text(callee.get(cs.KEY_PATH)),
                    cs.KEY_TO_HASH: _text(callee.get(cs.KEY_ANCHOR_HASH)),
                    cs.KEY_PROPS: _result_props(props),
                }
            )
        return rows

    def _document_links_to(self, doc_id: _NodeId, absolute: str) -> bool:
        # The document or any section under it links to the File: a link
        # starts at its innermost section (issue #2458).
        stack = [doc_id]
        while stack:
            for edge in self._out.get(stack.pop(), ()):
                if edge[2] == cs.RelationshipType.CONTAINS_SECTION.value:
                    stack.append((edge[3], edge[4]))
                elif (
                    edge[2] == cs.RelationshipType.LINKS_TO.value
                    and edge[3] == _FILE_LABEL
                    and _str(edge[4]) == absolute
                ):
                    return True
        return False

    def _inbound_edge_rows(
        self, params: PropertyDict, *, by_path: bool = False
    ) -> list[ResultRow]:
        raw_paths = params.get(cs.CYPHER_PARAM_PATHS)
        changed: set[str] = set(raw_paths) if isinstance(raw_paths, list) else set()
        # Mirrors the real query: the edges into what the module delete is
        # about to take, this project's modules at those paths and their
        # subtrees, not every node at a path (#2918).
        targets = self._module_subtrees(params, by_path=by_path)
        inbound: list[ResultRow] = []
        for edge in (e for t in targets for e in self._in.get(t, ())):
            from_label, from_val, rel_type, to_label, to_val, _site = edge
            if rel_type not in _INBOUND_DEPENDENT_RELS:
                continue
            caller = self.nodes.get((from_label, from_val))
            if caller is None:
                continue
            caller_path = caller.get(cs.KEY_PATH)
            if caller_path in changed:
                continue
            inbound.append(
                {
                    cs.KEY_CALLER_LABEL: from_label,
                    cs.KEY_CALLER_QN: _text(from_val),
                    cs.KEY_REL: rel_type,
                    cs.KEY_TARGET_LABEL: to_label,
                    cs.KEY_TARGET_QN: _text(to_val),
                    cs.KEY_CALLER_PATH: _text(caller_path),
                    # The restore re-emits the edge with its own
                    # properties (its site, issue #1522).
                    cs.KEY_PROPS: _result_props(self.edge_props.get(edge, {})),
                }
            )
        return inbound

    def _interface_rows(self, query: str, params: PropertyDict) -> list[ResultRow]:
        # The three reads the interface skip makes (issue #2531).
        if query == cs.CYPHER_INTERFACE_FINGERPRINTS:
            return self._interface_fingerprint_rows(params)
        if query == cs.CYPHER_INTERFACE_FLOW_SOURCE_PATHS:
            return self._interface_flow_source_rows(params)
        return self._interface_boundary_rows(params)

    def _interface_flow_source_rows(self, params: PropertyDict) -> list[ResultRow]:
        """CYPHER_INTERFACE_FLOW_SOURCE_PATHS: the `$paths` holding a node
        that starts a CALLS edge carrying `via_param`."""
        raw_paths = params.get(cs.CYPHER_PARAM_PATHS)
        paths = set(raw_paths) if isinstance(raw_paths, list) else set()
        return [
            {
                cs.KEY_PATH: path,
                cs.KEY_QUALIFIED_NAME: _text(props.get(cs.KEY_QUALIFIED_NAME)),
            }
            for node, props in self.nodes.items()
            if isinstance(path := props.get(cs.KEY_PATH), str)
            and path in paths
            and any(
                edge[2] == cs.RelationshipType.CALLS
                and self.edge_props.get(edge, {}).get(cs.KEY_VIA_PARAM) is not None
                for edge in self._out.get(node, ())
            )
        ]

    def _interface_fingerprint_rows(self, params: PropertyDict) -> list[ResultRow]:
        """CYPHER_INTERFACE_FINGERPRINTS: the Modules at `$paths` under the
        project (its root module's qn is the bare project name)."""
        raw_paths = params.get(cs.CYPHER_PARAM_PATHS)
        paths = set(raw_paths) if isinstance(raw_paths, list) else set()
        prefix = _str(params.get(cs.KEY_PROJECT_PREFIX))
        project = _str(params.get(cs.KEY_PROJECT_NAME))
        rows: list[ResultRow] = []
        for (label, _uid), props in self.nodes.items():
            qn = _str(props.get(cs.KEY_QUALIFIED_NAME))
            if (
                label == _MODULE_LABEL
                and props.get(cs.KEY_PATH) in paths
                and (qn == project or qn.startswith(prefix))
            ):
                rows.append(
                    {
                        cs.KEY_PATH: _text(props.get(cs.KEY_PATH)),
                        cs.KEY_QUALIFIED_NAME: qn,
                        cs.KEY_INTERFACE_FINGERPRINT: _text(
                            props.get(cs.KEY_INTERFACE_FINGERPRINT)
                        ),
                    }
                )
        return rows

    def _interface_boundary_rows(self, params: PropertyDict) -> list[ResultRow]:
        """CYPHER_INTERFACE_BOUNDARY_EDGES: every edge, either direction,
        between a node at `$paths` and a node at `$callers`."""
        raw_paths = params.get(cs.CYPHER_PARAM_PATHS)
        raw_callers = params.get(cs.CYPHER_PARAM_CALLERS)
        paths = set(raw_paths) if isinstance(raw_paths, list) else set()
        callers = set(raw_callers) if isinstance(raw_callers, list) else set()
        rows: list[ResultRow] = []
        for inner, inner_props in self.nodes.items():
            if inner_props.get(cs.KEY_PATH) not in paths:
                continue
            touching = [(edge, False) for edge in self._out.get(inner, ())] + [
                (edge, True) for edge in self._in.get(inner, ())
            ]
            for edge, inbound in touching:
                from_label, from_val, rel_type, to_label, to_val, _site = edge
                outer = (from_label, from_val) if inbound else (to_label, to_val)
                outer_path = (self.nodes.get(outer) or {}).get(cs.KEY_PATH)
                if outer_path not in callers:
                    continue
                rows.append(
                    {
                        cs.KEY_CALLER_PATH: _text(outer_path),
                        cs.KEY_CALLER_LABEL: outer[0],
                        cs.KEY_REL: rel_type,
                        cs.KEY_INBOUND: inbound,
                        cs.KEY_TARGET_PATH: _text(inner_props.get(cs.KEY_PATH)),
                        cs.KEY_TARGET_LABEL: inner[0],
                        cs.KEY_TARGET_QN: _text(inner_props.get(cs.KEY_QUALIFIED_NAME)),
                    }
                )
        return rows

    def _linking_document_rows(self, params: PropertyDict) -> list[ResultRow]:
        # CYPHER_LINKING_DOCUMENT_PATHS (issue #2458): documents whose links
        # end at a node of a re-indexed path, with that node's label and path.
        raw_paths = params.get(cs.CYPHER_PARAM_PATHS)
        paths = set(raw_paths) if isinstance(raw_paths, list) else set()
        prefix = _str(params.get(cs.KEY_PROJECT_PREFIX))
        found: set[tuple[str, str, str]] = set()
        for from_label, from_val, rel_type, to_label, to_val, _site in self._edges_into(
            paths
        ):
            if rel_type != cs.RelationshipType.LINKS_TO.value:
                continue
            source = self.nodes.get((from_label, from_val))
            target = self.nodes.get((to_label, to_val))
            if source is None or target is None:
                continue
            source_path = source.get(cs.KEY_PATH)
            if (
                not isinstance(source_path, str)
                or source_path in paths
                or not _str(from_val).startswith(prefix)
            ):
                continue
            found.add((source_path, to_label, _str(target.get(cs.KEY_PATH))))
        return [
            {
                cs.KEY_CALLER_PATH: source_path,
                cs.KEY_TARGET_LABEL: label,
                cs.KEY_TARGET_PATH: path,
            }
            for source_path, label, path in sorted(found)
        ]

    def _package_uri_import_rows(self, params: PropertyDict) -> list[ResultRow]:
        # CYPHER_PACKAGE_URI_IMPORTS (issue #3278 review): the IMPORTS edges
        # written for a URI under the given scheme, with where each went.
        prefix = _str(params.get(cs.KEY_PROJECT_PREFIX))
        uri_prefix = _str(params.get(cs.CYPHER_PARAM_URI_PREFIX))
        found: set[tuple[str, str, str, str]] = set()
        if not prefix or not uri_prefix:
            return []
        for edge in self.keyed_edges:
            from_label, from_val, rel_type, _to_label, to_val, _site = edge
            if rel_type != cs.RelationshipType.IMPORTS.value:
                continue
            importer = self.nodes.get((from_label, from_val))
            uri = _str(self.edge_props.get(edge, {}).get(cs.KEY_IMPORTED_NAME))
            if importer is None or not uri.startswith(uri_prefix):
                continue
            path = _str(importer.get(cs.KEY_PATH))
            if path and _str(from_val).startswith(prefix):
                found.add((path, _str(from_val), uri, _str(to_val)))
        return [
            {
                cs.KEY_CALLER_PATH: path,
                cs.KEY_FROM_QN: from_qn,
                cs.KEY_IMPORTED_NAME: uri,
                cs.KEY_TO_QN: to_qn,
            }
            for path, from_qn, uri, to_qn in sorted(found)
        ]

    def _lean_module_rows(self, params: PropertyDict) -> list[ResultRow]:
        # CYPHER_LEAN_MODULES: every Lean module, by path, whose imports a
        # lakefile added or removed can change.
        prefix = _str(params.get(cs.KEY_PROJECT_PREFIX))
        if not prefix:
            return []
        found: set[tuple[str, str]] = set()
        for (label, uid), props in self.nodes.items():
            if label != _MODULE_LABEL or not _str(uid).startswith(prefix):
                continue
            path = _str(props.get(cs.KEY_PATH))
            if path.endswith(cs.EXT_LEAN):
                found.add((path, _str(uid)))
        return [
            {cs.KEY_CALLER_PATH: path, cs.KEY_QUALIFIED_NAME: qn}
            for path, qn in sorted(found)
        ]

    def _broken_link_rows(self, params: PropertyDict) -> list[ResultRow]:
        # CYPHER_BROKEN_LINK_DOCUMENTS (issue #2458): emulated rather than left
        # to fall through, since an unanswered query returns [] here, which
        # reads as "no document waits" and would let a test pass against a
        # lookup that never ran.
        prefix = _str(params.get(cs.KEY_PROJECT_PREFIX))
        rows: list[ResultRow] = []
        for (label, uid), props in self.nodes.items():
            if label != _MODULE_LABEL:
                continue
            path = _text(props.get(cs.KEY_PATH))
            links = props.get(cs.KEY_BROKEN_LINKS)
            if not path or not _str(props.get(cs.KEY_QUALIFIED_NAME, uid)).startswith(
                prefix
            ):
                continue
            if isinstance(links, list) and links:
                rows.append(
                    {cs.KEY_CALLER_PATH: path, cs.KEY_BROKEN_LINKS: list(links)}
                )
        return rows

    def _module_import_edge_tuple(
        self,
        edge: tuple[str, PropertyValue, str, str, PropertyValue, tuple[object, ...]],
        project_name: str,
        prefix: str,
    ) -> tuple[str, str, str | None, str | None, str | None] | None:
        from_label, from_val, rel_type, to_label, to_val, _site = edge
        if (
            rel_type != cs.RelationshipType.IMPORTS.value
            or from_label != _MODULE_LABEL
            or to_label != _MODULE_LABEL
        ):
            return None
        caller = self.nodes.get((from_label, from_val))
        target = self.nodes.get((to_label, to_val))
        if caller is None or target is None:
            return None
        caller_path = caller.get(cs.KEY_PATH)
        target_path = target.get(cs.KEY_PATH)
        from_qn = str(_text(from_val))
        to_qn = str(_text(to_val))
        if not (
            isinstance(caller_path, str)
            and isinstance(target_path, str)
            and _in_project(from_qn, project_name, prefix)
            and _in_project(to_qn, project_name, prefix)
        ):
            return None
        props = self.edge_props.get(edge, {})
        return (
            caller_path,
            target_path,
            _opt_str(props.get(cs.KEY_ALIAS)),
            _opt_str(props.get(cs.KEY_IMPORTED_NAME)),
            _opt_str(props.get(cs.KEY_IMPORT_SCOPE)),
        )

    def _python_module_importer_rows(
        self, paths: set[str], project_name: str, prefix: str
    ) -> list[ResultRow]:
        """CYPHER_PYTHON_MODULE_IMPORTERS: Module-IMPORTS->Module rows into `paths`."""
        rows: set[tuple[str, str, str | None, str | None, str | None]] = set()
        for edge in self._edges_into(paths):
            if (
                entry := self._module_import_edge_tuple(edge, project_name, prefix)
            ) is not None:
                rows.add(entry)
        return [
            {
                cs.KEY_CALLER_PATH: caller_path,
                cs.KEY_TARGET_PATH: target_path,
                cs.KEY_ALIAS: alias,
                cs.KEY_IMPORTED_NAME: imported_name,
                cs.KEY_IMPORT_SCOPE: scope,
            }
            for caller_path, target_path, alias, imported_name, scope in sorted(
                rows,
                key=lambda r: (r[0], r[1], r[2] or "", r[3] or "", r[4] or ""),
            )
        ]

    def _python_shadowed_reexporter_rows(
        self, project_name: str, prefix: str
    ) -> list[ResultRow]:
        """CYPHER_PYTHON_SHADOWED_REEXPORTERS: Modules with shadowed runtime re-exports."""
        entries: list[tuple[str, list[ResultScalar]]] = []
        for (label, qn), props in self.nodes.items():
            if label != cs.NodeLabel.MODULE.value or not isinstance(qn, str):
                continue
            if qn != project_name and not qn.startswith(prefix):
                continue
            path = props.get(cs.KEY_PATH)
            reexports = props.get(cs.KEY_PYTHON_RUNTIME_REEXPORTS)
            if (
                isinstance(path, str)
                and path
                and isinstance(reexports, list)
                and reexports
            ):
                entries.append((path, list(reexports)))
        rows: list[ResultRow] = []
        for path, reexports in sorted(entries, key=lambda item: item[0]):
            rows.append(
                {
                    cs.KEY_CALLER_PATH: path,
                    cs.CYPHER_KEY_REEXPORTS: reexports,
                }
            )
        return rows

    def _module_paths_by_qn_rows(self, qns: set[str]) -> list[ResultRow]:
        """CYPHER_MODULE_PATHS_BY_QN: Module qualified_name -> path lookup."""
        rows: list[ResultRow] = []
        for qn in sorted(qns):
            props = self.nodes.get((cs.NodeLabel.MODULE.value, qn))
            if props is None:
                continue
            path = props.get(cs.KEY_PATH)
            if isinstance(path, str) and path:
                rows.append({cs.KEY_QUALIFIED_NAME: qn, cs.KEY_PATH: path})
        return rows

    def _flow_node_rows(self, prefix: str) -> list[ResultRow]:
        """CYPHER_FLOW_NODES: each of the project's nodes with a path, by an
        id the references name it by, with its path and name."""
        return [
            {
                cs.KEY_NODE_ID: _node_ref(label, uid),
                cs.KEY_PATH: _result(props.get(cs.KEY_PATH)),
                cs.KEY_NAME: _result(props.get(cs.KEY_NAME)),
            }
            for (label, uid), props in self.nodes.items()
            if props.get(cs.KEY_PATH) is not None and str(_text(uid)).startswith(prefix)
        ]

    def _flow_file_pairs(
        self, prefix: str, longer_project_prefixes: set[str] | None = None
    ) -> list[ResultRow]:
        longer = longer_project_prefixes or set()
        pairs = {
            (source, target)
            for fl, fv, rel, tl, tv, _site in self.keyed_edges
            if rel == cs.RelationshipType.FLOWS_TO
            and str(fv).startswith(prefix)
            and str(tv).startswith(prefix)
            and not _shadowed_by_longer_owner(str(fv), longer)
            and not _shadowed_by_longer_owner(str(tv), longer)
            and (source := _text(self.nodes.get((fl, fv), {}).get(cs.KEY_PATH)))
            and (target := _text(self.nodes.get((tl, tv), {}).get(cs.KEY_PATH)))
            and source != target
        }
        return [
            {cs.KEY_PATH: source, cs.KEY_TARGET_PATH: target}
            for source, target in sorted(pairs)
        ]

    def _flow_reference_rows(self, prefix: str) -> list[ResultRow]:
        """CYPHER_FLOW_REFERENCES: CYPHER_AFFECTED_CALLER_PATHS's edges out
        of the project's nodes, by the ids `_flow_node_rows` gives their
        ends."""
        found = {
            (_node_ref(from_label, from_val), _node_ref(to_label, to_val))
            for (from_label, from_val), edges in self._out.items()
            if str(_text(from_val)).startswith(prefix)
            for _fl, _fv, rel_type, to_label, to_val, _site in edges
            if rel_type in _AFFECTED_CALLER_RELS
        }
        return [
            {cs.KEY_FROM_ID: from_id, cs.KEY_TO_ID: to_id}
            for from_id, to_id in sorted(found)
        ]

    def _flow_definition_rows(self, prefix: str) -> list[ResultRow]:
        """CYPHER_FLOW_DEFINITIONS: the path and name of each function,
        method or class."""
        rows: set[tuple[str, str]] = set()
        for (label, uid), props in self.nodes.items():
            path = props.get(cs.KEY_PATH)
            name = props.get(cs.KEY_NAME)
            if (
                label in _FLOW_CALLABLE_LABELS
                and isinstance(path, str)
                and isinstance(name, str)
                and str(_text(uid)).startswith(prefix)
            ):
                rows.add((path, name))
        return [{cs.KEY_PATH: path, cs.KEY_NAME: name} for path, name in sorted(rows)]

    def _flow_callable_name_rows(self, prefix: str) -> list[ResultRow]:
        """CYPHER_FLOW_CALLABLES: the name of each function, method or
        class."""
        found: set[str] = set()
        for (label, uid), props in self.nodes.items():
            path = props.get(cs.KEY_PATH)
            name = props.get(cs.KEY_NAME)
            if (
                label in _FLOW_CALLABLE_LABELS
                and isinstance(path, str)
                and isinstance(name, str)
                and str(_text(uid)).startswith(prefix)
            ):
                found.add(name)
        return [{cs.KEY_NAME: name} for name in sorted(found)]

    def _edges_into(self, paths: set[str]) -> list[_EdgeKey]:
        # Every edge whose TARGET node lives at one of `paths`, through the
        # inbound index: the store answers a path-scoped query with an index
        # lookup, not a scan of every edge.
        found: list[_EdgeKey] = []
        for node_id, props in self.nodes.items():
            if props.get(cs.KEY_PATH) in paths:
                found.extend(self._in.get(node_id, ()))
        return found

    def _repo_path_rows(self, label: str, params: PropertyDict) -> list[ResultRow]:
        root = _text(params.get(cs.KEY_REPO_ROOT))
        prefix = _text(params.get(cs.KEY_REPO_PREFIX))
        return [
            row
            for row in self._path_rows(label)
            if isinstance(key := row.get(cs.KEY_ABSOLUTE_PATH), str)
            and (key == root or (prefix is not None and key.startswith(prefix)))
        ]

    def _file_container_edges(self) -> list[tuple[_NodeId, _NodeId]]:
        return [
            ((edge[0], edge[1]), (edge[3], edge[4]))
            for edges in self._out.values()
            for edge in edges
            if edge[2] == cs.RelationshipType.CONTAINS_FILE and edge[3] == _FILE_LABEL
        ]

    def _project_outside_file_keys(self, params: PropertyDict) -> list[ResultRow]:
        name = _text(params.get(cs.KEY_PROJECT_NAME))
        root = _text(params.get(cs.KEY_REPO_ROOT))
        prefix = _text(params.get(cs.KEY_REPO_PREFIX)) or ""

        def _in_repo(key: str | None) -> bool:
            return key is not None and (key == root or key.startswith(prefix))

        rows: dict[str, ResultRow] = {}
        for container, file_id in self._file_container_edges():
            props = self.nodes.get(container, {})
            ours = (
                container[0] == cs.NodeLabel.PROJECT and props.get(cs.KEY_NAME) == name
            ) or _in_repo(_text(props.get(cs.KEY_ABSOLUTE_PATH)))
            file_props = self.nodes.get(file_id, {})
            key = _text(file_props.get(cs.KEY_ABSOLUTE_PATH))
            if ours and key is not None and not _in_repo(key):
                rows[key] = {
                    cs.KEY_PATH: _text(file_props.get(cs.KEY_PATH)),
                    cs.KEY_ABSOLUTE_PATH: key,
                }
        return list(rows.values())

    def _file_containers(self, params: PropertyDict) -> list[ResultRow]:
        raw = params.get(cs.CYPHER_PARAM_PATHS)
        wanted = (
            {k for k in raw if isinstance(k, str)} if isinstance(raw, list) else set()
        )
        rows: list[ResultRow] = []
        for container, file_id in self._file_container_edges():
            key = _text(self.nodes.get(file_id, {}).get(cs.KEY_ABSOLUTE_PATH))
            if key not in wanted:
                continue
            props = self.nodes.get(container, {})
            rows.append(
                {
                    cs.KEY_FILE_KEY: key,
                    "labels": [container[0]],
                    cs.KEY_NAME: _text(props.get(cs.KEY_NAME)),
                    cs.KEY_ABSOLUTE_PATH: _text(props.get(cs.KEY_ABSOLUTE_PATH)),
                }
            )
        return rows

    def _path_rows(self, label: str) -> list[ResultRow]:
        rows: list[ResultRow] = []
        for (node_label, _uid), props in self.nodes.items():
            if node_label != label:
                continue
            row: ResultRow = {
                cs.KEY_PATH: _text(props.get(cs.KEY_PATH)),
                cs.KEY_ABSOLUTE_PATH: _text(props.get(cs.KEY_ABSOLUTE_PATH)),
                cs.KEY_QUALIFIED_NAME: _text(props.get(cs.KEY_QUALIFIED_NAME)),
            }
            rows.append(row)
        return rows

    def _scoped_packages(self, params: PropertyDict) -> set[_NodeId]:
        # Mirrors CYPHER_DELETE_PACKAGE_BY_QN: the named Package, only while
        # it carries this project's name and the path the prune read.
        node = (_PACKAGE_LABEL, params.get(cs.KEY_QUALIFIED_NAME))
        props = self.nodes.get(node)
        if props is None:
            return set()
        qn = _str(node[1])
        in_project = qn == _str(params.get(cs.KEY_PROJECT_NAME)) or qn.startswith(
            _str(params.get(cs.KEY_PROJECT_PREFIX))
        )
        as_read = props.get(cs.KEY_ABSOLUTE_PATH) == params.get(cs.KEY_ABSOLUTE_PATH)
        return {node} if in_project and as_read else set()

    def _nodes_at_path(
        self, label: str, path: PropertyValue, key: str = cs.KEY_PATH
    ) -> set[_NodeId]:
        return {
            (node_label, uid)
            for (node_label, uid), props in self.nodes.items()
            if node_label == label and props.get(key) == path
        }

    def _project_definition_qns(self, project_prefix: str) -> list[ResultRow]:
        # Mirrors CYPHER_PROJECT_DEFINITION_QNS: each registered definition
        # of the project, by its qualified name and file.
        rows: list[ResultRow] = []
        for (label, uid), props in self.nodes.items():
            qn = _str(props.get(cs.KEY_QUALIFIED_NAME, uid))
            if label in _DEFINITION_LABELS and qn.startswith(project_prefix):
                rows.append(
                    {
                        cs.KEY_PATH: _text(props.get(cs.KEY_PATH)),
                        cs.KEY_QUALIFIED_NAME: qn,
                    }
                )
        return rows

    def _foreign_member_rows(
        self,
        paths: set[str],
        project_name: str | None,
        project_prefix: str | None,
        *,
        by_path: bool = False,
    ) -> list[ResultRow]:
        # Mirrors CYPHER_FOREIGN_MEMBER_PATHS[_BY_PATH]: the subtree the
        # re-parse delete walks from each of the project's modules (or
        # file-owned nodes when structure edges are off) at `paths`, read for
        # nodes another file declares (issue #3271, #3839).
        allowed = (
            {label.value for label in cs.FILE_OWNED_NODE_LABELS}
            if by_path
            else {_MODULE_LABEL}
        )
        found: set[str] = set()
        if by_path:
            roots: Iterable[_NodeId] = (
                node
                for node, props in self.nodes.items()
                if node[0] in allowed and props.get(cs.KEY_PATH) in paths
            )
        else:
            roots = (
                module
                for modules in self._modules_at_paths(paths).values()
                for module in modules
            )
        for root in roots:
            qn = _text(self.nodes[root].get(cs.KEY_QUALIFIED_NAME))
            if qn is None or not (
                qn == project_name
                or (project_prefix is not None and qn.startswith(project_prefix))
            ):
                continue
            for child in self._reachable(root, _MODULE_SUBTREE_RELS):
                child_path = _text(self.nodes.get(child, {}).get(cs.KEY_PATH))
                if child_path is not None and child_path not in paths:
                    found.add(child_path)
        return [{cs.KEY_PATH: path} for path in sorted(found)]

    def _out_of_line_method_rows(self, paths: set[str], prefix: str) -> list[ResultRow]:
        # Mirrors CYPHER_OUT_OF_LINE_METHOD_PATHS.
        found: set[str] = set()
        for from_label, from_value, rel, to_label, to_value, *_ in self._edges_into(
            paths
        ):
            if (
                rel in _DEFINES_RELS
                and to_label == cs.NodeLabel.METHOD
                and str(_text(to_value)).startswith(prefix)
            ):
                method = self.nodes[(to_label, to_value)]
                holder = self.nodes.get((from_label, from_value), {})
                path = _text(method.get(cs.KEY_PATH))
                if path is not None and (
                    from_label == cs.NodeLabel.MODULE
                    or _text(holder.get(cs.KEY_PATH)) != path
                    or _outside(method, holder)
                ):
                    found.add(path)
        return [{cs.KEY_PATH: path} for path in sorted(found)]

    def _member_owner_rows(
        self,
        paths: set[str],
        project_name: str | None,
        project_prefix: str | None,
        *,
        by_path: bool = False,
    ) -> list[ResultRow]:
        # Mirrors CYPHER_MEMBER_OWNER_PATHS[_BY_PATH]: the project's modules
        # (or file-owned nodes) elsewhere whose subtree holds a node declared
        # at one of `paths`, each with the file that declares it.
        allowed = (
            {label.value for label in cs.FILE_OWNED_NODE_LABELS}
            if by_path
            else {_MODULE_LABEL}
        )
        found: set[tuple[str, str]] = set()
        for (label, uid), props in self.nodes.items():
            module_path = _text(props.get(cs.KEY_PATH))
            qn = _text(props.get(cs.KEY_QUALIFIED_NAME))
            if (
                label not in allowed
                or module_path is None
                or module_path in paths
                or qn is None
                or not (
                    qn == project_name
                    or (project_prefix is not None and qn.startswith(project_prefix))
                )
            ):
                continue
            for child in self._reachable((label, uid), _MODULE_SUBTREE_RELS):
                member_path = _text(self.nodes.get(child, {}).get(cs.KEY_PATH))
                if member_path is not None and member_path in paths:
                    found.add((member_path, module_path))
        return [
            {cs.KEY_MEMBER_PATH: member, cs.KEY_PATH: owner}
            for member, owner in sorted(found)
        ]

    def _delete_module_subtree(
        self,
        path: PropertyValue,
        project_name: str | None,
        project_prefix: str | None,
        nested_projects: PropertyValue = None,
        *,
        by_path: bool = False,
    ) -> None:
        self._delete_owned(
            self._module_subtree(
                path, project_name, project_prefix, nested_projects, by_path=by_path
            )
        )

    def _set_unresolved_references(self, params: PropertyDict) -> None:
        qns = params.get(cs.KEY_QNS)
        joined = params.get(cs.CYPHER_PARAM_NAMES)
        separator = params.get(cs.CYPHER_PARAM_SEPARATOR)
        if not (
            isinstance(qns, list)
            and isinstance(joined, list)
            and isinstance(separator, str)
        ):
            return
        for qn, names in zip(qns, joined, strict=False):
            node = self.nodes.get((_MODULE_LABEL, qn))
            if node is not None:
                node[cs.KEY_UNRESOLVED_REFERENCES] = names.split(separator)

    def _delete_module_subtrees(self, params: PropertyDict) -> None:
        # Mirrors CYPHER_DELETE_MODULES: CYPHER_DELETE_MODULE's subtree at
        # each of the paths, taken together.
        self._delete_owned(self._module_subtrees(params))

    def _module_subtrees(
        self, params: PropertyDict, *, by_path: bool = False
    ) -> set[_NodeId]:
        # `_module_subtree` at each of `$paths`, together: the modules are
        # found in one pass over the nodes, and the project's scope read
        # once, not once a path.
        raw = params.get(cs.CYPHER_PARAM_PATHS)
        paths = (
            {path for path in raw if isinstance(path, str)}
            if isinstance(raw, list)
            else set()
        )
        in_scope = self._module_scope(
            _text(params.get(cs.KEY_PROJECT_NAME)),
            _text(params.get(cs.KEY_PROJECT_PREFIX)),
            params.get(cs.KEY_NESTED_PROJECTS),
        )
        if by_path:
            owned_labels = {label.value for label in cs.FILE_OWNED_NODE_LABELS}
            roots: Iterable[_NodeId] = (
                (node_label, uid)
                for (node_label, uid), props in self.nodes.items()
                if node_label in owned_labels and props.get(cs.KEY_PATH) in paths
            )
        else:
            roots = (
                module
                for modules in self._modules_at_paths(paths).values()
                for module in modules
            )
        return self._scoped_subtree(roots, in_scope)

    def _delete_owned(self, doomed: set[_NodeId]) -> None:
        # Mirrors CYPHER_DELETE_OWNED_WITH_RESOURCE_FLOWS: the flows between
        # two Resources whose `scope` names a doomed node go first.
        for edge in self._scoped_resource_flows(doomed):
            self.edge_props.pop(edge, None)
            self._out.get((edge[0], edge[1]), set()).discard(edge)
            self._in.get((edge[3], edge[4]), set()).discard(edge)
        self._detach_delete(doomed)

    def _modules_at_paths(self, paths: set[str]) -> dict[str, set[_NodeId]]:
        found: dict[str, set[_NodeId]] = {}
        for (label, uid), props in self.nodes.items():
            if label == _MODULE_LABEL and (path := props.get(cs.KEY_PATH)) in paths:
                found.setdefault(_str(path), set()).add((label, uid))
        return found

    def _scoped_resource_flows(self, owners: set[_NodeId]) -> list[_EdgeKey]:
        scopes = {
            qn
            for node in owners
            if isinstance(
                qn := self.nodes.get(node, {}).get(cs.KEY_QUALIFIED_NAME), str
            )
        }
        if not scopes:
            return []
        return sorted(
            (
                edge
                for (label, _uid), edges in self._out.items()
                if label == _RESOURCE_LABEL
                for edge in edges
                if edge[2] == _FLOWS_TO
                and edge[3] == _RESOURCE_LABEL
                and self.edge_props.get(edge, {}).get(KEY_SCOPE) in scopes
            ),
            key=repr,
        )

    def _module_resource_flow_rows(
        self, params: PropertyDict, *, by_path: bool = False
    ) -> list[ResultRow]:
        doomed = self._module_subtree(
            params.get(cs.KEY_PATH),
            _text(params.get(cs.KEY_PROJECT_NAME)),
            _text(params.get(cs.KEY_PROJECT_PREFIX)),
            params.get(cs.KEY_NESTED_PROJECTS),
            by_path=by_path,
        )
        rows: list[ResultRow] = []
        for edge in self._scoped_resource_flows(doomed):
            src = self.nodes.get((edge[0], edge[1]), {})
            dst = self.nodes.get((edge[3], edge[4]), {})
            rows.append(
                {
                    cs.PRIOR_FLOW_COLUMNS[0]: _result(
                        self.edge_props.get(edge, {}).get(KEY_SCOPE)
                    ),
                    cs.PRIOR_FLOW_COLUMNS[1]: _result(edge[1]),
                    cs.PRIOR_FLOW_COLUMNS[2]: _result(src.get(cs.KEY_NAME)),
                    cs.PRIOR_FLOW_COLUMNS[3]: _result(src.get(cs.KEY_KIND)),
                    cs.PRIOR_FLOW_COLUMNS[4]: _result(edge[4]),
                    cs.PRIOR_FLOW_COLUMNS[5]: _result(dst.get(cs.KEY_NAME)),
                    cs.PRIOR_FLOW_COLUMNS[6]: _result(dst.get(cs.KEY_KIND)),
                    cs.PRIOR_FLOW_THROUGH: _result(
                        self.edge_props.get(edge, {}).get(KEY_THROUGH)
                    ),
                }
            )
        return rows

    def _module_subtree(
        self,
        path: PropertyValue,
        project_name: str | None,
        project_prefix: str | None,
        nested_projects: PropertyValue = None,
        *,
        by_path: bool = False,
    ) -> set[_NodeId]:
        # Scoped like the real query: another project in the shared graph can
        # hold the same relative path, and only a module whose qn is the
        # project name or starts with its prefix goes (issue #2172). A missing
        # scope matches nothing, as `= null` does in Cypher. A registered
        # project whose name extends this one (`svc.v2` under `svc`) matches
        # that prefix too, and its modules are excluded like the real query's
        # `$nested_projects` clause does (issue #1985).
        if by_path:
            owned_labels = {label.value for label in cs.FILE_OWNED_NODE_LABELS}
            roots: Iterable[_NodeId] = (
                (node_label, uid)
                for (node_label, uid), props in self.nodes.items()
                if node_label in owned_labels and props.get(cs.KEY_PATH) == path
            )
        else:
            roots = self._nodes_at_path(_MODULE_LABEL, path)
        return self._scoped_subtree(
            roots,
            self._module_scope(project_name, project_prefix, nested_projects),
        )

    def _module_scope(
        self,
        project_name: str | None,
        project_prefix: str | None,
        nested_projects: PropertyValue,
    ) -> Callable[[str], bool]:
        nested_names = (
            [n for n in nested_projects if isinstance(n, str)]
            if isinstance(nested_projects, list)
            else []
        )
        # The real query also reads the nested projects from the graph's own
        # Project nodes, so an empty parameter (registry unread) still spares
        # them (CodeRabbit, PR #2125).
        if project_prefix is not None:
            nested_names += [
                name
                for label, name in self.nodes
                if label == _PROJECT_LABEL
                and isinstance(name, str)
                and name.startswith(project_prefix)
            ]

        def in_scope(qn: str) -> bool:
            if qn != project_name and not (
                project_prefix is not None and qn.startswith(project_prefix)
            ):
                return False
            return not any(qn == n or qn.startswith(f"{n}.") for n in nested_names)

        return in_scope

    def _scoped_subtree(
        self, modules: Iterable[_NodeId], in_scope: Callable[[str], bool]
    ) -> set[_NodeId]:
        doomed: set[_NodeId] = set()
        frontier = [
            node
            for node in modules
            if (qn := _text(self.nodes[node].get(cs.KEY_QUALIFIED_NAME)))
            and in_scope(qn)
        ]
        while frontier:
            node = frontier.pop()
            if node in doomed:
                continue
            doomed.add(node)
            for _fl, _fv, rel_type, to_label, to_val, _site in self._out.get(node, ()):
                if rel_type in _MODULE_SUBTREE_RELS:
                    child = (to_label, to_val)
                    if child not in doomed:
                        frontier.append(child)
        return doomed

    def _reachable(self, start: _NodeId, rels: frozenset[str]) -> set[_NodeId]:
        found: set[_NodeId] = set()
        frontier = [start]
        while frontier:
            node = frontier.pop()
            for _fl, _fv, rel_type, to_label, to_val, _site in self._out.get(node, ()):
                child = (to_label, to_val)
                if rel_type in rels and child not in found:
                    found.add(child)
                    frontier.append(child)
        return found

    def _retire_project(self, project_name: PropertyValue, prefix: str) -> None:
        # Mirrors CYPHER_RETIRE_PROJECT: the walk may pass through Folder and
        # File nodes another project shares, but only containers carrying the
        # retired project's qualified name are deleted, with what they define:
        # its bare name (a root Package or Module) or anything under it.
        project = (_PROJECT_LABEL, project_name)
        if project not in self.nodes:
            return
        containers = {
            node
            for node in self._reachable(project, _PROJECT_CONTAINMENT_RELS)
            if isinstance(
                qn := self.nodes.get(node, {}).get(cs.KEY_QUALIFIED_NAME), str
            )
            and (qn == project_name or qn.startswith(prefix))
        }
        doomed = {project} | containers
        for container in containers:
            doomed |= self._reachable(container, _PROJECT_DEFINED_RELS)
        self._detach_delete(doomed)

    def _delete_project_dependencies(self, project_name: PropertyValue) -> None:
        project = (_PROJECT_LABEL, project_name)
        for edge in [
            edge
            for edge in self._out.get(project, set())
            if edge[2] == _DEPENDS_ON_EXTERNAL and edge[3] == _EXTERNAL_PACKAGE_LABEL
        ]:
            self.edge_props.pop(edge, None)
            self._out[project].discard(edge)
            self._in.get((edge[3], edge[4]), set()).discard(edge)

    def _release_entry(
        self, params: PropertyDict, label: str, relationship: cs.RelationshipType
    ) -> None:
        # Release only edges from this project or one of its own packages.
        # A package of a longer registered project name keeps its edge.
        name = _str(params.get(cs.KEY_PROJECT_NAME))
        prefix = _str(params.get(cs.KEY_PROJECT_PREFIX))
        nested = {
            _str(uid)
            for label, uid in self.nodes
            if label == _PROJECT_LABEL and _str(uid).startswith(prefix)
        }

        def own(edge: _EdgeKey) -> bool:
            holder_label, holder_key = edge[0], _str(edge[1])
            if holder_label == _PROJECT_LABEL:
                return holder_key == name
            return (
                holder_label == _PACKAGE_LABEL
                and (holder_key == name or holder_key.startswith(prefix))
                and not _shadowed_by_longer_owner(holder_key, nested)
            )

        entries = self._nodes_at_path(
            label, params.get(cs.KEY_PATH), key=cs.KEY_ABSOLUTE_PATH
        )
        for entry in entries:
            for edge in [
                edge
                for edge in self._in.get(entry, set())
                if edge[2] == relationship.value and own(edge)
            ]:
                self.edge_props.pop(edge, None)
                self._out.get((edge[0], edge[1]), set()).discard(edge)
                self._in[entry].discard(edge)

    def _reaching(self, start: _NodeId, rels: frozenset[str]) -> set[_NodeId]:
        # `_reachable` walked against the edges: every node with a path of
        # `rels` edges INTO `start`.
        found: set[_NodeId] = set()
        frontier = [start]
        while frontier:
            node = frontier.pop()
            for from_label, from_val, rel_type, *_rest in self._in.get(node, ()):
                parent = (from_label, from_val)
                if rel_type in rels and parent not in found:
                    found.add(parent)
                    frontier.append(parent)
        return found

    def _claimed_elsewhere(self, node: _NodeId, project_name: PropertyValue) -> bool:
        # Mirrors the claim check of CYPHER_DELETE_UNCLAIMED_FOLDER: another
        # Project reaches the node through Folders and Files from itself or
        # from one of its own Packages.
        holders = {
            holder
            for holder in self._reaching(node, _SHARED_ENTRY_RELS)
            if holder[0] not in (_FOLDER_LABEL, _FILE_LABEL)
        }
        for holder in holders:
            holder_qn = _str(self.nodes.get(holder, {}).get(cs.KEY_QUALIFIED_NAME))
            for label, owner in {holder} | self._reaching(
                holder, _PROJECT_CONTAINMENT_RELS
            ):
                if label != _PROJECT_LABEL or owner == project_name:
                    continue
                owner_name = _str(owner)
                if (
                    holder[0] == _PROJECT_LABEL
                    or holder_qn == owner_name
                    or holder_qn.startswith(f"{owner_name}.")
                ):
                    return True
        return False

    def _delete_orphan_external_modules(self) -> None:
        doomed = {
            (label, uid)
            for (label, uid), props in self.nodes.items()
            if label == _EXTERNAL_MODULE_LABEL and not self._in.get((label, uid))
        }
        self._detach_delete(doomed)

    def _detach_delete(self, doomed: set[_NodeId]) -> None:
        if not doomed:
            return
        for node in doomed:
            self.nodes.pop(node, None)
            touched = self._out.pop(node, set()) | self._in.pop(node, set())
            for edge in touched:
                self.edge_props.pop(edge, None)
                self._out.get((edge[0], edge[1]), set()).discard(edge)
                self._in.get((edge[3], edge[4]), set()).discard(edge)


def _capture(
    target: Path, project_name: str, *, flows: bool = False
) -> _CapturingIngestor:
    parsers, queries = load_parsers()
    ingestor = _CapturingIngestor()
    exclude_paths, unignore_paths = ignore_rules(target)
    GraphUpdater(
        ingestor=ingestor,
        repo_path=target,
        parsers=parsers,
        queries=queries,
        exclude_paths=exclude_paths,
        unignore_paths=unignore_paths,
        capture=resolve_capture([cs.CaptureGroup.IO.value]) if flows else None,
        project_name=project_name,
    ).run(force=True)
    return ingestor


def extract_cgr_graph(target: Path, project_name: str) -> GraphData:
    return _to_graph_data(_capture(target, project_name), project_name)


def extract_cgr_calls(target: Path, project_name: str) -> set[tuple[str, str]]:
    ingestor = _capture(target, project_name)
    calls_value = cs.RelationshipType.CALLS.value
    return {
        (str(from_val), str(to_val))
        for from_label, from_val, rel_type, to_label, to_val in ingestor.rels
        if rel_type == calls_value
    }


def _lang_node_key(
    label: str, props: PropertyDict, suffix: str | tuple[str, ...]
) -> NodeKey | None:
    path = props.get(cs.KEY_PATH)
    if path is None:
        return None
    file = str(path)
    if not file.endswith(suffix):
        return None
    raw_start = props.get(cs.KEY_START_LINE)
    if not isinstance(raw_start, int | float):
        return None
    return NodeKey(label, file, int(raw_start))


def extract_cgr_lang_nodes(
    target: Path,
    project_name: str,
    suffix: str | tuple[str, ...],
    kind_values: frozenset[str],
) -> dict[NodeKey, DefNode]:
    ingestor = _capture(target, project_name)
    nodes: dict[NodeKey, DefNode] = {}
    for (label, _uid), props in ingestor.nodes.items():
        if label not in kind_values:
            continue
        key = _lang_node_key(label, props, suffix)
        if key is None:
            continue
        raw_end = props.get(cs.KEY_END_LINE)
        end_line = int(raw_end) if isinstance(raw_end, int | float) else 0
        nodes[key] = DefNode(key, str(props.get(cs.KEY_NAME, "")), end_line)
    return nodes


def _lang_endpoint_key(
    label: str,
    props: PropertyDict,
    suffix: str | tuple[str, ...],
    exclude_suffix: str | None = None,
) -> NodeKey | None:
    # Resolve any node (incl. the per-file Module, which has no start_line)
    # to a NodeKey so containment edges can join on it. cgr keys module-level
    # DEFINES parents at the module node; mirror the ast oracle by placing the
    # module at MODULE_START_LINE.
    path = props.get(cs.KEY_PATH)
    if path is None:
        return None
    file = str(path)
    if not file.endswith(suffix):
        return None
    if exclude_suffix is not None and file.endswith(exclude_suffix):
        return None
    raw_start = props.get(cs.KEY_START_LINE)
    if label == cs.NodeLabel.MODULE.value:
        # The per-file module carries no start line (keyed at line 0); an
        # inline module (Rust `mod`) carries its declaration line, keeping it
        # distinct from the file module so nested containment can join.
        if isinstance(raw_start, int | float):
            return NodeKey(label, file, int(raw_start))
        return NodeKey(label, file, ec.MODULE_START_LINE)
    if not isinstance(raw_start, int | float):
        return None
    return NodeKey(label, file, int(raw_start))


def extract_cgr_lang_graph(
    target: Path,
    project_name: str,
    suffix: str | tuple[str, ...],
    kind_values: frozenset[str],
    exclude_suffix: str | None = None,
) -> GraphData:
    ingestor = _capture(target, project_name)
    nodes: dict[NodeKey, DefNode] = {}
    by_uid: dict[_NodeId, NodeKey] = {}
    for (label, uid), props in ingestor.nodes.items():
        endpoint = _lang_endpoint_key(label, props, suffix, exclude_suffix)
        if endpoint is None:
            continue
        by_uid[(label, uid)] = endpoint
        if label not in kind_values:
            continue
        raw_end = props.get(cs.KEY_END_LINE)
        end_line = int(raw_end) if isinstance(raw_end, int | float) else 0
        nodes[endpoint] = DefNode(endpoint, str(props.get(cs.KEY_NAME, "")), end_line)

    edges: set[EdgeKey] = set()
    name_edges: set[NameEdge] = set()
    for from_label, from_val, rel_type, to_label, to_val in ingestor.rels:
        if rel_type in ec.SCORED_EDGE_TYPE_VALUES:
            parent = by_uid.get((from_label, from_val))
            child = by_uid.get((to_label, to_val))
            if parent is not None and child is not None:
                edges.add(EdgeKey(rel_type, parent, child))
        elif rel_type in ec.INHERITANCE_NAME_EDGE_TYPE_VALUES:
            # Inheritance is graded by the base's SIMPLE NAME (cgr's to-value
            # is the resolved base qn, or the bare name when unresolved).
            source = by_uid.get((from_label, from_val))
            if source is not None:
                # Base simple name: cgr's resolved target may be a dotted qn
                # (`module.Base`) or a Rust path (`std::io::Read`), so split on
                # both `.` and `::`. A same-scope collision registers the base
                # as a DUP_QN_MARKER variant (`ITtl@3`, issue #764), and a C#
                # generic twin carries its CLR arity (`ITtl`1`, issue #2579);
                # the oracle grades by the written name, so strip both.
                flat = str(to_val).replace(cs.SEPARATOR_DOUBLE_COLON, cs.SEPARATOR_DOT)
                target_name = qn_markers.strip_arity_marker(
                    qn_markers.strip_dup_marker(flat.rsplit(cs.SEPARATOR_DOT, 1)[-1])
                )
                name_edges.add(NameEdge(rel_type, source, target_name))
    return GraphData(nodes=nodes, edges=edges, name_edges=name_edges)


def restrict_to_files(graph: GraphData, files: set[str]) -> GraphData:
    # Scope a graph to a file universe. A compile_commands.json oracle only
    # "sees" files its compiled TUs reach, while cgr indexes the whole tree
    # (bundled test deps, uncompiled sources), so restrict cgr to the files
    # the oracle parsed before scoring. Drops only false positives: no oracle
    # node lives outside its universe, so recall is untouched.
    nodes = {k: v for k, v in graph.nodes.items() if k.file in files}
    edges = {e for e in graph.edges if e.parent.file in files and e.child.file in files}
    name_edges = {n for n in graph.name_edges if n.source.file in files}
    return GraphData(nodes=nodes, edges=edges, name_edges=name_edges)


def extract_cgr_cpp_graph(target: Path, project_name: str) -> GraphData:
    return extract_cgr_lang_graph(
        target, project_name, ec.CPP_SUFFIXES, ec.CPP_SCORED_NODE_KIND_VALUES
    )


def extract_cgr_go_nodes(target: Path, project_name: str) -> dict[NodeKey, DefNode]:
    return extract_cgr_lang_nodes(
        target, project_name, ec.GO_SUFFIX, ec.GO_SCORED_NODE_KIND_VALUES
    )


def extract_cgr_go_graph(target: Path, project_name: str) -> GraphData:
    return extract_cgr_lang_graph(
        target, project_name, ec.GO_SUFFIX, ec.GO_SCORED_NODE_KIND_VALUES
    )


def extract_cgr_rust_nodes(target: Path, project_name: str) -> dict[NodeKey, DefNode]:
    return extract_cgr_lang_nodes(
        target, project_name, ec.RS_SUFFIX, ec.RS_SCORED_NODE_KIND_VALUES
    )


def extract_cgr_rust_graph(target: Path, project_name: str) -> GraphData:
    return extract_cgr_lang_graph(
        target, project_name, ec.RS_SUFFIX, ec.RS_SCORED_NODE_KIND_VALUES
    )


def extract_cgr_lua_nodes(target: Path, project_name: str) -> dict[NodeKey, DefNode]:
    return extract_cgr_lang_nodes(
        target, project_name, ec.LUA_SUFFIX, ec.LUA_SCORED_NODE_KIND_VALUES
    )


def extract_cgr_lua_graph(target: Path, project_name: str) -> GraphData:
    return extract_cgr_lang_graph(
        target, project_name, ec.LUA_SUFFIX, ec.LUA_SCORED_NODE_KIND_VALUES
    )


def extract_cgr_ruby_graph(target: Path, project_name: str) -> GraphData:
    return extract_cgr_lang_graph(
        target,
        project_name,
        ec.RUBY_SUFFIX,
        frozenset(kind.value for kind in ec.RUBY_SCORED_NODE_KINDS),
    )


def extract_cgr_php_nodes(target: Path, project_name: str) -> dict[NodeKey, DefNode]:
    return extract_cgr_lang_nodes(
        target, project_name, ec.PHP_SUFFIX, ec.PHP_SCORED_NODE_KIND_VALUES
    )


def extract_cgr_php_graph(target: Path, project_name: str) -> GraphData:
    return extract_cgr_lang_graph(
        target, project_name, ec.PHP_SUFFIX, ec.PHP_SCORED_NODE_KIND_VALUES
    )


def extract_cgr_java_nodes(target: Path, project_name: str) -> dict[NodeKey, DefNode]:
    return extract_cgr_lang_nodes(
        target, project_name, ec.JAVA_SUFFIX, ec.JAVA_SCORED_NODE_KIND_VALUES
    )


def extract_cgr_java_graph(target: Path, project_name: str) -> GraphData:
    return extract_cgr_lang_graph(
        target, project_name, ec.JAVA_SUFFIX, ec.JAVA_SCORED_NODE_KIND_VALUES
    )


def extract_cgr_csharp_nodes(target: Path, project_name: str) -> dict[NodeKey, DefNode]:
    return extract_cgr_lang_nodes(
        target, project_name, ec.CS_SUFFIX, ec.CSHARP_SCORED_NODE_KIND_VALUES
    )


def extract_cgr_csharp_graph(target: Path, project_name: str) -> GraphData:
    return extract_cgr_lang_graph(
        target, project_name, ec.CS_SUFFIX, ec.CSHARP_SCORED_NODE_KIND_VALUES
    )


def extract_cgr_js_nodes(target: Path, project_name: str) -> dict[NodeKey, DefNode]:
    return extract_cgr_lang_nodes(
        target, project_name, ec.JS_SUFFIXES, ec.JS_SCORED_NODE_KIND_VALUES
    )


def extract_cgr_js_graph(target: Path, project_name: str) -> GraphData:
    return extract_cgr_lang_graph(
        target, project_name, ec.JS_SUFFIXES, ec.JS_SCORED_NODE_KIND_VALUES
    )


def extract_cgr_ts_graph(target: Path, project_name: str) -> GraphData:
    return extract_cgr_lang_graph(
        target,
        project_name,
        ec.TS_SUFFIXES,
        ec.TS_SCORED_NODE_KIND_VALUES,
        exclude_suffix=ec.TS_DTS_SUFFIX,
    )


def extract_cgr_ts_nodes(target: Path, project_name: str) -> dict[NodeKey, DefNode]:
    ingestor = _capture(target, project_name)
    nodes: dict[NodeKey, DefNode] = {}
    for (label, _uid), props in ingestor.nodes.items():
        if label not in ec.TS_SCORED_NODE_KIND_VALUES:
            continue
        path = props.get(cs.KEY_PATH)
        if path is None:
            continue
        file = str(path)
        # Match the oracle: real .ts/.tsx sources, excluding .d.ts type stubs.
        if not file.endswith(ec.TS_SUFFIXES) or file.endswith(ec.TS_DTS_SUFFIX):
            continue
        raw_start = props.get(cs.KEY_START_LINE)
        if not isinstance(raw_start, int | float):
            continue
        key = NodeKey(label, file, int(raw_start))
        raw_end = props.get(cs.KEY_END_LINE)
        end_line = int(raw_end) if isinstance(raw_end, int | float) else 0
        nodes[key] = DefNode(key, str(props.get(cs.KEY_NAME, "")), end_line)
    return nodes


def _node_key(label: str, props: PropertyDict) -> NodeKey | None:
    path = props.get(cs.KEY_PATH)
    if path is None:
        return None
    file = str(path)
    if not file.endswith(ec.PY_SUFFIX):
        return None
    if label == cs.NodeLabel.MODULE.value:
        return NodeKey(label, file, ec.MODULE_START_LINE)
    raw_start = props.get(cs.KEY_START_LINE)
    if not isinstance(raw_start, int | float):
        return None
    return NodeKey(label, file, int(raw_start))


def _edge_allowed(rel_type: str, parent_kind: str) -> bool:
    if rel_type == cs.RelationshipType.DEFINES.value:
        return parent_kind == cs.NodeLabel.MODULE.value
    return parent_kind == cs.NodeLabel.CLASS.value


def _internal_target_file(qn: str, internal_modules: dict[str, str]) -> str | None:
    parts = qn.split(cs.SEPARATOR_DOT)
    while parts:
        candidate = cs.SEPARATOR_DOT.join(parts)
        if candidate in internal_modules:
            return internal_modules[candidate]
        parts = parts[:-1]
    return None


def _to_graph_data(ingestor: _CapturingIngestor, project_name: str) -> GraphData:
    nodes: dict[NodeKey, DefNode] = {}
    by_uid: dict[_NodeId, NodeKey] = {}
    for (label, uid), props in ingestor.nodes.items():
        if label not in ec.SCORED_NODE_KIND_VALUES:
            continue
        key = _node_key(label, props)
        if key is None:
            continue
        raw_end = props.get(cs.KEY_END_LINE)
        end_line = int(raw_end) if isinstance(raw_end, int | float) else 0
        name = str(props.get(cs.KEY_NAME, ""))
        nodes[key] = DefNode(key, name, end_line)
        by_uid[(label, uid)] = key

    edges: set[EdgeKey] = set()
    for from_label, from_val, rel_type, to_label, to_val in ingestor.rels:
        if rel_type not in ec.SCORED_EDGE_TYPE_VALUES:
            continue
        parent = by_uid.get((from_label, from_val))
        child = by_uid.get((to_label, to_val))
        if parent is None or child is None:
            continue
        if _edge_allowed(rel_type, parent.kind):
            edges.add(EdgeKey(rel_type, parent, child))

    prefix = project_name + cs.SEPARATOR_DOT
    # Only real in-repo Python modules count as internal import targets. cgr
    # also emits placeholder MODULE nodes for unresolved imports keyed by the
    # dotted import name (e.g. "thrift.TTornado", "std.set"); requiring a .py
    # path excludes those so IMPORTS is graded against real files only.
    internal_modules: dict[str, str] = {
        str(uid): str(props[cs.KEY_PATH])
        for (label, uid), props in ingestor.nodes.items()
        if label == cs.NodeLabel.MODULE.value
        and props.get(cs.KEY_PATH)
        and str(props[cs.KEY_PATH]).endswith(ec.PY_SUFFIX)
        and (str(uid) == project_name or str(uid).startswith(prefix))
    }

    name_edges: set[NameEdge] = set()
    for from_label, from_val, rel_type, _to_label, to_val in ingestor.rels:
        if rel_type not in ec.SCORED_NAME_EDGE_TYPE_VALUES:
            continue
        source = by_uid.get((from_label, from_val))
        if source is None:
            continue
        if rel_type == cs.RelationshipType.INHERITS.value:
            # Same marker strip as the multi-language reducer: a base
            # registered as a duplicate variant or a generic twin grades by
            # its written name.
            target = qn_markers.strip_arity_marker(
                qn_markers.strip_dup_marker(str(to_val).rsplit(cs.SEPARATOR_DOT, 1)[-1])
            )
            name_edges.add(NameEdge(rel_type, source, target))
        elif rel_type == cs.RelationshipType.IMPORTS.value:
            target_path = _internal_target_file(str(to_val), internal_modules)
            if target_path is not None:
                name_edges.add(NameEdge(rel_type, source, target_path))

    return GraphData(nodes=nodes, edges=edges, name_edges=name_edges)
