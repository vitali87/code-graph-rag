# Graph-proximity reranking prototype (issue #385).
#
# The prototype is deliberately not wired into the query pipeline: #385 makes
# integration conditional on a measured retrieval-quality comparison, and no
# labelled retrieval corpus exists yet. These tests pin the scoring behaviour
# so the measurement has something stable to run against.
from __future__ import annotations

from unittest.mock import MagicMock

from codebase_rag.tools.graph_rerank import (
    DEFAULT_PROXIMITY_WEIGHT,
    rerank_by_graph_proximity,
)


def _ingestor(degrees: dict[int, int]) -> MagicMock:
    mock = MagicMock()
    mock.fetch_all.return_value = [
        {"node_id": node_id, "degree": degree} for node_id, degree in degrees.items()
    ]
    return mock


def test_a_connected_hit_outranks_an_equally_similar_isolated_one() -> None:
    """The whole premise: proximity breaks ties vector similarity cannot.

    Both hits have identical similarity, so any reordering can only come from
    the graph. Without identical similarity the test would pass on the vector
    score alone and prove nothing about reranking.
    """
    ingestor = _ingestor({1: 4, 2: 0})

    ranked = rerank_by_graph_proximity(ingestor, [(2, 0.8), (1, 0.8)])

    assert [hit.node_id for hit in ranked] == [1, 2]


def test_similarity_still_dominates_a_large_gap() -> None:
    """Proximity is a tie-breaker, not a replacement ranking.

    A far-more-similar but isolated hit must stay on top, or the reranker is
    overriding the signal that found the results in the first place. This is
    the paired control for the test above: together they pin proximity as
    influential but bounded.
    """
    ingestor = _ingestor({1: 10, 2: 0})

    ranked = rerank_by_graph_proximity(ingestor, [(2, 0.95), (1, 0.60)])

    assert ranked[0].node_id == 2, [(h.node_id, h.score) for h in ranked]


def test_a_single_result_skips_the_graph_query_entirely() -> None:
    """One hit has nothing to be proximate to, so the query is wasted work."""
    ingestor = _ingestor({})

    ranked = rerank_by_graph_proximity(ingestor, [(1, 0.9)])

    ingestor.fetch_all.assert_not_called()
    assert [hit.node_id for hit in ranked] == [1]


def test_the_weight_bounds_how_far_proximity_can_move_a_result() -> None:
    """A control on the constant: proximity is capped at `weight`.

    Normalisation puts proximity in 0..1, so the largest possible boost is the
    weight itself. Asserting it keeps a future tuning change from silently
    letting the graph override similarity.
    """
    ingestor = _ingestor({1: 5})

    ranked = rerank_by_graph_proximity(ingestor, [(1, 0.5), (2, 0.5)])

    boosted = next(hit for hit in ranked if hit.node_id == 1)
    assert boosted.score == 0.5 + DEFAULT_PROXIMITY_WEIGHT


# A REACHABLE hub fixture: three hits, where node 1 is joined to both 2 and 3
# and 2-3 are not joined to each other. `build_proximity_query` unwinds both
# endpoints of every in-set edge, so the two edges 1-2 and 1-3 give:
#
#     degree: {1: 2, 2: 1, 3: 1}   normalised: {1: 1.0, 2: 0.5, 3: 0.5}
#
# Three nodes is the MINIMUM that can produce unequal degrees. With a two-node
# result set every matched edge runs between those two nodes and UNWIND emits
# both endpoints, so their degrees are necessarily equal -- an asymmetric
# two-node fixture like `{1: 1, 2: 4}` describes a graph the production query
# cannot return, which is what an earlier version of these tests asserted
# against (caught in review on #1482).
_HUB_DEGREES = {1: 2, 2: 1, 3: 1}


def test_proximity_is_proportional_to_degree_not_mere_connectedness() -> None:
    """Proximity must scale with degree, not with the yes/no fact of an edge.

    The module ranks a hit by HOW connected it is to the rest of the result
    set. An implementation giving every node with any in-set edge the same
    flat boost ranks by WHETHER it is connected -- a different quantity, and
    the same membership-vs-degree confusion as #1474.

    Every earlier fixture in this file used one connected node and one
    isolated node, where the connected node's normalised degree is 1.0 and the
    flat boost is also 1.0. The two implementations agree on every such case,
    so the whole suite passed against flat boost (issue #1481).

    Asserts PROXIMITY rather than rank order, because proximity is computed
    before `weight` is applied and is therefore weight-independent:

        degree-weighted: {1: 1.0, 2: 0.5, 3: 0.5}
        flat boost:      {1: 1.0, 2: 1.0, 3: 1.0}

    An earlier version asserted the resulting ORDER instead, and claimed in
    this docstring that doing so kept the test meaningful across a retune of
    DEFAULT_PROXIMITY_WEIGHT. That was exactly backwards: a blended score
    depends on the weight, and below w =~ 0.133 the ordering no longer
    separated the implementations at all. The claim was disproved by
    execution in review.
    """
    ingestor = _ingestor(_HUB_DEGREES)

    ranked = rerank_by_graph_proximity(ingestor, [(1, 0.5), (2, 0.5), (3, 0.5)])
    proximity = {hit.node_id: hit.proximity for hit in ranked}

    assert proximity == {1: 1.0, 2: 0.5, 3: 0.5}, proximity


def test_containment_edges_are_excluded_deliberately() -> None:
    """CONTAINS_* cannot contribute, so its absence is a fact not an oversight.

    Those five edges join Project/Folder/File/Module/Section nodes, never two
    Function or Method nodes. Proximity counts only edges whose BOTH endpoints
    are in the result set, and semantic search returns Function/Method, so
    including them would change no score while implying a relationship the
    data cannot express.

    Pinned rather than commented: a reader seeing five declared CONTAINS_*
    values absent from the filter cannot otherwise tell "deliberately omitted"
    from "forgotten", and the safe-looking change is to add them.
    """
    from codebase_rag import constants as cs
    from codebase_rag.tools.graph_rerank import _PROXIMITY_RELS

    containment = {
        member.value
        for member in cs.RelationshipType
        if member.value.startswith("CONTAINS_")
    }

    assert containment, "no CONTAINS_* values found; the guard has nothing to check"
    assert not containment & set(_PROXIMITY_RELS), sorted(
        containment & set(_PROXIMITY_RELS)
    )


def test_self_loops_are_excluded_from_proximity() -> None:
    """A function calling itself is not "close to" anything.

    The eval's adjacency skips `a == b`, so the query must too. Without the
    exclusion a recursive function is unwound TWICE by
    `UNWIND [id(a), id(b)]` and scores maximum normalised proximity purely
    from its own self-reference -- outranking hits that are genuinely
    connected to the rest of the result set.

    That would also make the shipped reranker and the model it is measured
    against compute different quantities, which is worse than either being
    wrong: the measurement stops describing the thing being shipped.
    """
    from codebase_rag.tools.graph_rerank import build_proximity_query

    query = build_proximity_query([1, 2])

    assert "id(a) <> id(b)" in query, query


# --- the shipped query and the eval's adjacency must agree (issue #1477) ----
#
# The three bugs fixed in review on #1467 -- one endpoint of a directed edge
# going uncounted, self-loops being double-counted, and the CONTAINS_*
# exclusion being unpinned -- were all DIVERGENCES between the shipped Cypher
# and the adjacency model the eval scores it against, rather than freestanding
# errors. Nothing caught them because nothing compared the two implementations,
# only each one against its own expectations.
#
# `build_proximity_query` is pinned structurally above because this suite has
# no Memgraph. These execute the query's SEMANTICS over the same relationship
# tuples `evals.semantic_search.proximity_edges` consumes, and assert both
# arrive at the same in-set degrees. A divergence in either direction fails
# here rather than silently making the measurement describe different code
# from the code that ships.


def _degrees_via_shipped_semantics(
    rels: list[tuple[str, str, str]], in_set: set[str]
) -> dict[str, int]:
    """In-set degree the way the shipped Cypher computes it.

    Mirrors `build_proximity_query` clause for clause over tuples:
    `MATCH (a)-[r:REL]->(b)` filtered to `_PROXIMITY_RELS`, both endpoints in
    the node-id list, `id(a) <> id(b)`, then `UNWIND [id(a), id(b)]` counting
    each endpoint once per DISTINCT relationship TYPE joining the pair
    (issue #1477).
    """
    from codebase_rag.tools.graph_rerank import _PROXIMITY_RELS

    # (unordered pair) -> the distinct counted types joining it, matching the
    # query's `count(DISTINCT type(r))` per pair.
    kinds: dict[tuple[str, str], set[str]] = {}
    for source, rel_type, target in rels:
        if rel_type not in _PROXIMITY_RELS:
            continue
        if source not in in_set or target not in in_set:
            continue
        if source == target:  # id(a) <> id(b)
            continue
        left, right = sorted((source, target))
        kinds.setdefault((left, right), set()).add(rel_type)

    degrees: dict[str, int] = {}
    for (left, right), types in kinds.items():
        for endpoint in (left, right):  # UNWIND [id(a), id(b)]
            degrees[endpoint] = degrees.get(endpoint, 0) + len(types)
    return degrees


def _degrees_via_eval_adjacency(
    rels: list[tuple[str, str, str]], in_set: set[str]
) -> dict[str, int]:
    """In-set degree the way `evals.semantic_search.proximity_edges` does.

    That helper builds an undirected adjacency keyed by qualified name whose
    values are the distinct counted relationship TYPES joining the pair;
    `reranked_semantic_ranking` then sums those over in-set neighbours
    (issue #1477).
    """
    from codebase_rag.tools.graph_rerank import _PROXIMITY_RELS

    adjacency: dict[str, dict[str, set[str]]] = {}
    for source, rel_type, target in rels:
        if rel_type not in _PROXIMITY_RELS:
            continue
        if source == target:
            continue
        adjacency.setdefault(source, {}).setdefault(target, set()).add(rel_type)
        adjacency.setdefault(target, {}).setdefault(source, set()).add(rel_type)

    degrees: dict[str, int] = {}
    for qn in in_set:
        total = sum(
            len(types)
            for neighbour, types in adjacency.get(qn, {}).items()
            if neighbour in in_set
        )
        if total:
            degrees[qn] = total
    return degrees


def test_the_two_implementations_agree_over_a_mixed_graph() -> None:
    """One fixture exercising every divergence at once.

    Directed edges in both orientations, a self-loop, an out-of-set edge, a
    containment edge, and an unrelated relationship type. Any single-path
    change to the proximity model breaks the equality.

    At most ONE counted edge joins any pair here, so every in-set node has
    degree exactly 2 -- one per other in-set node. See
    `test_distinct_relationship_types_between_one_pair_each_count` for the
    multi-type case that restriction excludes.
    """
    rels = [
        ("a", "CALLS", "b"),
        ("b", "CALLS", "c"),
        ("c", "CALLS", "a"),
        ("a", "CALLS", "a"),
        ("a", "CALLS", "outside"),
        ("mod", "CONTAINS_FILE", "a"),
    ]
    in_set = {"a", "b", "c"}

    shipped = _degrees_via_shipped_semantics(rels, in_set)
    evaluated = _degrees_via_eval_adjacency(rels, in_set)

    assert shipped == evaluated, f"shipped={shipped} eval={evaluated}"
    # Pinned to VALUES, not membership. `set(shipped) == in_set` rules out the
    # empty result but survives any error that scales every degree, because
    # scaling changes no key -- and a shared scaling error also survives the
    # equality above. Only absolute values distinguish the two mirrors being
    # right from the two mirrors being wrong together.
    assert shipped == {"a": 2, "b": 2, "c": 2}, shipped


def test_repeated_and_distinct_types_are_told_apart() -> None:
    """The two multi-edge families must not collapse into each other.

    Without this, counting distinct types could be replaced by "count 1 per
    pair" and both tests above would still pass -- an implementation that
    discards the OVERRIDES signal entirely.
    """
    repeated = [("a", "CALLS", "b"), ("a", "CALLS", "b")]
    distinct = [("a", "CALLS", "b"), ("a", "OVERRIDES", "b")]
    in_set = {"a", "b"}

    assert _degrees_via_shipped_semantics(repeated, in_set) == {"a": 1, "b": 1}
    assert _degrees_via_shipped_semantics(distinct, in_set) == {"a": 2, "b": 2}
    assert _degrees_via_eval_adjacency(repeated, in_set) == {"a": 1, "b": 1}
    assert _degrees_via_eval_adjacency(distinct, in_set) == {"a": 2, "b": 2}


def test_reranker_uses_the_same_cosine_gaps_in_the_eval_and_search() -> None:
    from evals.semantic_search import reranked_semantic_ranking

    scores = {"question": {"answer": 0.91, "peer": 0.90, "helper": 0.89}}
    baseline = {query: list(hits) for query, hits in scores.items()}
    edges = {"peer": {"helper": {"CALLS"}}, "helper": {"peer": {"CALLS"}}}
    candidates = list(scores["question"])
    hits = rerank_by_graph_proximity(
        _ingestor({0: 0, 1: 1, 2: 1}),
        list(enumerate(scores["question"].values())),
    )
    expected = [candidates[hit.node_id] for hit in hits]
    assert expected == ["peer", "helper", "answer"]
    assert (
        reranked_semantic_ranking(baseline, edges, cosine_scores=scores)["question"]
        == expected
    )
    # Rank alone makes these gaps 0.5, too wide for the boost to cross.
    assert reranked_semantic_ranking(baseline, edges) == baseline
