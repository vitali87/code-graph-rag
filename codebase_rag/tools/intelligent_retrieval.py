"""Execute bounded MCP retrieval plans within the caller's graph read lock."""

from collections.abc import Iterable, Iterator
from functools import cached_property
from typing import Literal

from pydantic import BaseModel, Field, ValidationError

from .. import constants as cs
from .. import cypher_queries as cq
from .. import graph_query
from ..services import QueryProtocol
from ..types_defs import JsonValue, RetrievalHopInput
from ..utils.dependencies import has_semantic_dependencies
from .retrieval_plan import Hop, RetrievalPlan, SearchRequest
from .semantic_search import semantic_code_search


class Hit(BaseModel):
    qualified_name: str
    node_id: int | None = None
    path: str | None = None
    label: str | None = None
    score: float | None = None
    steps: list[int] = Field(default_factory=list)
    via: list[str] = Field(default_factory=list)


class HopResult(BaseModel):
    step: int
    type: str
    query: str
    extract: str
    depends_on: list[int]
    status: Literal["ok", "empty", "failed", "blocked"] = "empty"
    reason: str | None = None
    extracted: list[str | int] = Field(default_factory=list)
    results: list[Hit] = Field(default_factory=list)


class SearchResult(BaseModel):
    project: str
    status: Literal["complete", "partial", "fallback", "stopped"]
    confidence: float | None = None
    stopped_by: str | None = None
    hops: list[HopResult]
    merged: list[Hit]
    final: list[Hit]


def _merge(hits: Iterable[Hit]) -> list[Hit]:
    # A later mention adds provenance without changing the earlier hop's evidence.
    seen: dict[str, Hit] = {}
    for hit in hits:
        if (other := seen.get(hit.qualified_name)) is None:
            seen[hit.qualified_name] = hit.model_copy(deep=True)
            continue
        other.steps.extend(step for step in hit.steps if step not in other.steps)
        other.via.extend(name for name in hit.via if name not in other.via)
        if hit.score is not None and (other.score is None or hit.score > other.score):
            other.score = hit.score
    return list(seen.values())


def _extract(hop: Hop, hits: list[Hit]) -> list[str | int]:
    if hop.extract == "file_paths":
        return list(dict.fromkeys(h.path for h in hits if h.path))
    if hop.extract == "entity_ids":
        return [h.node_id for h in hits if h.node_id is not None]
    return [h.qualified_name for h in hits]


class _HopFailure(Exception):
    pass


class _Search:
    def __init__(self, store: QueryProtocol, project: str, top_k: int):
        self.store = store
        self.fetch = store.fetch_all
        self.project = project
        self.limit = top_k
        self.owns = graph_query._strict_owner_check(self.fetch, project)

    @cached_property
    def tests(self) -> graph_query.ReachIndex:
        return graph_query.ReachIndex.build(self.fetch, self.project)

    def _hydrate(self, candidates: Iterable[Hit]) -> Iterator[Hit]:
        # In particular a vector store can hold stale ids after a rebuild.
        # Bind them to the current names and require ownership at both ends.
        hits = [h for h in candidates if self.owns(h.qualified_name)]
        if not hits:
            return
        rows = self.fetch(
            cq.CYPHER_RETRIEVAL_HITS,
            {cs.KEY_QNS: list(dict.fromkeys(h.qualified_name for h in hits))},
        )
        by_name = {
            row[cs.KEY_QUALIFIED_NAME]: row
            for row in rows
            if isinstance(row.get(cs.KEY_QUALIFIED_NAME), str)
        }
        for hit in hits:
            if not (row := by_name.get(hit.qualified_name)):
                continue
            node_id = row.get(cs.KEY_NODE_ID)
            if not isinstance(node_id, int) or (
                hit.node_id is not None and node_id != hit.node_id
            ):
                continue
            hit.node_id = node_id
            label = row.get(cs.KEY_LABEL)
            path = row.get(cs.KEY_PATH)
            hit.label = label if isinstance(label, str) else None
            hit.path = path if isinstance(path, str) else None
            yield hit

    def _neighbors(self, op: str, seed: str) -> Iterator[str]:
        if op == cs.MCPToolName.TESTS_REACHING:
            yield from (
                row["qualified_name"] for row in self.tests.tests_reaching(seed)
            )
        elif op == cs.MCPToolName.CALLERS:
            yield from (
                row["qualified_name"]
                for row in graph_query.callers(self.fetch, self.project, seed)
            )
        elif op == cs.MCPToolName.CALLEES:
            yield from (
                row["qualified_name"]
                for row in graph_query.callees(self.fetch, self.project, seed)
            )
        elif op == cs.MCPToolName.IMPLEMENTORS:
            yield from (
                row["qualified_name"]
                for row in graph_query.implementors(self.fetch, self.project, seed)
            )
        elif op == cs.MCPToolName.OVERRIDES:
            yield from (
                row["qualified_name"]
                for row in graph_query.overrides(self.fetch, self.project, seed)
            )

    def _graph_endpoints(self, text: str) -> Iterator[Hit]:
        rows = graph_query.endpoints(self.fetch, self.project)
        if not rows and graph_query.capture_gap(
            self.fetch, self.project, frozenset({cs.RelationshipType.EXPOSES})
        ):
            raise _HopFailure(cs.RETRIEVAL_NO_ENDPOINTS)
        needle = text.casefold()
        for row in rows:
            if needle in row["endpoint"].casefold():
                yield Hit(qualified_name=row["handler"])

    def _graph_seeds(self, text: str, inputs: list[Hit]) -> tuple[list[str], str]:
        seeds = [h.qualified_name for h in inputs]
        if seeds:
            return seeds, text
        if not text:
            raise _HopFailure(cs.RETRIEVAL_MISSING_SEED)
        resolved = [
            h["qualified_name"]
            for h in graph_query.resolve(self.fetch, self.project, text)
            if self.owns(h["qualified_name"])
        ]
        return resolved[: self.limit], ""

    def _graph_neighbors(self, op: str, seed: str, filter_text: str) -> Iterator[Hit]:
        seen: set[str] = set()
        needle = filter_text.casefold()
        for name in self._neighbors(op, seed):
            if name in seen or not self.owns(name) or needle not in name.casefold():
                continue
            seen.add(name)
            yield Hit(qualified_name=name, via=[seed])
            if len(seen) == self.limit:
                break

    def _graph(self, query: str, inputs: list[Hit]) -> Iterator[Hit]:
        op, _, text = query.partition(" ")
        text = text.strip()
        if op == cs.MCPToolName.ENDPOINTS:
            yield from self._graph_endpoints(text)
            return
        if op not in (
            cs.MCPToolName.CALLERS,
            cs.MCPToolName.CALLEES,
            cs.MCPToolName.TESTS_REACHING,
            cs.MCPToolName.IMPLEMENTORS,
            cs.MCPToolName.OVERRIDES,
        ):
            target = text if op == cs.MCPToolName.RESOLVE else query
            for symbol in graph_query.resolve(self.fetch, self.project, target):
                yield Hit(qualified_name=symbol["qualified_name"])
            return
        seeds, filter_text = self._graph_seeds(text, inputs)
        # Each dependency has already been limited. Truncating the union here
        # could discard an entire branch and hide a second route to the same hit.
        for seed in seeds:
            yield from self._graph_neighbors(op, seed, filter_text)

    def _semantic_hits(self, hop: Hop, parents: list[HopResult]) -> list[Hit]:
        if not has_semantic_dependencies():
            raise _HopFailure(cs.RETRIEVAL_UNAVAILABLE)
        query = hop.query
        names = [
            str(value)
            for parent in parents
            if parent.extract == "symbols"
            for value in parent.extracted
        ]
        if names:
            query += " " + " ".join(names)[: cs.RETRIEVAL_QUERY_LIMIT]
        constrained = [p for p in parents if p.extract != "symbols"]
        # `semantic_code_search` filters by `project.` prefix only, so dotted
        # child projects (`shop.private.*`) or stale vector ids can occupy the
        # leading ranks; scan a wider window and expand when filtering rejects
        # the whole batch before `self.limit` owned hits survive.
        window = max(self.limit, cs.RETRIEVAL_SEMANTIC_WINDOW)
        max_window = cs.RETRIEVAL_SEMANTIC_WINDOW * 8
        while True:
            raw = semantic_code_search(
                self.store, query, top_k=window, project=self.project
            )
            hits = _merge(
                self._hydrate(
                    Hit(
                        qualified_name=result["qualified_name"],
                        node_id=result["node_id"],
                        score=result["score"],
                    )
                    for result in raw
                )
            )
            if constrained:
                hits = [h for h in hits if any(_matches(h, p) for p in constrained)]
            if len(hits) >= self.limit or window >= max_window:
                return hits
            window = min(window * 2, max_window)

    def run(self, hop: Hop, parents: list[HopResult]) -> HopResult:
        step = HopResult(
            step=hop.step,
            type=hop.type,
            query=hop.query,
            extract=hop.extract,
            depends_on=hop.parents,
        )
        if any(not p.extracted for p in parents):
            step.status = "blocked"
            step.reason = cs.RETRIEVAL_BLOCKED
            return step
        try:
            if hop.type == "semantic":
                hits = self._semantic_hits(hop, parents)
            else:
                inputs = _merge(h for p in parents for h in p.results)
                hits = _merge(self._hydrate(self._graph(hop.query, inputs)))
                if parents and not any(h.via for h in hits):
                    hits = [h for h in hits if any(_matches(h, p) for p in parents)]
            step.results = hits[: self.limit]
            for hit in step.results:
                hit.steps = [hop.step]
            step.extracted = _extract(hop, step.results)
            if step.results:
                step.status = "ok"
        except _HopFailure as failure:
            step.status = "failed"
            step.reason = str(failure)
        except Exception:
            step.status = "failed"
            step.reason = cs.RETRIEVAL_FAILED
        return step


def _matches(hit: Hit, parent: HopResult) -> bool:
    if parent.extract == "entity_ids":
        return hit.node_id in parent.extracted
    if parent.extract == "file_paths":
        return hit.path in parent.extracted
    return hit.qualified_name in parent.extracted


def _stop(result: HopResult, conditions: list[str], limit: int) -> str | None:
    for condition in conditions:
        if condition == cs.RETRIEVAL_ENOUGH:
            if len(result.results) >= limit:
                return condition
        elif result.results and (score := result.results[0].score) is not None:
            if score > float(condition.removeprefix(cs.RETRIEVAL_THRESHOLD)):
                return condition
    return None


def _run_fallback_hops(search: _Search, question: str, hops: list[HopResult]) -> None:
    for kind in ("graph", "semantic"):
        attempt = Hop(step=len(hops) + 1, type=kind, query=question, depends_on=[])
        result = search.run(attempt, [])
        hops.append(result)
        if result.results:
            break


def _search_status(
    fallback: bool, hops: list[HopResult], stopped: str | None
) -> Literal["complete", "partial", "fallback", "stopped"]:
    if fallback:
        return "fallback"
    if any(h.status != "ok" for h in hops):
        return "partial"
    if stopped:
        return "stopped"
    return "complete"


def retrieve(
    store: QueryProtocol, project: str, request: SearchRequest
) -> SearchResult:
    search = _Search(store, project, request.top_k)
    hops: list[HopResult] = []
    strategy = request.strategy
    stopped = None
    if strategy is not None:
        for hop in strategy.plan:
            result = search.run(hop, [hops[i - 1] for i in hop.parents])
            hops.append(result)
            if stopped := _stop(result, strategy.stop_conditions, request.top_k):
                break
    # A failed dependent step cannot become an unconstrained search.
    # Keep its last useful inputs. Only a plan with no evidence starts over.
    fallback = not any(h.results for h in hops)
    if fallback:
        _run_fallback_hops(search, request.question, hops)
    consumed = {step for h in hops if h.results for step in h.depends_on}
    merged = _merge(hit for h in hops for hit in h.results)
    final = _merge(hit for h in hops if h.step not in consumed for hit in h.results)
    return SearchResult(
        project=project,
        status=_search_status(fallback, hops, stopped),
        confidence=strategy.confidence if strategy else None,
        stopped_by=stopped,
        hops=hops,
        merged=merged,
        final=final[: request.top_k],
    )


def search_response(
    store: QueryProtocol,
    project: str,
    natural_language_query: str,
    plan: list[RetrievalHopInput] | None,
    top_k: int,
    stop_conditions: list[str] | None,
    confidence: float | None,
) -> dict[str, JsonValue]:
    try:
        strategy = None
        if plan is not None or stop_conditions or confidence is not None:
            strategy = RetrievalPlan.model_validate(
                {
                    "plan": plan,
                    "stop_conditions": stop_conditions or [],
                    "confidence": confidence,
                }
            )
        request = SearchRequest(
            question=natural_language_query, top_k=top_k, strategy=strategy
        )
    except ValidationError as error:
        return {
            cs.DICT_KEY_ERROR: cs.RETRIEVAL_PLAN_ERROR.format(
                reason=error.errors()[0]["msg"]
            )
        }
    return retrieve(store, project, request).model_dump(exclude_none=True)
