"""Graph-only lexical BM25 fallback and hybrid RRF for `context` (#3159).

Resolves free-text tasks directly from definition names and first docstring
paragraphs when embedding search is absent or empty, and fuses lexical and
embedding rankings via reciprocal-rank fusion (RRF) when both are available.
"""

from __future__ import annotations

import math
import re
from collections import Counter
from collections.abc import Iterable, Mapping, Sequence
from typing import NamedTuple

from . import constants as cs
from . import cypher_queries as cq
from . import graph_query
from .graph_query import QueryFn
from .path_filters import matches_test_path
from .types_defs import ResultRow, SemanticSearchResult

_CAMEL_BOUNDARY = re.compile(r"(?<=[a-z0-9])(?=[A-Z])|(?<=[A-Z])(?=[A-Z][a-z])")
_WORD_RE = re.compile(r"\w+", re.ASCII)
_RAW_IDENT_RE = re.compile(r"`([^`]+)`|([A-Za-z_][\w.]*)", re.ASCII)
_NAME_WEIGHT = 3
_BM25_K1 = 1.5
_BM25_B = 0.75
_RRF_K = 60.0
_EXACT_IDENT_BONUS = 0.05
_MAX_LEXICAL_HITS = 25

_STOPWORDS: frozenset[str] = frozenset(
    {
        "a",
        "an",
        "and",
        "are",
        "as",
        "at",
        "be",
        "been",
        "by",
        "can",
        "did",
        "do",
        "does",
        "for",
        "from",
        "given",
        "has",
        "have",
        "how",
        "in",
        "into",
        "is",
        "it",
        "its",
        "make",
        "not",
        "of",
        "on",
        "onto",
        "or",
        "out",
        "over",
        "that",
        "the",
        "this",
        "to",
        "turn",
        "under",
        "up",
        "was",
        "were",
        "what",
        "when",
        "where",
        "which",
        "who",
        "why",
        "with",
    }
)


class _CandidateDoc(NamedTuple):
    qualified_name: str
    name: str
    raw_names: frozenset[str]
    term_counts: Counter[str]
    length: int


def _strip_doubled_consonant(stem: str) -> str:
    return stem[:-1] if len(stem) >= 3 and stem[-1] == stem[-2] else stem


def _stem_plural(word: str) -> str:
    if word.endswith(("ses", "xes", "zes", "ches", "shes")) and len(word) > 4:
        return word[:-2]
    if word.endswith("es") and len(word) > 4:
        return word[:-1]
    if word.endswith("s") and not word.endswith(("ss", "us", "is")):
        return word[:-1]
    return word


def _stem(word: str) -> str:
    """Light inflection stripping so plural/verb forms match definition names."""
    if len(word) <= 3:
        return word
    if word.endswith("ies") and len(word) > 4:
        return word[:-3] + "y"
    if word.endswith("ing") and len(word) > 5:
        return _strip_doubled_consonant(word[:-3])
    if word.endswith("ed") and len(word) > 4:
        return _strip_doubled_consonant(word[:-2])
    return _stem_plural(word)


def _tokenize_camel_piece(piece: str, tokens: list[str]) -> None:
    for part in _CAMEL_BOUNDARY.split(piece):
        lower = part.lower()
        if not lower or lower in _STOPWORDS:
            continue
        stemmed = _stem(lower)
        if stemmed and stemmed not in _STOPWORDS:
            tokens.append(stemmed)


def tokenize_text(text: str) -> list[str]:
    """Split identifiers (camelCase, snake_case) and prose into stemmed tokens."""
    tokens: list[str] = []
    for raw in _WORD_RE.findall(text):
        for piece in raw.split("_"):
            if piece:
                _tokenize_camel_piece(piece, tokens)
    return tokens


def _first_paragraph(docstring: str) -> str:
    lines: list[str] = []
    for raw in docstring.strip().splitlines():
        stripped = raw.strip()
        if not stripped:
            if lines:
                break
            continue
        lines.append(stripped)
    return " ".join(lines)


def _extract_query_identifiers(query: str) -> set[str]:
    """Identifiers explicitly written in a prose task (backticked or dotted/snake)."""
    found: set[str] = set()
    for quoted, bare in _RAW_IDENT_RE.findall(query):
        if quoted:
            cleaned = quoted.strip().strip("()")
            if cleaned:
                found.add(cleaned.lower())
        elif bare and (
            "_" in bare or "." in bare or any(c.isupper() for c in bare[1:])
        ):
            found.add(bare.lower())
    return found


def _tail_segments(qn: str, project: str) -> str:
    prefix = f"{project}{cs.SEPARATOR_DOT}"
    rel = qn[len(prefix) :] if qn.startswith(prefix) else qn
    # Strip Java/C# signature suffix before splitting module/class segments.
    head = rel.split("(", 1)[0]
    parts = [p for p in head.split(cs.SEPARATOR_DOT) if p]
    return " ".join(parts[-2:])


def _raw_identifiers_for(qn: str, name: str, project: str) -> frozenset[str]:
    prefix = f"{project}{cs.SEPARATOR_DOT}"
    rel = qn[len(prefix) :] if qn.startswith(prefix) else qn
    head = rel.split("(", 1)[0]
    parts = [p for p in head.split(cs.SEPARATOR_DOT) if p]
    out = {name.lower(), head.lower()}
    if len(parts) >= 2:
        out.add(f"{parts[-2]}.{parts[-1]}".lower())
    return frozenset(out)


def _build_candidate_doc(qn: str, row: ResultRow, project: str) -> _CandidateDoc | None:
    name = str(row.get(cs.KEY_NAME) or qn.rsplit(cs.SEPARATOR_DOT, 1)[-1])
    name_tokens = tokenize_text(f"{name} {_tail_segments(qn, project)}")
    doc_raw = row.get(cs.KEY_DOCSTRING)
    doc_tokens = (
        tokenize_text(_first_paragraph(doc_raw))
        if isinstance(doc_raw, str) and doc_raw.strip()
        else []
    )
    counts: Counter[str] = Counter()
    for tok in name_tokens:
        counts[tok] += _NAME_WEIGHT
    for tok in doc_tokens:
        counts[tok] += 1
    length = sum(counts.values())
    if length == 0:
        return None
    return _CandidateDoc(
        qualified_name=qn,
        name=name,
        raw_names=_raw_identifiers_for(qn, name, project),
        term_counts=counts,
        length=length,
    )


def _load_candidates(
    fetch_all: QueryFn, project: str, *, include_tests: bool = False
) -> list[_CandidateDoc]:
    owns = graph_query._owner_check(fetch_all, project)
    rows = fetch_all(
        cq.CYPHER_CONTEXT_LEXICAL_CANDIDATES,
        {cs.KEY_PROJECT_PREFIX: f"{project}{cs.SEPARATOR_DOT}"},
    )
    docs: list[_CandidateDoc] = []
    for row in rows:
        qn = str(row.get(cs.KEY_QUALIFIED_NAME) or "")
        if not qn or not owns(qn):
            continue
        path = row.get(cs.KEY_PATH)
        if not include_tests and isinstance(path, str) and matches_test_path(path):
            continue
        if (doc := _build_candidate_doc(qn, row, project)) is not None:
            docs.append(doc)
    return docs


def _bm25_scores(
    docs: Sequence[_CandidateDoc],
    query_tokens: Sequence[str],
    query_idents: set[str],
) -> list[tuple[str, float]]:
    if not docs or (not query_tokens and not query_idents):
        return []
    n_docs = len(docs)
    avgdl = sum(doc.length for doc in docs) / n_docs
    df: Counter[str] = Counter()
    unique_query = list(dict.fromkeys(query_tokens))
    for doc in docs:
        for term in unique_query:
            if term in doc.term_counts:
                df[term] += 1
    scored: list[tuple[str, float]] = []
    for doc in docs:
        score = _score_one_doc(doc, unique_query, df, n_docs, avgdl)
        if query_idents and (doc.raw_names & query_idents):
            score += 5.0
        if score > 0.0:
            scored.append((doc.qualified_name, score))
    scored.sort(key=lambda item: (-item[1], len(item[0]), item[0]))
    return scored[:_MAX_LEXICAL_HITS]


def _score_one_doc(
    doc: _CandidateDoc,
    query_terms: Sequence[str],
    df: Mapping[str, int],
    n_docs: int,
    avgdl: float,
) -> float:
    total = 0.0
    for term in query_terms:
        tf = doc.term_counts.get(term, 0)
        if tf == 0:
            continue
        freq = df[term]
        idf = math.log((n_docs - freq + 0.5) / (freq + 0.5) + 1.0)
        denom = tf + _BM25_K1 * (1.0 - _BM25_B + _BM25_B * (doc.length / avgdl))
        total += idf * (tf * (_BM25_K1 + 1.0)) / denom
    return total


def lexical_search(
    fetch_all: QueryFn, project: str, query: str
) -> tuple[list[tuple[str, float]], dict[str, frozenset[str]]]:
    """Rank project definitions by BM25 over names and first docstring paragraph."""
    docs = _load_candidates(fetch_all, project)
    query_tokens = tokenize_text(query)
    query_idents = _extract_query_identifiers(query)
    ranked = _bm25_scores(docs, query_tokens, query_idents)
    raw_map = {doc.qualified_name: doc.raw_names for doc in docs}
    return ranked, raw_map


def fuse_rrf(
    embedding_results: Sequence[SemanticSearchResult],
    lexical_ranked: Sequence[tuple[str, float]],
    query: str,
    raw_names_by_qn: Mapping[str, frozenset[str]],
) -> tuple[str | None, dict[str, float], str | None]:
    """Combine embedding and lexical rankings with reciprocal-rank fusion.

    Returns `(best_qualified_name, similarity_scores, resolved_by)`.
    """
    has_embed = bool(embedding_results)
    has_lex = bool(lexical_ranked)
    if not has_embed and not has_lex:
        return None, {}, None
    if has_embed and not has_lex:
        scores = {r["qualified_name"]: float(r["score"]) for r in embedding_results}
        best = max(embedding_results, key=lambda r: r["score"])["qualified_name"]
        return best, scores, cs.CONTEXT_RESOLVED_BY_EMBEDDING
    if has_lex and not has_embed:
        top = lexical_ranked[0][1]
        scores = {
            qn: round(score / top, 4) if top > 0 else 0.0
            for qn, score in lexical_ranked
        }
        return lexical_ranked[0][0], scores, cs.CONTEXT_RESOLVED_BY_LEXICAL
    embed_sorted = sorted(embedding_results, key=lambda r: -float(r["score"]))
    fused: dict[str, float] = {}
    _accumulate_rrf(fused, (r["qualified_name"] for r in embed_sorted))
    _accumulate_rrf(fused, (qn for qn, _score in lexical_ranked))
    query_idents = _extract_query_identifiers(query)
    if query_idents:
        for qn in list(fused):
            if raw_names_by_qn.get(qn, frozenset()) & query_idents:
                fused[qn] += _EXACT_IDENT_BONUS
    best_qn = min(fused, key=lambda qn: (-fused[qn], len(qn), qn))
    return best_qn, fused, cs.CONTEXT_RESOLVED_BY_HYBRID


def _accumulate_rrf(fused: dict[str, float], ranked_qns: Iterable[str]) -> None:
    seen: set[str] = set()
    rank = 0
    for qn in ranked_qns:
        if not qn or qn in seen:
            continue
        seen.add(qn)
        rank += 1
        fused[qn] = fused.get(qn, 0.0) + 1.0 / (_RRF_K + rank)
