"""What the tests of the JS/TS engine share (docs/reports/PHASE4_JSTS.md):
repositories written and damaged, what the engine writes of whole files' calls
(`run_edges`), and the fold a run made, to be made again on other threads or
of edited files (`Folded`).
"""

from __future__ import annotations

import random
import re
from collections.abc import Callable, Mapping, Sequence
from functools import partial
from pathlib import Path
from typing import NamedTuple

import pytest

from codebase_rag import constants as cs
from codebase_rag import engine_frame, go_engine, graph_updater, js_ts_engine
from codebase_rag.capture import CaptureSelection
from codebase_rag.engine_frame import JsTsFlowsHandle, JsTsLinkedHandle
from codebase_rag.graph_updater import GraphUpdater
from codebase_rag.parser_loader import load_parsers
from codebase_rag.parsers.frontends.protocol import SemanticFacts
from codebase_rag.types_defs import (
    GoCallRow,
    GoDefinitionLink,
    GoDefinitionRow,
    JsTsCompilerCalls,
    JsTsFileEdges,
    JsTsIndexParts,
)
from evals.cgr_graph import _StatefulIngestor

PROJECT = "demo"


class Compiled(NamedTuple):
    """A repository, and what the TypeScript compiler is said to answer on it,
    made anew for each run."""

    files: Mapping[str, str | bytes]
    facts: Callable[[], SemanticFacts]


class JsTsRows(NamedTuple):
    """A file's rows as a test writes them (`JsTsFileRows`)."""

    path: str
    nodes: Sequence[GoDefinitionRow]
    updates: Sequence[GoDefinitionRow]
    relationships: Sequence[GoDefinitionLink]
    digest: str
    pending: go_engine.GoPendingFacts | None = None


class JsTsRunEdges(NamedTuple):
    """What a run's JS/TS files write of their calls: each file's by its
    module, all of them at once, with what takes them all (`JsTsFollowed`)."""

    files: dict[str, JsTsFileEdges]
    followed: list[GoCallRow]
    flows: JsTsFlowsHandle


def run_edges(
    linked: JsTsLinkedHandle,
    modules: Sequence[str],
    compiler: JsTsCompilerCalls | None = None,
    strings: go_engine.StringCallNames | None = None,
) -> JsTsRunEdges:
    """What the engine answers for whole files (`js_ts_file_edges`)."""
    files: dict[str, JsTsFileEdges] = {}
    followed = js_ts_engine.js_ts_file_edges(
        linked, modules, files.__setitem__, compiler, strings
    )
    return JsTsRunEdges(files, *followed)


# The rows the engine writes in place of Python's pass 2 and stage 6: each
# file's Module, each definition's node and what contains it, and the CALLS an
# invoked `module.exports = function` makes at load; and those of the members
# the `parameters`, `fields`, `enum_variants` and `constants` groups ask for,
# with what declares each.
DEFINITION_LABELS = frozenset(
    {
        cs.NodeLabel.MODULE,
        cs.NodeLabel.FUNCTION,
        cs.NodeLabel.METHOD,
        cs.NodeLabel.CLASS,
        cs.NodeLabel.INTERFACE,
        cs.NodeLabel.ENUM,
        cs.NodeLabel.TYPE,
    }
)
DEFINITION_RELATIONSHIPS = frozenset(
    {
        cs.RelationshipType.CONTAINS_MODULE,
        cs.RelationshipType.DEFINES,
        cs.RelationshipType.DEFINES_METHOD,
        cs.RelationshipType.CALLS,
    }
)
MEMBER_LABELS = frozenset(
    {
        cs.NodeLabel.PARAMETER,
        cs.NodeLabel.FIELD,
        cs.NodeLabel.ENUM_VARIANT,
        cs.NodeLabel.CONSTANT,
    }
)
MEMBER_RELATIONSHIPS = frozenset(
    {
        cs.RelationshipType.HAS_PARAMETER,
        cs.RelationshipType.HAS_FIELD,
        cs.RelationshipType.HAS_VARIANT,
        cs.RelationshipType.DEFINES_CONSTANT,
    }
)


def written_repo(root: Path, files: Mapping[str, str | bytes]) -> Path:
    """`files` written under `root`."""
    for rel, data in files.items():
        path = root / rel
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(data if isinstance(data, bytes) else data.encode("utf-8"))
    return root


def damaged(rng: random.Random, source: str) -> str:
    """`source` with a few of its words lost, repeated, swapped or put in,
    so its tree holds what the parser recovers."""
    words = re.findall(r"\s+|\w+|.", source, re.DOTALL)
    for _ in range(1 + rng.randrange(5)):
        at, other = rng.randrange(len(words)), rng.randrange(len(words))
        match rng.randrange(4):
            case 0:
                words[at] = ""
            case 1:
                words[at] += words[other]
            case 2:
                words[at], words[other] = words[other], words[at]
            case _:
                words[at] += rng.choice(("{", "}", "(", ")", "=>", "class ", "`"))
    return "".join(words)


class Folded:
    """A repository indexed, with the fold its run made of the JS/TS files,
    which is let go of once the run took what it needs."""

    def __init__(
        self, repo: Path, scratch: Path, capture: CaptureSelection | None = None
    ) -> None:
        parsers, queries = load_parsers()
        if not cs.JS_TS_LANGUAGES <= set(parsers):
            pytest.skip("the JS/TS parsers are not available")
        self.repo = repo
        folds: list[tuple[JsTsIndexParts, partial[JsTsIndexParts]]] = []

        def keeping[**P](
            fold: Callable[P, JsTsIndexParts],
        ) -> Callable[P, JsTsIndexParts]:
            def run(*args: P.args, **kwargs: P.kwargs) -> JsTsIndexParts:
                parts = fold(*args, **kwargs)
                folds.append((parts, partial(fold, *args, **kwargs)))
                return parts

            return run

        with pytest.MonkeyPatch.context() as patch:
            patch.setattr(
                js_ts_engine, "js_ts_index", keeping(js_ts_engine.js_ts_index)
            )
            if capture is not None:
                patch.setattr(graph_updater, "default_capture", lambda: capture)
            updater = GraphUpdater(
                ingestor=_StatefulIngestor(),
                repo_path=repo,
                parsers=parsers,
                queries=queries,
                project_name=PROJECT,
                skip_embeddings=True,
                state_dir=scratch / "state",
            )
            updater.run(force=True)
        self.updater = updater
        # The run's own; one in `--engine-mode both` can run beside it.
        self.parts, self._again = folds[0]

    def again(self, threads: int | None = None) -> JsTsIndexParts:
        """The fold made again of what is on the disk, on `threads`, all of
        them where not said."""
        if threads is None:
            return self._again(read=None)
        made = engine_frame.new_engine(threads)
        assert made is not None, "the extension lacks the engine; rebuild it"
        with pytest.MonkeyPatch.context() as patch:
            patch.setattr(engine_frame, "engine", lambda: made)
            return self._again(read=None)


def linked_of(parts: JsTsIndexParts) -> JsTsLinkedHandle:
    """What a fold left for the calls."""
    assert parts.linked is not None
    return parts.linked
