"""What the comparisons of the JS/TS call pass share
(docs/reports/PHASE4_JSTS.md, step 7): a repository indexed on Python under
the preview, so the engine folds the same files beside it, with what
Python's call pass answered for each caller recorded as it ran.

`test_js_ts_engine_types.py` records the types of each caller's variables
and `test_js_ts_engine_accessors.py` the getters and setters its member
accesses run; `test_js_ts_engine_files.py` records whole files. Each names
what it records by a `Recorder` of its own and asks the engine for the same
callers through `Indexed.linked`.
"""

from __future__ import annotations

import random
import re
from collections.abc import Callable, Mapping
from pathlib import Path

import pytest
from tree_sitter import Node

from codebase_rag import constants as cs
from codebase_rag import go_engine, index_engine, js_ts_engine
from codebase_rag.engine_frame import JsTsLinkedHandle
from codebase_rag.graph_updater import GraphUpdater
from codebase_rag.index_engine import parse_index_engine
from codebase_rag.parser_loader import load_parsers
from codebase_rag.parsers.string_call import load_string_call_specs
from codebase_rag.parsers.ts_frontend.bindings import TsBindings
from codebase_rag.types_defs import JsTsIndexParts
from evals.cgr_graph import _StatefulIngestor

PROJECT = "demo"
SELECTION = ",".join(f"{language}=rust" for language in sorted(cs.JS_TS_LANGUAGES))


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


def on_pythons_call_pass(patch: pytest.MonkeyPatch, updater: GraphUpdater) -> None:
    """Have Python's call pass walk `updater`'s JS/TS files under the preview
    too, its own alone: what that pass answers, or leaves in the tables it
    fills, is what the engine is held to."""
    real = GraphUpdater._js_ts_calls_on_the_engine

    def on_the_engine(asked: GraphUpdater) -> bool:
        return asked is not updater and real(asked)

    patch.setattr(GraphUpdater, "_js_ts_calls_on_the_engine", on_the_engine)


class Recorder:
    """What `updater`'s run showed of itself: each expression's class the
    TypeScript compiler gave it. A comparison adds what it compares."""

    def __init__(self, updater: GraphUpdater) -> None:
        self.updater = updater
        self.expression_types: dict[tuple[str, int, int], str] = {}

    def patch(self, patch: pytest.MonkeyPatch) -> None:
        expression_type = TsBindings.expression_type

        def checked(bindings: TsBindings, module: str, node: Node) -> str | None:
            found = expression_type(bindings, module, node)
            if found and (file := bindings._key(module)):
                row, column = node.start_point
                self.expression_types[file, row + 1, column] = found
            return found

        def linking[**P](
            original: Callable[P, JsTsIndexParts],
        ) -> Callable[P, JsTsIndexParts]:
            def run(*args: P.args, **kwargs: P.kwargs) -> JsTsIndexParts:
                kwargs["calls"] = True
                return original(*args, **kwargs)

            return run

        patch.setattr(TsBindings, "expression_type", checked)
        on_pythons_call_pass(patch, self.updater)
        patch.setattr(js_ts_engine, "js_ts_index", linking(js_ts_engine.js_ts_index))


class Indexed[R: Recorder]:
    """A repository Python indexed, with what a recorder saw of its run and
    what the engine's fold of the same files left for the call pass."""

    def __init__(
        self, repo: Path, scratch: Path, recorder: Callable[[GraphUpdater], R]
    ) -> None:
        self.repo = repo
        with pytest.MonkeyPatch.context() as patch:
            patch.setattr(index_engine, "PREVIEW", cs.JS_TS_LANGUAGES)
            parsers, queries = load_parsers()
            if not cs.JS_TS_LANGUAGES <= set(parsers):
                pytest.skip("the JS/TS parsers are not available")
            updater = GraphUpdater(
                ingestor=_StatefulIngestor(),
                repo_path=repo,
                parsers=parsers,
                queries=queries,
                project_name=PROJECT,
                skip_embeddings=True,
                state_dir=scratch / "state",
                index_engine=parse_index_engine(SELECTION),
            )
            self.python = recorder(updater)
            self.python.patch(patch)
            updater.run(force=True)
        parts = updater.js_ts_engine_index
        assert parts is not None, "the preview did not fold the JS/TS files"
        assert parts.linked is not None
        self.linked: JsTsLinkedHandle = parts.linked
        self.paths = {folded.module_qn: folded.file.path for folded in parts.files}
        # The dispatchers `.cgr.toml` declares, whose strings name a call.
        self.strings = go_engine.string_call_names(
            load_string_call_specs(repo),
            updater.function_registry,
            updater.simple_name_lookup,
        )

    def source(self, qualified_name: str) -> bytes:
        """The bytes of the file a definition is in, or a module is."""
        module_qn = max(
            (qn for qn in self.paths if f"{qualified_name}.".startswith(f"{qn}.")),
            key=len,
        )
        return (self.repo / self.paths[module_qn]).read_bytes()
