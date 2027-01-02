"""What the comparisons of the JS/TS engine with Python share
(docs/reports/PHASE4_JSTS.md): a repository indexed with JS/TS on Python, and
the engine's fold of the same files made beside it (`FoldedBeside`); and for
the call pass (step 7), what Python's answered for each caller, recorded as
it ran (`Recorder`, `Indexed`).

`test_js_ts_engine_types.py` records the types of each caller's variables
and `test_js_ts_engine_accessors.py` the getters and setters its member
accesses run; `test_js_ts_engine_files.py` records whole files. Each names
what it records by a `Recorder` of its own and asks the engine for the same
callers through `Indexed.linked`.
"""

from __future__ import annotations

import random
import re
from collections.abc import Callable, Mapping, Sequence
from functools import partial
from pathlib import Path
from typing import NamedTuple

import pytest
from tree_sitter import Node

from codebase_rag import constants as cs
from codebase_rag import go_engine, js_ts_engine
from codebase_rag.engine_frame import JsTsFlowsHandle, JsTsLinkedHandle
from codebase_rag.graph_updater import GraphUpdater
from codebase_rag.index_engine import parse_index_engine
from codebase_rag.parser_loader import load_parsers
from codebase_rag.parsers.frontends.protocol import SemanticFacts
from codebase_rag.parsers.string_call import load_string_call_specs
from codebase_rag.parsers.ts_frontend.bindings import TsBindings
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
# Every language of the family on Rust, and on Python.
SELECTION = ",".join(f"{language}=rust" for language in sorted(cs.JS_TS_LANGUAGES))
ON_PYTHON = SELECTION.replace("=rust", "=python")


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


class FoldedBeside:
    """The engine's fold of the files `updater` indexes with JS/TS on Python,
    made at stage 6, where a run on the engine makes its own, from the
    walk and from what Python's pass 2 left. Nothing of it reaches the run:
    what the run holds and writes is Python's, and the fold is held to it.
    Its own run's alone, as a run of another updater can go on beside it."""

    def __init__(self, updater: GraphUpdater) -> None:
        self.updater = updater
        self.parts: JsTsIndexParts | None = None
        # The run's JS/TS files' bytes, by path from the root, and the fold
        # to make with the bytes it holds of them.
        self._sources: dict[str, bytes] = {}
        self._fold: Callable[[Mapping[str, bytes]], JsTsIndexParts] | None = None

    def patch(self, patch: pytest.MonkeyPatch) -> None:
        hand_back = GraphUpdater._hand_back_js_ts_index

        def folding(asked: GraphUpdater) -> None:
            if asked is self.updater:
                self._fold = self._folding()
                self.parts = self.again()
            hand_back(asked)

        patch.setattr(GraphUpdater, "_hand_back_js_ts_index", folding)

    def again(self, held: bool = True) -> JsTsIndexParts:
        """The fold made again, of the same bytes, or with none `held` from
        the disk, where the engine reads the files as it reads an unchanged
        one of a sync."""
        assert self._fold is not None, "the run did not reach stage 6"
        return self._fold(self._sources if held else {})

    def _folding(self) -> Callable[[Mapping[str, bytes]], JsTsIndexParts]:
        updater = self.updater
        files = updater._walked_files()
        modules = updater.factory.definition_processor.module_qn_to_file_path
        claims = updater._engine_claims(files)
        held = js_ts_engine.held_names(updater.function_registry, modules)
        groups = updater._js_ts_member_groups()
        self._sources = {
            key: path.read_bytes()
            for path, key in files
            if js_ts_engine.is_js_ts_path(path)
        }
        elements = [
            (folder.as_posix(), qn)
            for folder, qn in updater.factory.structure_processor.structural_elements.items()
        ]
        compiler = updater.factory.import_processor.ts_bindings.links()
        others = partial(
            js_ts_engine.other_bases,
            updater.function_registry,
            updater.simple_name_lookup,
            modules,
            {path: index for index, (path, _key) in enumerate(files)},
        )

        rows_paths = sorted(self._sources)

        def fold(sources: Mapping[str, bytes]) -> JsTsIndexParts:
            read, _slots = js_ts_engine.js_ts_read_ahead(
                updater.repo_path,
                updater.project_name,
                claims,
                updater.exclude_paths,
                updater.unignore_paths,
                sources,
                groups,
            )
            return js_ts_engine.js_ts_index(
                updater.repo_path,
                updater.project_name,
                claims,
                updater.exclude_paths,
                updater.unignore_paths,
                held,
                others,
                rows_paths=rows_paths,
                elements=elements,
                groups=groups,
                index=True,
                calls=True,
                compiler=compiler,
                read=read,
            )

        return fold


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

        patch.setattr(TsBindings, "expression_type", checked)


class Indexed[R: Recorder]:
    """A repository Python indexed, with what a recorder saw of its run and
    what the engine's fold of the same files, made beside it, left for the
    call pass."""

    def __init__(
        self, repo: Path, scratch: Path, recorder: Callable[[GraphUpdater], R]
    ) -> None:
        self.repo = repo
        with pytest.MonkeyPatch.context() as patch:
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
                index_engine=parse_index_engine(ON_PYTHON),
            )
            self.python = recorder(updater)
            self.python.patch(patch)
            fold = FoldedBeside(updater)
            fold.patch(patch)
            updater.run(force=True)
        parts = fold.parts
        assert parts is not None, "the run did not reach stage 6"
        assert parts.linked is not None
        self.fold = fold
        self.linked: JsTsLinkedHandle = parts.linked
        self.paths = {folded.module_qn: folded.file.path for folded in parts.files}
        # The dispatchers `.cgr.toml` declares, whose strings name a call.
        self.strings = go_engine.string_call_names(
            load_string_call_specs(repo),
            updater.function_registry,
            updater.simple_name_lookup,
        )

    def linked_to_the_disk(self) -> JsTsLinkedHandle:
        """What the fold leaves the call pass when the run holds the bytes of
        no file, as of those a sync leaves alone."""
        linked = self.fold.again(held=False).linked
        assert linked is not None
        return linked

    def source(self, qualified_name: str) -> bytes:
        """The bytes of the file a definition is in, or a module is."""
        module_qn = max(
            (qn for qn in self.paths if f"{qualified_name}.".startswith(f"{qn}.")),
            key=len,
        )
        return (self.repo / self.paths[module_qn]).read_bytes()
