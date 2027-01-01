"""The repositories the JavaScript and TypeScript tests index, and what cgr
answered on each (`recorded_answers.py`).

`fixtures/js_ts_answers` was recorded from Python's JavaScript and TypeScript
code before it is deleted, with every capture group on, while it still ran
beside the Rust engine (docs/reports/PHASE4_JSTS.md, section 7). Its
repositories are the corners of the engine's tests, one repository each; those
of a run after an edit, as the edit leaves them; files each corpus of those
tests generates, whole and damaged; and `corpus`, every source the JavaScript
and TypeScript tests wrote when the answers were recorded. `COMPILED` holds
the repositories indexed with answers of the TypeScript compiler, which are
invented, as no answer of it may part what two runs make of it;
`REALLY_COMPILED` those it answers for itself. What each
specifier of `test_js_ts_engine_resolution.py` resolves to is held beside them,
under `resolution`.

A change that moves a graph on purpose records the answers again, and the
pull request says why the lines moved:

    CGR_RECORD_JS_TS_ANSWERS=1 CGR_TEST_TYPESCRIPT=evals/oracles/ts_oracle/node_modules/typescript/lib/typescript.js python -m pytest codebase_rag/tests/test_js_ts_engine_recorded.py codebase_rag/tests/test_js_ts_engine_real_compiler.py codebase_rag/tests/test_js_ts_engine_resolution.py
"""

from __future__ import annotations

import random
from collections.abc import Callable, Mapping
from typing import NamedTuple

from codebase_rag.parser_loader import load_parsers
from codebase_rag.tests.js_ts_accessors_corpus import (
    ACCESSORS_LIBRARY,
    generated_accessor_sources,
)
from codebase_rag.tests.js_ts_calls_harness import Compiled, damaged
from codebase_rag.tests.js_ts_edges_corpus import (
    EDGES_LIBRARY,
    generated_edge_sources,
)
from codebase_rag.tests.js_ts_engine_corpus import (
    generated_definition_sources,
    written_snippets,
)
from codebase_rag.tests.js_ts_files_corpus import (
    FILES_LIBRARY,
    generated_file_sources,
)
from codebase_rag.tests.js_ts_flow_corpus import (
    FLOW_LIBRARY,
    generated_flow_sources,
)
from codebase_rag.tests.js_ts_names_corpus import (
    NAMES_LIBRARY,
    generated_name_sources,
)
from codebase_rag.tests.js_ts_types_corpus import (
    TYPES_LIBRARY,
    generated_typed_sources,
)
from codebase_rag.tests.recorded_answers import JS_TS_ANSWERS
from codebase_rag.tests.test_js_ts_engine_accessors import CORNERS as ACCESSORS
from codebase_rag.tests.test_js_ts_engine_accessors import NO_ACCESSOR
from codebase_rag.tests.test_js_ts_engine_accessors import TOLD as TOLD_ACCESSOR
from codebase_rag.tests.test_js_ts_engine_call_edges import CALLS_WRITTEN, SAID, say
from codebase_rag.tests.test_js_ts_engine_call_edges import CORNERS as EDGES
from codebase_rag.tests.test_js_ts_engine_call_edges import _invented as invented_calls
from codebase_rag.tests.test_js_ts_engine_call_pass import _CONFIGURED
from codebase_rag.tests.test_js_ts_engine_call_pass import _FILES as CALLED_ACROSS
from codebase_rag.tests.test_js_ts_engine_callees import CORNERS as CALLEES
from codebase_rag.tests.test_js_ts_engine_compiler_links import BASES, IMPORTS
from codebase_rag.tests.test_js_ts_engine_compiler_links import (
    _invented as invented_links,
)
from codebase_rag.tests.test_js_ts_engine_components import _COMPONENTS
from codebase_rag.tests.test_js_ts_engine_definition_facts import (
    _MIXED,
    _MIXED_EDIT,
    _MIXED_REINGESTED,
)
from codebase_rag.tests.test_js_ts_engine_definition_props import (
    CORNERS,
    FACTS_CORNERS,
    FOLD_CORNERS,
)
from codebase_rag.tests.test_js_ts_engine_definition_rows import (
    _EDIT,
    _EDITED,
    _MEMBERS,
    _REINGESTED,
)
from codebase_rag.tests.test_js_ts_engine_exports import _SYNC_EDIT, _SYNCED
from codebase_rag.tests.test_js_ts_engine_exports import REPOSITORIES as EXPORTS
from codebase_rag.tests.test_js_ts_engine_files import CORNERS as FILES
from codebase_rag.tests.test_js_ts_engine_files import ELEMENTS
from codebase_rag.tests.test_js_ts_engine_flow import CORNERS as FLOW
from codebase_rag.tests.test_js_ts_engine_flow import DISPATCHED, generated_dispatches
from codebase_rag.tests.test_js_ts_engine_hand_back import (
    _EDITS as HAND_BACK_EDITS,
)
from codebase_rag.tests.test_js_ts_engine_hand_back import (
    _SYNCED as HAND_BACK_SYNCED,
)
from codebase_rag.tests.test_js_ts_engine_hand_back import SHARED_NAMES
from codebase_rag.tests.test_js_ts_engine_io_view import IO_CORNERS, generated_files
from codebase_rag.tests.test_js_ts_engine_names import CORNERS as NAMES
from codebase_rag.tests.test_js_ts_engine_names import TOLD as TOLD_NAME
from codebase_rag.tests.test_js_ts_engine_resolution import RESOLUTION_CORNERS
from codebase_rag.tests.test_js_ts_engine_types import CORNERS as TYPES
from codebase_rag.tests.test_js_ts_engine_types import TOLD as TOLD_TYPE

type Files = Mapping[str, str | bytes]
type _Sources = Callable[[random.Random, int], list[tuple[str, str]]]

CORPUS = "corpus"

_SEED = 5301
_GENERATED = 30
_DAMAGED = 15


class _Corpus(NamedTuple):
    """Files written from a seed, and those they import from."""

    library: Mapping[str, str]
    sources: _Sources


_CORPORA = {
    "accessors": _Corpus(ACCESSORS_LIBRARY, generated_accessor_sources),
    "definitions": _Corpus({}, generated_definition_sources),
    "edges": _Corpus(EDGES_LIBRARY, generated_edge_sources),
    "files": _Corpus(FILES_LIBRARY, generated_file_sources),
    "flow": _Corpus(FLOW_LIBRARY, generated_flow_sources),
    "names": _Corpus(NAMES_LIBRARY, generated_name_sources),
    "types": _Corpus(TYPES_LIBRARY, generated_typed_sources),
}


def _generated(corpus: _Corpus) -> dict[str, str | bytes]:
    """Files of `corpus`, and others of it with a few bytes of each lost."""
    rng = random.Random(_SEED)
    whole = corpus.sources(rng, _GENERATED)
    broken = [
        (extension, damaged(rng, text))
        for extension, text in corpus.sources(rng, _DAMAGED)
    ]
    return {
        **corpus.library,
        **{f"g{at:04d}{extension}": text for at, (extension, text) in enumerate(whole)},
        **{
            f"d{at:04d}{extension}": text for at, (extension, text) in enumerate(broken)
        },
    }


REPOSITORIES: dict[str, Files] = {
    **{f"definitions/{name}": files for name, files in CORNERS.items()},
    **{f"fold/{name}": files for name, files in FOLD_CORNERS.items()},
    **{f"facts/{name}": files for name, files in FACTS_CORNERS.items()},
    **{
        f"exports/{name}": files
        for name, files in EXPORTS.items()
        if not name.startswith("fold_")
    },
    **{f"shared/{name}": files for name, files in SHARED_NAMES.items()},
    **{f"components/{name}": files for name, files in _COMPONENTS.items()},
    **{f"types/{name}": corner.files for name, corner in TYPES.items()},
    **{f"accessors/{name}": corner.files for name, corner in ACCESSORS.items()},
    **{f"names/{name}": corner.files for name, corner in NAMES.items()},
    **{f"callees/{name}": corner.files for name, corner in CALLEES.items()},
    **{f"edges/{name}": corner.files for name, corner in EDGES.items()},
    **{f"files/{name}": corner.files for name, corner in FILES.items()},
    **{f"flow/{name}": corner.files for name, corner in FLOW.items()},
    **{f"io/{name}": files for name, files in IO_CORNERS.items()},
    **{f"imports/{name}": files for name, files in RESOLUTION_CORNERS.items()},
    **{f"written/{name}": files for name, files in CALLS_WRITTEN.items()},
    "written/a_config_for_each_call": _CONFIGURED,
    "written/calls_across_files": CALLED_ACROSS,
    "written/members_of_each_kind": _MEMBERS,
    "written/no_accessor": NO_ACCESSOR,
    "written/other_languages_between": _MIXED,
    "written/strings_that_name_a_call": DISPATCHED,
    "synced/definitions": {**_EDITED, **_EDIT, **_REINGESTED},
    "synced/exports": {**_SYNCED, **_SYNC_EDIT},
    "synced/other_languages_between": {
        **_MIXED,
        **_MIXED_EDIT,
        **_MIXED_REINGESTED,
    },
    **{
        f"synced/hand_back_{at}": {**HAND_BACK_SYNCED, edited: text}
        for at, (edited, text) in enumerate(HAND_BACK_EDITS.items())
    },
    **{f"generated/{name}": _generated(corpus) for name, corpus in _CORPORA.items()},
    "generated/dispatches": generated_dispatches(_SEED, _GENERATED),
    "generated/io": generated_files(_SEED, _GENERATED),
}


def _with_links(files: Files) -> Compiled:
    texts = {path: text for path, text in files.items() if isinstance(text, str)}
    return Compiled(files, lambda: invented_links(texts, load_parsers()[0], _SEED))


def _undamaged(corpus: _Corpus) -> dict[str, str]:
    return {
        **corpus.library,
        **{
            f"g{at:04d}{extension}": text
            for at, (extension, text) in enumerate(
                corpus.sources(random.Random(_SEED), _GENERATED)
            )
        },
    }


def _with_calls(corpus: _Corpus) -> Compiled:
    files = _undamaged(corpus)
    return Compiled(files, lambda: invented_calls(files, _SEED))


COMPILED: dict[str, Compiled] = {
    **{
        f"compiled/fold/{name}": _with_links(files)
        for name, files in FOLD_CORNERS.items()
    },
    "compiled/definitions": _with_links(REPOSITORIES["generated/definitions"]),
    **{f"compiled/calls/{name}": say(name) for name in SAID},
    **{f"compiled/imports/{name}": told for name, told in IMPORTS.items()},
    "compiled/accessor_of_a_call": TOLD_ACCESSOR,
    "compiled/bases": BASES,
    "compiled/elements": ELEMENTS,
    "compiled/name_of_a_chain": TOLD_NAME,
    "compiled/type_of_a_call": TOLD_TYPE,
    "compiled/edges": _with_calls(_CORPORA["edges"]),
    "compiled/files": _with_calls(_CORPORA["files"]),
}

# Those the compiler itself answers for (`test_js_ts_engine_real_compiler.py`).
REALLY_COMPILED: dict[str, Files] = {
    f"really_compiled/{name}": _undamaged(_CORPORA[name]) for name in ("edges", "files")
}


def corpus_sources() -> Files:
    """Every source the JavaScript and TypeScript tests wrote when the answers
    were recorded, a folder each."""
    if JS_TS_ANSWERS.recording:
        JS_TS_ANSWERS.record_sources(
            {
                f"s{index:04d}/s{extension}": text
                for index, (extension, text) in enumerate(written_snippets())
            }
        )
    return JS_TS_ANSWERS.sources()
