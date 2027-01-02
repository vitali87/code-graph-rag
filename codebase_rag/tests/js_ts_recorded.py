"""The repositories the JavaScript and TypeScript tests index, and what cgr
answered on each (`recorded_answers.py`).

`fixtures/js_ts_answers` was recorded from Python's JavaScript and TypeScript
code before it was deleted, with every capture group on, while it still ran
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

from codebase_rag.constants import EXT_JAVA
from codebase_rag.parser_loader import load_parsers
from codebase_rag.tests.js_ts_accessors_corners import CORNERS as ACCESSORS
from codebase_rag.tests.js_ts_accessors_corners import NO_ACCESSOR
from codebase_rag.tests.js_ts_accessors_corners import TOLD as TOLD_ACCESSOR
from codebase_rag.tests.js_ts_accessors_corpus import (
    ACCESSORS_LIBRARY,
    generated_accessor_sources,
)
from codebase_rag.tests.js_ts_callees_corners import CORNERS as CALLEES
from codebase_rag.tests.js_ts_calls_harness import Compiled, damaged
from codebase_rag.tests.js_ts_definitions_corners import (
    CORNERS,
    FACTS_CORNERS,
    FOLD_CORNERS,
)
from codebase_rag.tests.js_ts_edges_corners import (
    CALLS_WRITTEN,
    SAID,
    invented_calls,
    say,
)
from codebase_rag.tests.js_ts_edges_corners import CORNERS as EDGES
from codebase_rag.tests.js_ts_edges_corpus import (
    EDGES_LIBRARY,
    generated_edge_sources,
)
from codebase_rag.tests.js_ts_engine_corpus import (
    generated_definition_sources,
    written_snippets,
)
from codebase_rag.tests.js_ts_files_corners import CORNERS as FILES
from codebase_rag.tests.js_ts_files_corners import ELEMENTS
from codebase_rag.tests.js_ts_files_corpus import (
    FILES_LIBRARY,
    generated_file_sources,
)
from codebase_rag.tests.js_ts_flow_corners import CORNERS as FLOW
from codebase_rag.tests.js_ts_flow_corners import DISPATCHED, generated_dispatches
from codebase_rag.tests.js_ts_flow_corpus import (
    FLOW_LIBRARY,
    generated_flow_sources,
)
from codebase_rag.tests.js_ts_names_corners import CORNERS as NAMES
from codebase_rag.tests.js_ts_names_corners import TOLD as TOLD_NAME
from codebase_rag.tests.js_ts_names_corpus import (
    NAMES_LIBRARY,
    generated_name_sources,
)
from codebase_rag.tests.js_ts_types_corners import CORNERS as TYPES
from codebase_rag.tests.js_ts_types_corners import TOLD as TOLD_TYPE
from codebase_rag.tests.js_ts_types_corpus import (
    TYPES_LIBRARY,
    generated_typed_sources,
)
from codebase_rag.tests.recorded_answers import JS_TS_ANSWERS
from codebase_rag.tests.test_js_ts_engine_call_pass import _CONFIGURED
from codebase_rag.tests.test_js_ts_engine_call_pass import _FILES as CALLED_ACROSS
from codebase_rag.tests.test_js_ts_engine_compiler_links import BASES, IMPORTS
from codebase_rag.tests.test_js_ts_engine_compiler_links import (
    _invented as invented_links,
)
from codebase_rag.tests.test_js_ts_engine_components import COMPONENTS
from codebase_rag.tests.test_js_ts_engine_definition_facts import (
    _MIXED,
    _MIXED_EDIT,
    _MIXED_REINGESTED,
)
from codebase_rag.tests.test_js_ts_engine_definition_rows import (
    _EDIT,
    _EDITED,
    _MEMBERS,
    _REINGESTED,
)
from codebase_rag.tests.test_js_ts_engine_exports import REPOSITORIES as EXPORTS
from codebase_rag.tests.test_js_ts_engine_exports import SYNC_EDIT as EXPORTS_EDIT
from codebase_rag.tests.test_js_ts_engine_exports import SYNCED as EXPORTS_SYNCED
from codebase_rag.tests.test_js_ts_engine_hand_back import (
    _EDITS as HAND_BACK_EDITS,
)
from codebase_rag.tests.test_js_ts_engine_hand_back import (
    _SYNCED as HAND_BACK_SYNCED,
)
from codebase_rag.tests.test_js_ts_engine_hand_back import SHARED_NAMES
from codebase_rag.tests.test_js_ts_engine_io_view import IO_CORNERS, generated_files
from codebase_rag.tests.test_js_ts_engine_resolution import RESOLUTION_CORNERS

type Files = Mapping[str, str | bytes]
type _Sources = Callable[[random.Random, int], list[tuple[str, str]]]

CORPUS = "corpus"

# The files of another language in three repositories, which were recorded
# beside Python's. The tests the repositories come from have Java's there.
_WORK = {"c/work.py": "def show():\n    return 1\n\n\ndef work():\n    return show()\n"}
_BETWEEN = {
    "a/a.py": (
        "from b.b import B\n\n\ndef f(x: B, y: int) -> B:\n    return x\n\n\n"
        "class A:\n    n: int = 0\n"
    ),
    "b/b.py": "from b.c import helper\n\n\ndef g(v: int) -> int:\n    return v\n",
    "c/c.py": "def helper(a: str) -> str:\n    return a\n",
}
_BETWEEN_EDIT = {"c/c.py": "def helper(a: str, b: int) -> str:\n    return a\n"}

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


def _with_python(files: Files, python: Files) -> Files:
    """`files` with Python's `python` in place of Java's."""
    others = {path: text for path, text in files.items() if not path.endswith(EXT_JAVA)}
    return {**others, **python}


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
    **{f"components/{name}": files for name, files in COMPONENTS.items()},
    **{f"types/{name}": files for name, files in TYPES.items()},
    **{f"accessors/{name}": files for name, files in ACCESSORS.items()},
    **{f"names/{name}": files for name, files in NAMES.items()},
    **{f"callees/{name}": files for name, files in CALLEES.items()},
    **{f"edges/{name}": files for name, files in EDGES.items()},
    **{f"files/{name}": files for name, files in FILES.items()},
    **{f"flow/{name}": files for name, files in FLOW.items()},
    **{f"io/{name}": files for name, files in IO_CORNERS.items()},
    **{f"imports/{name}": files for name, files in RESOLUTION_CORNERS.items()},
    **{f"written/{name}": files for name, files in CALLS_WRITTEN.items()},
    "written/a_config_for_each_call": _CONFIGURED,
    "written/calls_across_files": _with_python(CALLED_ACROSS, _WORK),
    "written/members_of_each_kind": _MEMBERS,
    "written/no_accessor": NO_ACCESSOR,
    "written/other_languages_between": _with_python(_MIXED, _BETWEEN),
    "written/strings_that_name_a_call": DISPATCHED,
    "synced/definitions": {**_EDITED, **_EDIT, **_REINGESTED},
    "synced/exports": {**EXPORTS_SYNCED, **EXPORTS_EDIT},
    "synced/other_languages_between": _with_python(
        {**_MIXED, **_MIXED_EDIT, **_MIXED_REINGESTED}, {**_BETWEEN, **_BETWEEN_EDIT}
    ),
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
