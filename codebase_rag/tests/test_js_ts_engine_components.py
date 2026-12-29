"""Vue, Svelte and Astro files on the Rust engine against Python.

Pass 2 reads a component as TSX with its markup and styles blanked
(`utils/component_source.py`, #130), and the engine's JS/TS fold reads the
same files itself, so its view must be the same bytes: one byte more or less
of code is a call, an import or a class more or less in the graph. These
tests hold `engine::js_ts::component` to Python's view

- on every text the component tests write, and
- on generated files, made of the fragments each rule of the view decides on
  (`constants/components.py`): tags, attributes, directives, Svelte blocks,
  fences, quotes, comments, slashes and braces, closed or not,

and index components beside the files that import them with the family on
Rust, the fold held to Python's run as every other JS/TS file's is.
"""

from __future__ import annotations

import random
from collections.abc import Callable, Iterator
from pathlib import Path

import pytest

from codebase_rag import constants as cs
from codebase_rag import engine_frame
from codebase_rag.constants import components as cm
from codebase_rag.tests.test_js_ts_engine_definition_props import (
    Read,
    _assert_same,
    _repo,
)
from codebase_rag.utils.component_source import component_source

type _View = Callable[[bytes, str], bytes]

_SEED = 20261229
_GENERATED = 6000
_MOST_FRAGMENTS = 14

_ATTRIBUTES = (
    " src='./a.ts'",
    " setup",
    ' :title="title(x)"',
    ' @click="{ a: one() }"',
    " @click=save()",
    ' v-for="x of rows()"',
    ' v-for="(x, i) in { a: 1 }"',
    ' v-if="function () {}"',
    ' v-slot="{ item }"',
    ' V-ON:x="\nclass {}"',
    " {...rest}",
    " on:click={() => save('}')}",
    " a = 'b",
    ' a="b"',
    " ==",
    " =x",
    "'",
    "/",
)
_TAGS = (
    "<template",
    "<Template",
    "<script",
    "<style",
    "<Card",
    "<List.Item",
    "<$x",
    "<p",
    "</p",
    "</template",
    "</script",
    "</script >",
    "</STYLE>",
    "</script>",
    "</style>",
    "</template>",
    ">",
    "/>",
    " >",
    "<!--",
    "-->",
    "<!-->",
    "<",
)
_SVELTE = (
    "{#each rows() as row}",
    "{#each rows() as Row[] as { a, b }, i (key(row))}",
    "{#each (a as b) as c ( ) }",
    "{#each rows()}",
    "{#await load() then value}",
    "{#await load({ then: 1 }) catch}",
    "{#await load() then}",
    "{#if ready(' then ')}",
    "{:else if other()}",
    "{:else}",
    "{/each}",
    "{@html raw()}",
    "{@const a = { b }}",
    "{#key",
    "{@render x()}",
)
_CODE = (
    "import { a } from './a'",
    "run(1)",
    "function f() {}",
    "async function f() {}",
    "functions",
    "class A {}",
    "{ a: 1 }",
    "return /[/}]/.test(a)",
    "a / b / c",
    "=> /}/g",
    "/\\//",
    "/[/\"'}]+/g",
    "`${a}`",
    "'}'",
    '"\\"}"',
    "don't",
    "// }",
    "/* } */",
    "/*",
    "*/",
    "\\",
    "é",
    "雪",
    " as ",
    " then ",
    "(",
    ")",
    "[",
    "]",
    "{",
    "}",
    "{{",
    "}}",
    "`",
    "'",
    '"',
    "/",
)
_LINES = ("\n", "\r\n", "\r", " ", "\t", "\x0b", "---\n", "\n---\n", "\n--- \r\n")


def _attributes() -> tuple[str, ...]:
    """Every value the script rule reads, and one it refuses."""
    values = [
        *(f" lang='{found.decode()}'" for found in sorted(cm.SCRIPT_LANGUAGES)),
        *(f' TYPE="{found.decode()}"' for found in sorted(cm.SCRIPT_TYPES)),
        " lang=TS",
        ' lang="coffee"',
        ' type="application/json"',
    ]
    return (*_ATTRIBUTES, *values)


def _generated(rng: random.Random) -> Iterator[bytes]:
    groups = (_attributes(), _TAGS, _SVELTE, _CODE, _LINES)
    for _ in range(_GENERATED):
        text = "".join(
            rng.choice(rng.choice(groups))
            for _ in range(rng.randrange(_MOST_FRAGMENTS))
        )
        match rng.randrange(4):
            case 0:
                text = f"<template>{text}</template>\n<script>run(1)</script>"
            case 1:
                text = f"---\n{text}\n---\n<Card a={{b}}/>"
            case 2:
                text = f"<script{rng.choice(_attributes())}>{text}</script>{{a}}"
            case _:
                pass
        head = b"\xef\xbb\xbf" if rng.random() < 0.05 else b""
        yield head + text.encode(cs.ENCODING_UTF8)


@pytest.fixture(scope="module")
def engine_view() -> _View:
    made = engine_frame.engine()
    if made is None or not hasattr(made, "js_ts_component_source"):
        pytest.skip("this extension reads no component")
    return made.js_ts_component_source


def test_the_generated_files_reach_every_rule() -> None:
    # A view no fragment ever changes would hold two empty views together.
    views = [
        component_source(source, suffix)
        for source in _generated(random.Random(_SEED))
        for suffix in cs.COMPONENT_EXTENSIONS
    ]

    assert sum(bool(view.strip()) for view in views) > len(views) // 3
    assert sum(bytes([cm.OPERATOR]) in view for view in views) > 100


def test_the_engines_view_is_pythons_on_generated_files(engine_view: _View) -> None:
    differences = [
        (suffix, source)
        for source in _generated(random.Random(_SEED))
        for suffix in cs.COMPONENT_EXTENSIONS
        if engine_view(source, suffix) != component_source(source, suffix)
    ]

    shown = [
        f"{suffix} {source!r}\n  - {component_source(source, suffix)!r}\n"
        f"  + {engine_view(source, suffix)!r}"
        for suffix, source in sorted(differences, key=lambda found: len(found[1]))[:5]
    ]
    assert not differences, f"{len(differences)} differ:\n" + "\n".join(shown)


_VUE = """<!-- <script>class Hidden {}</script> -->
<template>
  <Card @click="save()" :title="format(title)">雪 {{ format(title) }}</Card>
</template>
<script setup lang="ts">
import Card from "./Card.vue"
import { format, Base } from "./helper"
/** Shown. */
export class Shown extends Base { label(x: string) { return format(x) } }
const save = () => format("a")
</script>
<style>.x { color: red }</style>
"""

_COMPONENTS: dict[str, dict[str, str | bytes]] = {
    "vue": {
        "Card.vue": "<script lang='ts'>\nexport default class Card {}\n</script>\n",
        "Home.vue": _VUE,
        "Wide.vue": b"\xef\xbb\xbf" + _VUE.replace("\n", "\r\n").encode(),
        "helper.ts": (
            "export class Base {}\nexport function format(x: string) { return x }\n"
        ),
        "app.ts": (
            "import { Shown } from './Home.vue';\nimport Card from './Card';\n"
            "class A extends Shown {}\nclass B extends Card {}\n"
        ),
    },
    "svelte_and_astro": {
        "List.svelte": (
            '<script context="module">\nexport function load() { return [] }\n</script>\n'
            "<script>\nclass Row {}\nfunction pick(row) { return row }\n</script>\n"
            "{#each load() as row (row.id)}<li>{pick(row)}</li>{/each}\n"
        ),
        "Page.astro": (
            "---\nimport { Link } from './Link';\nimport { load } from './List.svelte';\n"
            "export class Page {}\n---\n<Link to={load()}/>\n<p>{Page}</p>\n"
        ),
        "Link.tsx": "export function Link() { return <a/>; }\n",
        "use.js": "import { Page } from './Page.astro';\nclass U extends Page {}\n",
    },
    "same_stem": {
        "Card.py": "class Card:\n    pass\n",
        "Card.vue": "<script lang='ts'>\nexport class Card {}\n</script>\n",
        "page.ts": "import { Card } from './Card';\nclass P extends Card {}\n",
        "Item.ts": "export class Item {}\n",
        "Item.vue": "<script>\nexport class Item {}\n</script>\n",
        "both.ts": (
            "import { Item } from './Item';\nimport { Item as View } from './Item.vue';\n"
            "class I extends Item {}\nclass V extends View {}\n"
        ),
    },
    "no_script": {
        "Plain.vue": "<template><p>{{ x }}</p></template>\n",
        "Empty.vue": "",
        "Open.vue": "<script>\nclass Never {}\n",
        "a.ts": "import Plain from './Plain.vue';\nclass P extends Plain {}\n",
    },
}


@pytest.mark.parametrize("name", sorted(_COMPONENTS))
def test_the_fold_reads_a_component_as_pass_2_does(name: str, tmp_path: Path) -> None:
    repo = _repo(tmp_path / "repo", _COMPONENTS[name])

    assert _assert_same(Read(repo, tmp_path)) > len(_COMPONENTS[name]) - 2
