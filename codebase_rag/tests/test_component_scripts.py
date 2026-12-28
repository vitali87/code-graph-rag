"""Script and template sites must refer to the original component file (#130)."""

from pathlib import Path
from unittest.mock import MagicMock

import pytest

from codebase_rag import constants as cs
from codebase_rag.capture import ALL_ENABLED
from codebase_rag.graph_updater import GraphUpdater
from codebase_rag.parser_loader import load_parsers

_HELPERS = """
export function format(value: string) { return value }
export function save() {}
export function ignored() {}
"""


def _graph(tmp_path: Path, files: dict[str, str]) -> MagicMock:
    parsers, queries = load_parsers()
    if not {"tsx", "typescript"}.issubset(parsers):
        pytest.skip("TypeScript and TSX grammars required")
    root = tmp_path / "app"
    for name, text in files.items():
        path = root / name
        path.parent.mkdir(exist_ok=True, parents=True)
        path.write_bytes(text.encode())
    graph = MagicMock()
    GraphUpdater(
        graph, root, parsers, queries, capture=ALL_ENABLED, skip_embeddings=True
    ).run()
    return graph


def _edges(graph: MagicMock, kind: str) -> set[tuple[str, str, int, int]]:
    edges = set()
    for call in graph.ensure_relationship_batch.call_args_list:
        source, rel, target, *rest = call.args
        if rel == kind:
            props = (rest[0] if rest else call.kwargs.get("properties")) or {}
            edges.add((source[2], target[2], props.get("line", 0), props.get("col", 0)))
    return edges


def test_vue_scripts_and_template_share_imports_and_real_sites(tmp_path: Path) -> None:
    text = """<!-- <script>ignored()</script> -->
<template>
  <button @click="save()">雪 {{ format(title) }}</button>
  <span title="ignored()">ignored()</span>
</template>
<script setup lang="ts">
import { format, save, ignored } from "./helper"
function label(x: string) { return format(x) }
</script>
<style>.x {color: ignored()}</style>
""".replace("\n", "\r\n")
    graph = _graph(tmp_path, {"Card.vue": text, "helper.ts": _HELPERS})
    calls = _edges(graph, "CALLS")
    lines = text.encode().splitlines()
    assert ("app.Card.vue", "app.helper.save", 3, lines[2].index(b"save")) in calls
    assert ("app.Card.vue", "app.helper.format", 3, lines[2].index(b"format")) in calls
    assert (
        "app.Card.vue.label",
        "app.helper.format",
        8,
        lines[7].index(b"format"),
    ) in calls
    assert not any(target.endswith(".ignored") for _, target, _, _ in calls)


@pytest.mark.parametrize(
    ("path", "source"),
    [
        (
            "Page.astro",
            '---\nimport {save} from "./helper"\nsave()\n---\n<p>{save()}</p>',
        ),
        (
            "Page.svelte",
            '<script context="module">\nimport {save} from "./helper"\nsave()\n</script>\n<p>{save()}</p>',
        ),
        (
            "Page.vue",
            '<script>\nimport {save} from "./helper"\nsave()\n</script>\n<template>{{ save() }}</template>',
        ),
    ],
)
def test_script_and_template_are_a_single_module(
    tmp_path: Path, path: str, source: str
) -> None:
    graph = _graph(tmp_path, {path: source, "helper.ts": _HELPERS})
    assert {
        (caller, line)
        for caller, target, line, _ in _edges(graph, "CALLS")
        if target == "app.helper.save"
    } == {(f"app.{path}", 3), (f"app.{path}", 5)}


def test_explicit_components_are_distinct_from_same_stem_sources(
    tmp_path: Path,
) -> None:
    graph = _graph(
        tmp_path,
        {
            "Card.vue": "<template><span>Card</span></template>",
            "Card.ts": "export function build() {}",
            "Page.vue": """<script setup>
import Tile from "./Card.vue"
import {build} from "./Card"
build()
</script>
<template>
  <Tile />
</template>""",
        },
    )
    assert ("app.Page.vue", "app.Card.build", 4, 0) in _edges(graph, "CALLS")
    assert ("app.Page.vue", "app.Card.vue", 7, 3) in _edges(graph, "REFERENCES")
    assert {target for _, target, _, _ in _edges(graph, "IMPORTS")} >= {
        "app.Card",
        "app.Card.vue",
    }


def test_vite_relative_alias_and_extensionless_component_import(tmp_path: Path) -> None:
    graph = _graph(
        tmp_path,
        {
            "site/vite.config.ts": """import { defineConfig } from 'vite'
import { fileURLToPath, URL } from 'node:url'
export default defineConfig({
  resolve: { alias: { '@': fileURLToPath(new URL('./src', import.meta.url)) } },
})
""",
            "site/src/helper.ts": _HELPERS,
            "site/src/Card.vue": "<template>Card</template>",
            "site/src/App.vue": """<template><Card/>{{ format(item) }}</template>
<script setup>
import Card from "@/Card"
import {format} from "@/helper"
</script>""",
        },
    )
    assert ("app.site.src.App.vue", "app.site.src.helper.format") in {
        (src, dst) for src, dst, _, _ in _edges(graph, "CALLS")
    }
    assert ("app.site.src.App.vue", "app.site.src.Card.vue") in {
        (src, dst) for src, dst, _, _ in _edges(graph, "REFERENCES")
    }


@pytest.mark.parametrize("directory", ["", "site/"])
def test_vite_keeps_tsconfig_paths(tmp_path: Path, directory: str) -> None:
    graph = _graph(
        tmp_path,
        {
            f"{directory}tsconfig.json": '{"compilerOptions":{"paths":{"@ui/*":["ui/*"]}}}',
            f"{directory}ui/Card.vue": "<template>card</template>",
            "site/vite.config.ts": """export default {
              resolve: { alias: { '@': path.resolve(__dirname, './src') } },
            }""",
            "site/src/Tile.vue": "<template>tile</template>",
            "site/App.vue": """<script setup>
import Card from "@ui/Card.vue"
import Tile from "@/Tile.vue"
</script><template><Tile/><Card/></template>""",
        },
    )
    assert {(src, dst) for src, dst, _, _ in _edges(graph, "REFERENCES")} >= {
        ("app.site.App.vue", "app.site.src.Tile.vue"),
        ("app.site.App.vue", f"app.{'site.' if directory else ''}ui.Card.vue"),
    }


def test_svelte_library_and_astro_tsconfig_imports(tmp_path: Path) -> None:
    graph = _graph(
        tmp_path,
        {
            "tsconfig.json": '{"compilerOptions":{"paths":{"@ui/*":["src/lib/*"]}}}',
            "src/lib/Card.svelte": "<strong>title</strong>",
            "src/pages/Feed.astro": """---
import Card from "@ui/Card.svelte"
---
<Card title="Hello" />
""",
            "src/routes/+page.svelte": """<script>
import Tile from "$lib/Card.svelte"
</script>
<Tile />
""",
        },
    )
    assert {(src, dst) for src, dst, _, _ in _edges(graph, "REFERENCES")} >= {
        ("app.src.pages.Feed.astro", "app.src.lib.Card.svelte"),
        ("app.src.routes.+page.svelte", "app.src.lib.Card.svelte"),
    }


def test_rename_changes_only_vue_identifiers(
    temp_repo: Path, mock_ingestor: MagicMock
) -> None:
    from codebase_rag.editing.rename import rename
    from codebase_rag.tests.test_rename_op import _index, _write

    original = """<template>
  <p title="format">雪 {{ format(item) }}</p>
</template>
<script setup lang="ts">
import {format} from "./helper"
const item = format("format")
</script>
<style>.format { color: red }</style>
"""
    helper = _HELPERS + "export default format;\n"
    _write(temp_repo, "helper.ts", helper)
    _write(temp_repo, "Card.vue", original)
    graph = _index(temp_repo, mock_ingestor)
    report = rename(
        temp_repo,
        lambda query, params: graph.fetch_all(query, dict(params or {})),
        graph.project,
        f"{graph.project}.helper.format",
        "display",
    )
    assert report.applied, report.message
    expected = original.replace("{format}", "{display}").replace("format(", "display(")
    assert (temp_repo / "Card.vue").read_bytes() == expected.encode()
    assert (temp_repo / "helper.ts").read_text() == helper.replace("format", "display")


@pytest.mark.parametrize(
    "specifier", ["./Card.vue", "./Card", "@ui/Card.vue", "@ui/Card"]
)
def test_added_component_resolves_without_touching_the_importer(
    temp_repo: Path, specifier: str
) -> None:
    from codebase_rag.tests.test_incremental_added_dependents import _add_after_cache
    from codebase_rag.tests.test_incremental_deleted_dependents import (
        _index,
        _materialise,
        _snapshot,
    )
    from evals.cgr_graph import _StatefulIngestor

    root = temp_repo / "app"
    page = f"""<script setup>
import Tile from "{specifier}"
</script>
<template><Tile/></template>"""
    files = {"App.vue": page}
    if specifier.startswith("@ui/"):
        files["tsconfig.json"] = '{"compilerOptions":{"paths":{"@ui/*":["*"]}}}'
    _materialise(root, files)
    store = _StatefulIngestor()
    _index(store, root, cs.SupportedLanguage.TSX, force=True)
    _add_after_cache(root, "Card.vue", "<template><div/></template>")
    _index(store, root, cs.SupportedLanguage.TSX, force=False)
    actual = _snapshot(store)

    fresh = _StatefulIngestor()
    _index(fresh, root, cs.SupportedLanguage.TSX, force=True)
    assert (
        "Module",
        "proj.App.vue",
        "REFERENCES",
        "Module",
        "proj.Card.vue",
    ) in _snapshot(fresh)[1]
    assert actual == _snapshot(fresh)


def test_component_suffix_does_not_displace_another_language(tmp_path: Path) -> None:
    graph = _graph(
        tmp_path,
        {
            "Card.py": "def title(): return 1",
            "Card.vue": "<script>function title() { return 2 }</script>",
        },
    )
    modules = {
        call.args[1]["qualified_name"]
        for call in graph.ensure_node_batch.call_args_list
        if call.args[0] == "Module"
    }
    assert {"app.Card", "app.Card.vue"} <= modules


def test_component_view_masks_non_code_and_preserves_positions() -> None:
    from codebase_rag.utils.component_source import component_source

    source = """<!-- <script>fake()</script> -->
<script type="application/json">{"value": "fake()"}</script>
<script src="./other.ts">fake()</script>
<script lang="coffee">fake()</script>
<style>div { content: "fake()" }</style>
<template><div v-for="x of rows()" :title="title(x)">雪 {{ render({name: '}}'}) }}</div></template>""".replace(
        "\n", "\r\n"
    ).encode()
    view = component_source(source, ".vue")
    assert len(view) == len(source)
    assert view.count(b"\r\n") == source.count(b"\r\n")
    assert b"fake" not in view
    for expr in (b"rows()", b"title(x)", b"render({name: '}}'})"):
        assert view.index(expr) == source.index(expr)
    assert component_source(source, ".tsx") is source


def test_astro_can_render_an_imported_tsx_component(tmp_path: Path) -> None:
    graph = _graph(
        tmp_path,
        {
            "Link.tsx": "export function Link() { return <a/> }",
            "Home.astro": """---
import { Link } from "./Link"
---
<Link/><Missing/>""",
            "Other.ts": "export function Missing() {}",
        },
    )
    refs = _edges(graph, "REFERENCES")
    assert ("app.Home.astro", "app.Link.Link", 4, 1) in refs
    assert not any(target.endswith(".Missing") for _, target, _, _ in refs)


def test_vue_event_handler_is_a_reference_when_not_invoked(tmp_path: Path) -> None:
    graph = _graph(
        tmp_path,
        {
            "helper.ts": _HELPERS,
            "Home.vue": """<script setup>
import {save} from "./helper"
</script>
<template><button @click="save">go</button></template>""",
        },
    )
    assert ("app.Home.vue", "app.helper.save", 4, 26) in _edges(graph, "REFERENCES")
    assert not any(
        target.endswith(".save") for _, target, _, _ in _edges(graph, "CALLS")
    )


def _parses(source: str, suffix: str) -> bytes:
    from codebase_rag.utils.component_source import component_source

    parsers, _ = load_parsers()
    if "tsx" not in parsers:
        pytest.skip("TSX grammar required")
    view = component_source(source.encode(), suffix)
    root = parsers[cs.SupportedLanguage.TSX].parse(view).root_node
    assert not root.has_error, view.decode()
    assert len(view) == len(source.encode())
    return view


@pytest.mark.parametrize(
    ("head", "shown"),
    [
        ("#await load() then value", "load()"),
        ("#await load() then", "load()"),
        ("#await load() catch { message }", "load()"),
        ("#await load({ then: 1 })", "load({ then: 1 })"),
        ("#each rows() as row", "rows()"),
        ("#each rows() as { id, name }, index", "rows()"),
        ("#each (rows() as Row[]) as row", "(rows() as Row[])"),
        ("#if ready(' then ')", "ready(' then ')"),
    ],
)
def test_a_svelte_block_shows_its_expression_without_its_bindings(
    head: str, shown: str
) -> None:
    # PR #4227 review: `load() then value` is no TypeScript, and the rename
    # tools refuse a file that does not parse.
    view = _parses(f"<script>let a = 1</script>\n{{{head}}}<p>x</p>", ".svelte")
    assert view.split(b"\n")[1].decode().strip(" ;") == shown


def test_a_svelte_each_block_shows_its_key() -> None:
    view = _parses("{#each rows() as row, i (keyOf(row))}<p>x</p>{/each}", ".svelte")
    assert view.replace(b" ", b"") == b";rows();;keyOf(row);"


@pytest.mark.parametrize(
    "template",
    [
        """{{ /"/.test(value) }}""",
        "{{ value.replace(/[/\"'}]+/g, '') }}",
        "{{ total / count + ' of ' + items.length / 2 }}",
        # Text that ends no expression still hides no script.
        "{{ `open }}",
        "{{ /* open }}",
        '<p title="open></p>',
    ],
)
def test_a_template_never_hides_the_script_after_it(template: str) -> None:
    # PR #4227 review: a quote inside a regular expression opened a string
    # that ran to the end of the file.
    from codebase_rag.utils.component_source import component_source

    source = f"<template><p>{template}</p></template>\n<script>\nrun(1)\n</script>\n"
    view = component_source(source.encode(), ".vue")
    assert b"\nrun(1)\n" in view


def test_an_apostrophe_in_nested_markup_ends_no_expression() -> None:
    view = _parses(
        "---\nconst ok = true\n---\n{ok && <p>Don't</p>}\n<b>{after()}</b>", ".astro"
    )
    assert b"after()" in view


@pytest.mark.parametrize(
    "binding",
    [
        ':class="{ active: isActive(), disabled: isDisabled() }"',
        ':style="{}" :class="{ a: one(), b: two() }"',
        '@click="function (event) { save(event) }"',
        '@click="async function () { await save() }"',
        'v-for="row in { a: one(), b: two() }"',
        '@click="a = 1; save()"',
    ],
)
def test_a_vue_binding_stays_the_value_it_is(binding: str) -> None:
    # PR #4227 review: an object at the start of a statement is a block.
    _parses(f"<template><p {binding}>{{{{ {{ a: 1, b: 2 }} }}}}</p></template>", ".vue")


def test_a_vue_slot_binds_names_instead_of_reading_them() -> None:
    view = _parses(
        '<template><List v-slot="{ item: save, index }"><b/></List></template>', ".vue"
    )
    assert view.replace(b" ", b"").strip(b";") == b"List"


def test_a_conditional_vue_handler_references_both_functions(tmp_path: Path) -> None:
    graph = _graph(
        tmp_path,
        {
            "helper.ts": _HELPERS + "export function cancel() {}\n",
            "Home.vue": """<script setup>
import {save, cancel, ignored} from "./helper"
</script>
<template><button @click="ignored ? save : cancel">go</button></template>""",
        },
    )
    assert {
        target for _, target, line, _ in _edges(graph, "REFERENCES") if line == 4
    } == {"app.helper.save", "app.helper.cancel"}


_VITE = """export default {{
  resolve: {{ alias: {{ {alias}: path.resolve(__dirname, '{target}') }} }},
}}"""


def test_a_vite_alias_can_name_a_single_file(tmp_path: Path) -> None:
    # PR #4227 review: a `/` was added to every alias.
    graph = _graph(
        tmp_path,
        {
            "vite.config.ts": _VITE.format(alias="'@helper'", target="./src/helper.ts"),
            "src/helper.ts": _HELPERS,
            "src/App.vue": """<script setup>
import {save} from "@helper"
save()
</script>""",
        },
    )
    assert ("app.src.App.vue", "app.src.helper.save", 3, 0) in _edges(graph, "CALLS")


def test_the_nearest_vite_config_alone_sets_the_aliases(tmp_path: Path) -> None:
    # PR #4227 review: the root's `@` came before the project's own.
    page = """<script setup>
import {save} from "@/helper"
save()
</script>"""
    graph = _graph(
        tmp_path,
        {
            "vite.config.ts": _VITE.format(alias="'@'", target="./root-src"),
            "root-src/helper.ts": _HELPERS,
            "root-src/App.vue": page,
            "site/vite.config.ts": _VITE.format(alias="'@'", target="./src"),
            "site/src/helper.ts": _HELPERS,
            "site/App.vue": page,
            # Vite reads the first of its names, and this one sets no alias.
            "plain/vite.config.js": "export default {}",
            "plain/vite.config.ts": _VITE.format(alias="'@'", target="./src"),
            "plain/src/helper.ts": _HELPERS,
            "plain/App.vue": page,
        },
    )
    assert {
        (caller, target)
        for caller, target, _, _ in _edges(graph, "CALLS")
        if target.endswith(".save")
    } == {
        ("app.root-src.App.vue", "app.root-src.helper.save"),
        ("app.site.App.vue", "app.site.src.helper.save"),
    }
