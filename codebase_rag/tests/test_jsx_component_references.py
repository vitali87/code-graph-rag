from __future__ import annotations

from pathlib import Path
from unittest.mock import MagicMock

import pytest

from codebase_rag import constants as cs
from codebase_rag.graph_updater import GraphUpdater
from codebase_rag.parser_loader import load_parsers

REFERENCES = cs.RelationshipType.REFERENCES.value


def _run_rels(
    tmp_path: Path, name: str, files: dict[str, str], lang_key: str
) -> set[tuple[str, str, str]]:
    parsers, queries = load_parsers()
    if lang_key not in parsers:
        pytest.skip(f"{lang_key} parser not available")
    repo = tmp_path / name
    for rel, content in files.items():
        p = repo / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(content, encoding="utf-8")
    mock = MagicMock()
    GraphUpdater(ingestor=mock, repo_path=repo, parsers=parsers, queries=queries).run()
    return {
        (c.args[0][2], str(c.args[1]), c.args[2][2])
        for c in mock.ensure_relationship_batch.call_args_list
    }


def _has(
    rels: set[tuple[str, str, str]], caller_suffix: str, rel: str, callee_suffix: str
) -> bool:
    return any(
        a.endswith(caller_suffix) and r == rel and b.endswith(callee_suffix)
        for a, r, b in rels
    )


def test_tsx_and_jsx_component_references_and_html_tag_exclusion(
    tmp_path: Path,
) -> None:
    tsx_rels = _run_rels(
        tmp_path,
        "tsx_comp",
        {
            "card.tsx": "export function Card({ title }: { title: string }) { return <div>{title}</div> }\n",
            "layout.tsx": "export function Layout({ children }: { children: unknown }) { return <main>{children}</main> }\n",
            "cls_card.tsx": "import * as React from 'react'\nexport class ClsCard extends React.Component { render() { return <div>x</div> } }\n",
            "menu.tsx": "export const Menu = { Item: function Item() { return <li>i</li> } }\n",
            "app.tsx": (
                "import { Card } from './card'\n"
                "import { Layout } from './layout'\n"
                "import { ClsCard } from './cls_card'\n"
                "import { Menu } from './menu'\n"
                "function div() { return 1 }\n"
                "export function App() {\n"
                "  return <Layout><Card title='a' /><ClsCard /><Menu.Item /><div>x</div></Layout>\n"
                "}\n"
            ),
        },
        "tsx",
    )
    assert _has(tsx_rels, "app.App", REFERENCES, "card.Card")
    assert _has(tsx_rels, "app.App", REFERENCES, "layout.Layout")
    assert _has(tsx_rels, "app.App", REFERENCES, "cls_card.ClsCard")
    assert _has(tsx_rels, "app.App", REFERENCES, "Item")
    assert not _has(tsx_rels, "app.App", REFERENCES, "app.div")

    jsx_rels = _run_rels(
        tmp_path,
        "jsx_comp",
        {
            "widget.jsx": "export function Widget() { return <b>w</b> }\n",
            "page.jsx": "import { Widget } from './widget'\nexport function Page() { return <Widget /> }\n",
        },
        "javascript",
    )
    assert _has(jsx_rels, "page.Page", REFERENCES, "widget.Widget")


def test_jsx_attribute_bare_inline_nested_and_config_callback_handlers(
    tmp_path: Path,
) -> None:
    rels = _run_rels(
        tmp_path,
        "handlers",
        {
            "panel.tsx": (
                "export function Panel() {\n"
                "  const handleLogout = () => { logout() }\n"
                "  return <button onClick={handleLogout}>x</button>\n}\n"
                "export function PasswordInput() {\n"
                "  return <button onClick={() => toggle()}>x</button>\n}\n"
                "export function Main() {\n"
                "  const handleMenuClick = () => { go() }\n"
                "  return <ul>{items.map((item) => <a onClick={handleMenuClick}>{item}</a>)}</ul>\n}\n"
                "function logout() {}\nfunction toggle() {}\nfunction go() {}\n"
            ),
            "copy.tsx": "export function CopyId({ id }: { id: string }) { return <span>{id}</span> }\n",
            "cols.tsx": (
                "import { CopyId } from './copy'\n"
                "export const columns = [{ cell: ({ row }) => <CopyId id={row.id} /> }]\n"
            ),
        },
        "tsx",
    )
    assert _has(rels, "panel.Panel", REFERENCES, "panel.Panel.handleLogout")
    pw_refs = {
        b for a, r, b in rels if r == REFERENCES and a.endswith("panel.PasswordInput")
    }
    assert any(".panel.PasswordInput.anonymous_" in b for b in pw_refs), pw_refs
    assert _has(rels, "panel.Main", REFERENCES, "panel.Main.handleMenuClick")
    assert _has(rels, "cols", REFERENCES, "copy.CopyId")
