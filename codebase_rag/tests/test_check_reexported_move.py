"""A caller that still reaches a moved symbol through a re-export is not dangling (#3248)."""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

from codebase_rag import constants as cs
from codebase_rag.graph_updater import GraphUpdater
from codebase_rag.parser_loader import load_parsers
from codebase_rag.structural_check import run_check
from codebase_rag.structural_delta import StructuralDelta, has_findings, observe
from evals.cgr_graph import _StatefulIngestor

PROJECT = "rx"
UTIL = 'def slug(s):\n    return s.lower().replace(" ", "-")\n'
APP = "from py.util import slug\n\n\ndef page(title):\n    return slug(title)\n"
FILES = {"py/__init__.py": "", "py/util.py": UTIL, "py/app.py": APP}
REEXPORT = "from py.text import slug  # noqa: F401  re-export\n"
TS_SLUG = "export function slug(s: string): string {\n  return s.toLowerCase();\n}\n"
_TS_PLAIN_SLUG = "function slug(s: string): string {\n  return s.toLowerCase();\n}\n"
_DANGLES = [("page", "util")]


def _index(root: Path, files: dict[str, str]) -> tuple[_StatefulIngestor, GraphUpdater]:
    for rel, text in files.items():
        (root / rel).parent.mkdir(parents=True, exist_ok=True)
        (root / rel).write_text(text, encoding="utf-8")
    store = _StatefulIngestor()
    parsers, queries = load_parsers()
    updater = GraphUpdater(
        ingestor=store,
        repo_path=root,
        parsers=parsers,
        queries=queries,
        project_name=PROJECT,
    )
    updater.run(force=True)
    return store, updater


def _move(
    root: Path, util_after: str | None, files: dict[str, str] = FILES
) -> StructuralDelta:
    store, updater = _index(root, files)
    (root / "py/text.py").write_text(UTIL, encoding="utf-8")
    if util_after is None:
        (root / "py/util.py").unlink()
    else:
        (root / "py/util.py").write_text(util_after, encoding="utf-8")
    paths = ["py/util.py", "py/text.py"]
    return observe(
        store.fetch_all, PROJECT, paths, lambda: updater.reingest(paths), repo_root=root
    )


def _move_ts(root: Path, util_after: str, text: str = TS_SLUG) -> StructuralDelta:
    app = (
        'import { slug } from "./util";\n\n'
        "export function page(t: string): string {\n  return slug(t);\n}\n"
    )
    store, updater = _index(root, {"src/util.ts": TS_SLUG, "src/app.ts": app})
    (root / "src/text.ts").write_text(text, encoding="utf-8")
    (root / "src/util.ts").write_text(util_after, encoding="utf-8")
    paths = ["src/util.ts", "src/text.ts"]
    return observe(
        store.fetch_all, PROJECT, paths, lambda: updater.reingest(paths), repo_root=root
    )


def _runs(root: Path) -> str:
    res = subprocess.run(
        [
            sys.executable,
            "-B",
            "-c",
            "from py.app import page; print(page('Hello World'))",
        ],
        cwd=root,
        capture_output=True,
        text=True,
        encoding=cs.ENCODING_UTF8,
        check=False,
    )
    return (res.stdout or res.stderr).strip().splitlines()[-1]


def _callers(delta: StructuralDelta) -> list[tuple[str, str]]:
    return [
        (d["caller"].rsplit(".", 1)[-1], d["target"].rsplit(".", 2)[-2])
        for d in delta["dangling_callers"]
    ]


def test_python_reexported_moves_aliases_values_and_methods(tmp_path: Path) -> None:
    # Re-export keeps callers clean (direct import and module-alias import).
    r1 = tmp_path / "ok"
    delta = _move(r1, REEXPORT)
    assert delta["symbols"]["renamed"] == [
        {
            "old": f"{PROJECT}.py.util.slug",
            "new": f"{PROJECT}.py.text.slug",
            "path": "py/util.py",
        }
    ]
    assert not has_findings(delta)
    assert _runs(r1) == "hello-world"

    r_mod = tmp_path / "mod"
    app_mod = "import py.util as u\n\n\ndef page(title):\n    return u.slug(title)\n"
    assert (
        _move(r_mod, REEXPORT, {**FILES, "py/app.py": app_mod})["dangling_callers"]
        == []
    )
    assert _runs(r_mod) == "hello-world"

    # Unbound moves leave callers dangling with renamed_to.
    for idx, util_after in enumerate(
        (
            None,
            "",
            "from py.text import other  # noqa: F401\n",
            "from py.app import slug  # noqa: F401\n",
        )
    ):
        r = tmp_path / f"unbound_{idx}"
        d = _move(r, util_after)
        assert _callers(d) == _DANGLES
        assert d["dangling_callers"][0]["renamed_to"] == f"{PROJECT}.py.text.slug"
        assert has_findings(d)
        assert "Error" in _runs(r)

    # Rename with alias vs plain rename vs non-callable value replacement.
    for tag, body, expect_dangling, expect_out in [
        (
            "alias",
            UTIL.replace("def slug(s):", "def slugify(s):") + "\n\nslug = slugify\n",
            [],
            "hello-world",
        ),
        ("plain", UTIL.replace("def slug(s):", "def slugify(s):"), _DANGLES, "Error"),
        ("none", "slug = None\n", _DANGLES, "TypeError"),
        ("str", 'slug: str = "slug"\n', _DANGLES, "TypeError"),
    ]:
        r = tmp_path / f"ren_{tag}"
        st, up = _index(r, FILES)
        (r / "py/util.py").write_text(body, encoding="utf-8")
        d = observe(
            st.fetch_all,
            PROJECT,
            ["py/util.py"],
            lambda: up.reingest(["py/util.py"]),
            repo_root=r,
        )
        assert _callers(d) == expect_dangling, tag
        assert expect_out in _runs(r), tag

    # Removed method is still dangling despite same-named module-level function.
    r_m = tmp_path / "method"
    cart = "def total(items):\n    return len(items)\n\n\nclass Cart:\n    def total(self):\n        return 2\n"
    shop = "from py.cart import Cart\n\n\ndef run():\n    return Cart().total()\n"
    st_m, up_m = _index(
        r_m, {"py/__init__.py": "", "py/cart.py": cart, "py/shop.py": shop}
    )
    (r_m / "py/cart.py").write_text(
        cart.replace("    def total(self):\n        return 2\n", "    pass\n"),
        encoding="utf-8",
    )
    d_m = observe(
        st_m.fetch_all,
        PROJECT,
        ["py/cart.py"],
        lambda: up_m.reingest(["py/cart.py"]),
        repo_root=r_m,
    )
    assert _callers(d_m) == [("run", "Cart")]


def test_python_type_checking_guards_on_reexports_and_definitions(
    tmp_path: Path,
) -> None:
    # TYPE_CHECKING-only re-exports dangle; runtime else/negated branches do not.
    guard_cases = [
        (
            "bare_tc",
            f"from typing import TYPE_CHECKING\n\nif TYPE_CHECKING:\n    {REEXPORT}",
            True,
        ),
        ("qual_tc", f"import typing\n\nif typing.TYPE_CHECKING:\n    {REEXPORT}", True),
        (
            "else_tc",
            f"from typing import TYPE_CHECKING\n\nif TYPE_CHECKING:\n    pass\nelse:\n    {REEXPORT}",
            False,
        ),
        (
            "neg_else",
            f"from typing import TYPE_CHECKING\n\nif not TYPE_CHECKING:\n    pass\nelse:\n    {REEXPORT}",
            True,
        ),
        (
            "neg_body",
            f"import typing\n\nif not typing.TYPE_CHECKING:\n    {REEXPORT}",
            False,
        ),
        # Issue #3675: a module's own `TYPE_CHECKING = True` runs the guarded
        # branch; its own `= False`, and typing's flag under another name, do not.
        ("own_true", f"TYPE_CHECKING = True\nif TYPE_CHECKING:\n    {REEXPORT}", False),
        (
            "own_false",
            f"TYPE_CHECKING = False\nif TYPE_CHECKING:\n    {REEXPORT}",
            True,
        ),
        ("aliased", f"import typing as t\n\nif t.TYPE_CHECKING:\n    {REEXPORT}", True),
        # Only the module's own namespace counts (CodeRabbit, PR #4019): a
        # binding inside `try` does; one local to a def, class or lambda does not.
        (
            "own_true_try",
            "try:\n    TYPE_CHECKING = True\nexcept Exception:\n    pass\n"
            f"if TYPE_CHECKING:\n    {REEXPORT}",
            False,
        ),
        (
            "true_in_def",
            "from typing import TYPE_CHECKING\n\n\ndef _local():\n"
            f"    TYPE_CHECKING = True\n\n\nif TYPE_CHECKING:\n    {REEXPORT}",
            True,
        ),
        (
            "true_in_class",
            "from typing import TYPE_CHECKING\n\n\nclass _Local:\n"
            f"    TYPE_CHECKING = True\n\n\nif TYPE_CHECKING:\n    {REEXPORT}",
            True,
        ),
        (
            "true_in_lambda",
            "from typing import TYPE_CHECKING\n\n"
            "_local = lambda: (TYPE_CHECKING := True)\n\n"
            f"if TYPE_CHECKING:\n    {REEXPORT}",
            True,
        ),
        # A binding counts from where it runs (CodeRabbit, PR #4019): not for a
        # guard above it, except in the same loop; an annotation binds nothing.
        (
            "true_after_guard",
            "from typing import TYPE_CHECKING\n\n"
            f"if TYPE_CHECKING:\n    {REEXPORT}\nTYPE_CHECKING = True\n",
            True,
        ),
        (
            "true_later_in_loop",
            "from typing import TYPE_CHECKING\n\nfor _ in range(2):\n"
            f"    if TYPE_CHECKING:\n        {REEXPORT}\n    TYPE_CHECKING = True\n",
            False,
        ),
        (
            "annotation_only",
            "from typing import TYPE_CHECKING\n\nTYPE_CHECKING: bool\n"
            f"if TYPE_CHECKING:\n    {REEXPORT}",
            True,
        ),
        (
            "annotated_true",
            f"TYPE_CHECKING: bool = True\nif TYPE_CHECKING:\n    {REEXPORT}",
            False,
        ),
        (
            "reset_before_guard",
            "TYPE_CHECKING = True\nTYPE_CHECKING = False\n"
            f"if TYPE_CHECKING:\n    {REEXPORT}",
            True,
        ),
        (
            "reimport_before_guard",
            "TYPE_CHECKING = True\nfrom typing import TYPE_CHECKING\n"
            f"if TYPE_CHECKING:\n    {REEXPORT}",
            True,
        ),
        (
            "conditional_reset_before_guard",
            "TYPE_CHECKING = True\nif False:\n    TYPE_CHECKING = False\n"
            f"if TYPE_CHECKING:\n    {REEXPORT}",
            False,
        ),
    ]
    for tag, util_src, should_dangle in guard_cases:
        r = tmp_path / tag
        d = _move(r, util_src)
        if should_dangle:
            assert _callers(d) == _DANGLES, tag
            assert (f"{PROJECT}.py.app", "slug") in [
                (x["importer"], x["name"]) for x in d["dangling_importers"]
            ], tag
            assert "ImportError" in _runs(r), tag
        else:
            assert d["dangling_callers"] == [], tag
            assert d["dangling_importers"] == [], tag
            assert _runs(r) == "hello-world", tag

    # Definition inside TYPE_CHECKING dangles; definition in its else branch runs and does not dangle.
    indented = "".join(f"    {ln}\n" for ln in UTIL.splitlines())
    for tag, text_src, should_dangle in [
        (
            "def_tc",
            "from typing import TYPE_CHECKING\n\nif TYPE_CHECKING:\n\n" + indented,
            True,
        ),
        (
            "def_else",
            "from typing import TYPE_CHECKING\n\nif TYPE_CHECKING:\n    pass\nelse:\n\n"
            + indented,
            False,
        ),
    ]:
        r = tmp_path / tag
        st, up = _index(r, FILES)
        (r / "py/text.py").write_text(text_src, encoding="utf-8")
        (r / "py/util.py").write_text(REEXPORT, encoding="utf-8")
        d = observe(
            st.fetch_all,
            PROJECT,
            ["py/util.py", "py/text.py"],
            lambda: up.reingest(["py/util.py", "py/text.py"]),
            repo_root=r,
        )
        assert (_callers(d) == _DANGLES) is should_dangle, tag
        assert (
            "ImportError" in _runs(r) if should_dangle else _runs(r) == "hello-world"
        ), tag


def test_typescript_reexport_clauses_target_exports_and_default_wrappers(
    tmp_path: Path,
) -> None:
    # 1. Re-export clauses & type-only erasure.
    clause_cases = [
        ('export { slug } from "./text";\n', []),
        (
            'import { slug } from "./text";\nexport function other(): string { return slug("A"); }\n',
            _DANGLES,
        ),
        ('import { slug } from "./text";\nexport { slug as other };\n', _DANGLES),
        ("", _DANGLES),
        ('export type { slug } from "./text";\n', _DANGLES),
        ('export { type slug } from "./text";\n', _DANGLES),
        ('import { slug } from "./text";\nexport type { slug };\n', _DANGLES),
        ('import { slug } from "./text";\nexport { type slug };\n', _DANGLES),
        ('import type { slug } from "./text";\nexport { slug };\n', _DANGLES),
        ('export { type Other, slug } from "./text";\n', []),
        ('import { slug } from "./text";\nexport { slug };\n', []),
        ('import { slug } from "./text";\nexport { /* kept */ slug as slug };\n', []),
        ('import { slug as s } from "./text";\nexport { s as slug };\n', []),
        (
            "function slugify(s: string): string { return s; }\nexport { slugify as slug };\n",
            [],
        ),
    ]
    for i, (util_after, expected) in enumerate(clause_cases):
        assert _callers(_move_ts(tmp_path / f"cl_{i}", util_after)) == expected, (
            util_after
        )

    # 2. Target must export the named symbol.
    target_cases = [
        (_TS_PLAIN_SLUG, _DANGLES),
        (f"export default {_TS_PLAIN_SLUG}", _DANGLES),
        (TS_SLUG, []),
        ("export const slug = (s: string): string => s.toLowerCase();\n", []),
        (f"{_TS_PLAIN_SLUG}\nexport {{ slug }};\n", []),
        (
            _TS_PLAIN_SLUG.replace("slug", "slugify", 1)
            + "\nexport { slugify as slug };\n",
            [],
        ),
    ]
    for i, (text, expected) in enumerate(target_cases):
        assert (
            _callers(
                _move_ts(tmp_path / f"tg_{i}", 'export { slug } from "./text";\n', text)
            )
            == expected
        ), text

    # 3. Default exports, wrappers, globals, const/hoisted aliases, and mutation invalidations.
    default_cases = [
        (f"export default {_TS_PLAIN_SLUG}", []),
        ("export default function (s: string): string { return s; }\n", []),
        (
            "export default async function (s: string): Promise<string> { return s; }\n",
            [],
        ),
        ("export default (s: string): string => s.toLowerCase();\n", []),
        (f"{_TS_PLAIN_SLUG}\nexport default slug;\n", []),
        ("class Slugger {}\nexport default new Slugger();\n", []),
        ("export default { lower: true };\n", _DANGLES),
        ("export default interface Slug { s: string; }\n", _DANGLES),
        ("export default ({ lower: true });\n", _DANGLES),
        ("export default ((({ lower: true })));\n", _DANGLES),
        ("export default ({ lower: true } /* options */);\n", _DANGLES),
        ("export default { lower: true } as const;\n", _DANGLES),
        ("export default { lower: true } satisfies object;\n", _DANGLES),
        ("export default <object>{ lower: true };\n", _DANGLES),
        ("export default (0, { lower: true });\n", _DANGLES),
        ('export default ["slug"];\n', _DANGLES),
        ("export default `slug`;\n", _DANGLES),
        ("export default -1;\n", _DANGLES),
        ('export default "sl" + "ug";\n', _DANGLES),
        ("export default (missing as unknown);\n", _DANGLES),
        ("export default (String);\n", []),
        ("export default String;\n", []),
        ("export default JSON;\n", _DANGLES),
        ("export default (Math);\n", _DANGLES),
        ("const JSON = String;\nexport default JSON;\n", []),
        (f"{_TS_PLAIN_SLUG}\nconst alias = (slug);\nexport default alias;\n", []),
        ("const a = b;\nconst b = a;\nexport default a;\n", _DANGLES),
        ("const impl = String;\nconst alias = impl;\nexport default alias;\n", []),
        ("const impl = String, alias = impl;\nexport default alias;\n", []),
        (
            "const alias = impl;\nfunction impl(s: string): string { return s; }\nexport default alias;\n",
            [],
        ),
        (
            "const alias = impl;\nexport function impl(s: string): string { return s; }\nexport default alias;\n",
            [],
        ),
        (
            "const alias = impl;\nfunction* impl(s: string) { yield s; }\nexport default alias;\n",
            [],
        ),
        ("let alias = String;\nalias = null;\nexport default alias;\n", _DANGLES),
        ("var alias = String;\nexport default alias;\n", _DANGLES),
        (
            "const alias = impl;\nconst impl = String;\nexport default alias;\n",
            _DANGLES,
        ),
        ("const alias = impl, impl = String;\nexport default alias;\n", _DANGLES),
        ("const alias = impl;\nlet impl = String;\nexport default alias;\n", _DANGLES),
        ("const alias = impl;\nvar impl = String;\nexport default alias;\n", _DANGLES),
        ("const alias = impl;\nclass impl {}\nexport default alias;\n", _DANGLES),
        (
            "impl = null;\nconst alias = impl;\nfunction impl(s: string): string { return s; }\nexport default alias;\n",
            _DANGLES,
        ),
        (
            "function impl(s: string): string { return s; }\nimpl = null;\nconst alias = impl;\nexport default alias;\n",
            _DANGLES,
        ),
        (
            "function impl(s: string): string { return s; }\n(() => { impl = null; })();\nconst alias = impl;\nexport default alias;\n",
            _DANGLES,
        ),
        (
            "function impl(s: string): string { return s; }\nclass Reset { static { impl = null; } }\nconst alias = impl;\nexport default alias;\n",
            _DANGLES,
        ),
        (
            "function impl(s: string): string { return s; }\nfunction unrelated(impl: unknown): void { impl = null; }\nconst alias = impl;\nexport default alias;\n",
            [],
        ),
        (
            "function impl(s: string): string { return s; }\nimpl = impl;\nconst alias = impl;\nexport default alias;\n",
            [],
        ),
        ("const String = 5;\nexport default String;\n", _DANGLES),
        (f"{_TS_PLAIN_SLUG}\nexport default (slug as typeof slug);\n", []),
        (f"{_TS_PLAIN_SLUG}\nexport default slug!;\n", []),
        (f"{_TS_PLAIN_SLUG}\nexport default ({{ lower: true }}, slug);\n", []),
        (
            "export default ((s: string): string => s) satisfies (s: string) => string;\n",
            [],
        ),
        (f"{_TS_PLAIN_SLUG}\nconst on = true;\nexport default on ? slug : slug;\n", []),
        (f"{_TS_PLAIN_SLUG}\nexport default null ?? slug;\n", []),
    ]
    for i, (text, expected) in enumerate(default_cases):
        assert (
            _callers(
                _move_ts(
                    tmp_path / f"df_{i}",
                    'export { default as slug } from "./text";\n',
                    text,
                )
            )
            == expected
        ), text

    # 4. Anonymous default class re-export.
    r_cls = tmp_path / "anon_cls"
    widget = 'export class Widget {\n  name(): string {\n    return "w";\n  }\n}\n'
    app_cls = 'import { Widget } from "./util";\nexport function page(): Widget { return new Widget(); }\n'
    st_c, up_c = _index(r_cls, {"src/util.ts": widget, "src/app.ts": app_cls})
    (r_cls / "src/text.ts").write_text(
        widget.replace("export class Widget", "export default class"), encoding="utf-8"
    )
    (r_cls / "src/util.ts").write_text(
        'export { default as Widget } from "./text";\n', encoding="utf-8"
    )
    d_c = observe(
        st_c.fetch_all,
        PROJECT,
        ["src/util.ts", "src/text.ts"],
        lambda: up_c.reingest(["src/util.ts", "src/text.ts"]),
        repo_root=r_cls,
    )
    assert d_c["dangling_callers"] == []


def test_cgr_check_passes_a_move_with_a_re_export(temp_repo: Path) -> None:
    root = temp_repo
    store, _ = _index(root, FILES)
    for args in (
        ["init", "-q"],
        ["add", "-A"],
        ["-c", "user.email=x@x", "-c", "user.name=x", "commit", "-qm", "init"],
        ["mv", "py/util.py", "py/text.py"],
    ):
        subprocess.run(["git", *args], cwd=root, check=True, capture_output=True)
    (root / "py/util.py").write_text(REEXPORT, encoding="utf-8")
    parsers, queries = load_parsers()
    delta = run_check(root, "HEAD", PROJECT, store, parsers, queries)
    assert delta["dangling_callers"] == []
    assert not has_findings(delta)
