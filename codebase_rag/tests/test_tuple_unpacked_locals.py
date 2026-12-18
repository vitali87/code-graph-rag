"""A tuple-unpacked local takes its element's type from the right-hand side.

Issue #1896 / #1900 / #1919. Tuple unpacking from annotated calls, parameters,
and locals types each element positionally while respecting rebinding, scope
isolation, local shadowing of imports, and annotation normalisation.
"""

from __future__ import annotations

from collections.abc import Iterator
from pathlib import Path

from tree_sitter import Node

from codebase_rag import constants as cs
from codebase_rag.graph_updater import GraphUpdater
from codebase_rag.parser_loader import load_parsers
from evals.cgr_graph import _StatefulIngestor

_DECOY_COLLIDES = "class Engine:\n    def resolve(self) -> int:\n        return 1\n"

_HEAD = (
    "from dataclasses import dataclass\n"
    "from pathlib import Path\n\n"
    "@dataclass\n"
    "class SourceMap:\n"
    "    sources: list[str]\n"
    "    base_dir: Path\n\n"
)

_TWO_CLASSES = (
    "class Widget:\n    def render(self) -> int:\n        return 1\n\n"
    "class Banner:\n    def render(self) -> int:\n        return 2\n"
)

_TWO = (
    "from .engine import Widget, Banner\n\n"
    "def fw() -> tuple[int, Widget]:\n    return (0, Widget())\n\n"
    "def fb() -> tuple[int, Banner]:\n    return (0, Banner())\n\n"
)

_OPAQUE = "def opaque(raw):\n    return raw\n\n"

_HELPERS_BANNER = (
    "from .engine import Banner\n\n"
    "def make_pair() -> tuple[int, Banner]:\n    return (0, Banner())\n"
)


def _functions(node: Node) -> Iterator[Node]:
    for child in node.children:
        if child.type == "function_definition":
            yield child
        yield from _functions(child)


def _edges(repo: Path, *, method: str) -> set[tuple[str, str]]:
    parsers, queries = load_parsers()
    store = _StatefulIngestor()
    GraphUpdater(ingestor=store, repo_path=repo, parsers=parsers, queries=queries).run(
        force=True
    )
    return {
        (str(src), str(tgt))
        for _sl, src, rel, _tl, tgt in store.edges
        if rel == cs.RelationshipType.CALLS.value and str(tgt).endswith(method)
    }


def _render_targets(
    tmp_path: Path, body: str, name: str = "proj"
) -> dict[str, set[str]]:
    repo = tmp_path / name
    repo.mkdir()
    (repo / "__init__.py").touch()
    (repo / "engine.py").write_text(_TWO_CLASSES)
    (repo / "app.py").write_text(_TWO + body)
    out: dict[str, set[str]] = {}
    for src, tgt in _edges(repo, method="render"):
        out.setdefault(src.rsplit(".", 1)[-1], set()).add(tgt.rsplit(".", 2)[-2])
    return out


def _local_types_map(
    tmp_path: Path,
    body: str,
    *,
    name: str = "proj",
    package: str = "",
    extra: dict[str, str] | None = None,
) -> dict[str, dict[str, str]]:
    repo = tmp_path / name
    module_dir = repo / package if package else repo
    module_dir.mkdir(parents=True)
    (repo / "__init__.py").touch()
    (module_dir / "__init__.py").touch()
    (module_dir / "engine.py").write_text(_TWO_CLASSES)
    source = _TWO + body
    (module_dir / "app.py").write_text(source)
    for filename, extra_src in (extra or {}).items():
        (module_dir / filename).write_text(extra_src)
    parsers, queries = load_parsers()
    updater = GraphUpdater(
        ingestor=_StatefulIngestor(), repo_path=repo, parsers=parsers, queries=queries
    )
    updater.run(force=True)
    tree = parsers[cs.SupportedLanguage.PYTHON].parse(source.encode())
    engine = updater.factory.type_inference.python_type_inference
    module_qn = ".".join(part for part in (name, package, "app") if part)
    return {
        (
            n.child_by_field_name("name").text or b""
        ).decode(): engine.build_local_variable_type_map(n, module_qn)
        for n in _functions(tree.root_node)
    }


def test_unpacked_locals_resolve_element_types_and_suppress_decoy(
    tmp_path: Path,
) -> None:
    # Unpack shapes: annotated var, direct call, parenthesised pattern.
    repo = tmp_path / "shapes"
    repo.mkdir()
    (repo / "__init__.py").touch()
    (repo / "engine.py").write_text(_DECOY_COLLIDES)
    (repo / "app.py").write_text(
        _HEAD + "def _parse_opt(raw: object) -> tuple[int, int, SourceMap] | None:\n"
        "    return None\n\n"
        "def _parse_pair(raw: object) -> tuple[int, SourceMap]:\n"
        "    return (0, SourceMap([], Path('.')))\n\n"
        "def via_var(raw: object) -> str:\n"
        "    parsed = _parse_opt(raw)\n"
        "    if parsed is None:\n        return ''\n"
        "    _ol, _oc, inner = parsed\n"
        "    return (inner.base_dir / 'x').resolve().as_posix()\n\n"
        "def direct(raw: object) -> str:\n"
        "    _ol, _oc, inner = _parse_opt(raw)\n"
        "    return (inner.base_dir / 'x').resolve().as_posix()\n\n"
        "def paren(raw: object) -> str:\n"
        "    (_ol, inner) = _parse_pair(raw)\n"
        "    return (inner.base_dir / 'x').resolve().as_posix()\n"
    )
    assert not _edges(repo, method="Engine.resolve")

    # Known-positive: unannotated call still triggers fallback.
    repo_red = tmp_path / "red"
    repo_red.mkdir()
    (repo_red / "__init__.py").touch()
    (repo_red / "engine.py").write_text(_DECOY_COLLIDES)
    (repo_red / "app.py").write_text(
        "def _parse_section(raw):\n    return raw\n\n"
        "def from_sections(raw):\n"
        "    _ol, _oc, inner = _parse_section(raw)\n"
        "    return (inner.base_dir / 'x').resolve()\n"
    )
    assert _edges(repo_red, method="Engine.resolve")

    # Heterogeneous positional binding, nearest preceding binding, and first-wins.
    got = _render_targets(
        tmp_path,
        "def _pair() -> tuple[Widget, Banner]:\n    return (Widget(), Banner())\n\n"
        "def first() -> int:\n    widget, _banner = _pair()\n    return widget.render()\n\n"
        "def second() -> int:\n    _widget, banner = _pair()\n    return banner.render()\n\n"
        "def nearest() -> int:\n"
        "    p = fw()\n    p = fb()\n    _n, w = p\n    return w.render()\n\n"
        "def later() -> int:\n"
        "    p = fw()\n    _n, w = p\n    p = fb()\n    return w.render()\n\n"
        "def keep_existing() -> int:\n"
        "    w = Widget()\n    _n, w = fb()\n    return w.render()\n",
        name="pos",
    )
    assert got["first"] == {"Widget"}
    assert got["second"] == {"Banner"}
    assert got["nearest"] == {"Banner"}
    assert got["later"] == {"Widget"}
    assert got["keep_existing"] == {"Widget"}


def test_annotated_parameter_and_local_rebinding_supersession(tmp_path: Path) -> None:
    maps = _local_types_map(
        tmp_path,
        _OPAQUE + "def two() -> tuple[int, Banner]:\n    return (0, Banner())\n\n"
        "def rebound_param(p: tuple[int, Banner]) -> int:\n"
        "    p = opaque(1)\n    _n, b = p\n    return b.render()\n\n"
        "def unpack_before_rebind() -> int:\n"
        "    p: tuple[int, Banner] = opaque(0)\n"
        "    _n, b = p\n    r = b.render()\n    p = opaque(1)\n    return r\n\n"
        "def rebind_drops_annot() -> int:\n"
        "    p: tuple[int, Banner] = opaque(0)\n"
        "    p = opaque(1)\n    _n, b = p\n    return b.render()\n\n"
        "def unreassigned_annot() -> int:\n"
        "    p: tuple[int, Banner] = opaque(0)\n"
        "    _n, b = p\n    return b.render()\n\n"
        "def nearest_decl() -> int:\n"
        "    q: tuple[int, Widget]\n    q = opaque(0)\n"
        "    q: tuple[int, Banner]\n    q = two()\n    _n, b = q\n    return b.render()\n\n"
        "def second_decl_covers_own() -> int:\n"
        "    q: tuple[int, Widget]\n    q = opaque(0)\n"
        "    q: tuple[int, Banner]\n    q = opaque(1)\n    _n, b = q\n    return b.render()\n\n"
        "def decl_covers_only_first() -> int:\n"
        "    q: tuple[int, Banner]\n    q = opaque(0)\n    q = opaque(1)\n"
        "    _n, b = q\n    return b.render()\n\n"
        "def decl_unassigned() -> int:\n"
        "    q: tuple[int, Banner]\n    q = opaque(0)\n    _n, w = q\n    return w.render()\n",
    )
    assert "b" not in maps["rebound_param"]
    assert maps["unpack_before_rebind"].get("b") == "Banner"
    assert "b" not in maps["rebind_drops_annot"]
    assert maps["unreassigned_annot"]["b"] == "Banner"
    assert maps["nearest_decl"]["q"] == "tuple[int, Banner]"
    assert maps["second_decl_covers_own"].get("b") == "Banner"
    assert "b" not in maps["decl_covers_only_first"]
    assert maps["decl_unassigned"].get("q") == "tuple[int, Banner]"
    assert maps["decl_unassigned"].get("w") == "Banner"


def test_tuple_generics_unions_mismatch_and_self_text(tmp_path: Path) -> None:
    maps = _local_types_map(
        tmp_path,
        "from typing import Optional, Self\n\n"
        "def three() -> tuple[int, Widget, Banner]:\n    return (0, Widget(), Banner())\n\n"
        "def opt() -> Optional[tuple[int, Banner]]:\n    return None\n\n"
        "def nested() -> tuple[int, dict[str, list[Widget]], Banner]:\n"
        "    return (0, {}, Banner())\n\n"
        "def elem_union() -> tuple[Widget | None, Banner]:\n    return (None, Banner())\n\n"
        "def mismatch() -> int:\n    a, b = three()\n    return b.render()\n\n"
        "def use_opt() -> int:\n    _n, b = opt()\n    return b.render()\n\n"
        "def use_nested() -> int:\n    _n, d, b = nested()\n    return b.render()\n\n"
        "def use_union() -> int:\n    w, b = elem_union()\n    return b.render()\n\n"
        "class Host:\n"
        "    def use_self(self, p: tuple[int, Self]) -> int:\n"
        "        _n, w = p\n        return 0\n",
        package="pkg",
    )
    assert "a" not in maps["mismatch"]
    assert "b" not in maps["mismatch"]
    assert maps["use_opt"].get("b") == "Banner"
    assert maps["use_nested"].get("b") == "Banner"
    assert maps["use_nested"].get("d") == "dict[str, list[Widget]]"
    assert maps["use_union"].get("b") == "Banner"
    assert maps["use_union"].get("w") == "Widget | None"
    assert maps["use_self"].get("w") == "Self"


def test_non_assignment_rebindings_and_nested_scopes_isolate_unpacking(
    tmp_path: Path,
) -> None:
    rebindings = {
        "non_call": "    p = supplied\n",
        "augmented": "    p += supplied\n",
        "for_loop": "    for p in supplied:\n        pass\n",
        "with_as": "    with supplied as p:\n        pass\n",
        "pattern_target": "    p, q = supplied\n",
        "pattern_target_call": "    p, q = fw()\n",
        "with_tuple_target": "    with supplied as (p, q):\n        pass\n",
        "walrus": "    if (p := supplied):\n        pass\n",
        "except_as": "    try:\n        pass\n    except Exception as p:\n        pass\n",
    }
    fns = [
        f"def rebind_{k}(supplied) -> int:\n    p = fw()\n{stmt}    _n, w = p\n    return w.render()\n"
        for k, stmt in rebindings.items()
    ]
    fns.append(
        "def nested_rebind() -> int:\n"
        "    p = fw()\n"
        "    def helper() -> int:\n        p = fb()\n        return 0\n"
        "    _n, w = p\n    return w.render() + helper()\n"
    )
    fns.append(
        "def nested_unpack(supplied) -> int:\n"
        "    w = supplied\n"
        "    def helper() -> int:\n        _n, w = fw()\n        return w.render()\n"
        "    return w.render() + helper()\n"
    )
    maps = _local_types_map(tmp_path, "\n".join(fns))
    for k in rebindings:
        assert "w" not in maps[f"rebind_{k}"], (k, maps[f"rebind_{k}"])
    assert maps["nested_rebind"].get("w") == "Widget"
    assert "w" not in maps["nested_unpack"]


def test_module_qualified_and_typed_local_shadow_unpacking(tmp_path: Path) -> None:
    maps = _local_types_map(
        tmp_path,
        "from . import helpers\n"
        "from .factory import Maker\n\n"
        "def use_mod() -> int:\n    _n, w = helpers.make_pair()\n    return w.render()\n\n"
        "def use_typed_shadow() -> int:\n"
        "    helpers = Maker()\n    _n, w = helpers.make_pair()\n    return w.render()\n",
        extra={
            "helpers.py": _HELPERS_BANNER,
            "factory.py": (
                "from .engine import Widget\n\n"
                "class Maker:\n"
                "    def make_pair(self) -> tuple[int, Widget]:\n"
                "        return (0, Widget())\n"
            ),
        },
    )
    assert maps["use_mod"].get("w") == "Banner"
    assert maps["use_typed_shadow"].get("w") == "Widget"


def test_untyped_local_bindings_shadow_imported_names_for_unpacking(
    tmp_path: Path,
) -> None:
    mod_cases = (
        "from . import helpers\n\n"
        "def s_local(supplied):\n    helpers = supplied\n    _n, w = helpers.make_pair()\n\n"
        "def s_param(helpers):\n    _n, w = helpers.make_pair()\n\n"
        "def s_later(supplied):\n    _n, w = helpers.make_pair()\n    helpers = supplied\n\n"
        "def s_for(supplied):\n    for helpers in supplied:\n        pass\n    _n, w = helpers.make_pair()\n\n"
        "def s_with_tuple(supplied):\n    with supplied as (helpers, x):\n        pass\n    _n, w = helpers.make_pair()\n\n"
        "def s_walrus(supplied):\n    if (helpers := supplied):\n        pass\n    _n, w = helpers.make_pair()\n\n"
        "def s_except(supplied):\n    try:\n        pass\n    except Exception as helpers:\n        pass\n    _n, w = helpers.make_pair()\n\n"
        "def s_ext_import(supplied):\n    import os as helpers\n    _n, w = helpers.make_pair()\n\n"
        "def s_nested_def(supplied):\n    def helpers():\n        return 0\n    _n, w = helpers.make_pair()\n\n"
        "def s_match(supplied):\n    match supplied:\n        case [helpers]:\n            pass\n    _n, w = helpers.make_pair()\n\n"
        "def outer_enc(supplied):\n    helpers = supplied\n"
        "    def s_enclosing():\n        _n, w = helpers.make_pair()\n\n"
        "def ok_match_val(supplied):\n    match supplied:\n        case helpers.X:\n            pass\n    _n, w = helpers.make_pair()\n\n"
        "class K:\n    helpers = 1\n"
        "    def ok_class_attr(self):\n        _n, w = helpers.make_pair()\n\n"
        "def ok_nested_local(supplied):\n    def inner():\n        helpers = supplied\n    _n, w = helpers.make_pair()\n\n"
        "def ok_attr_target(obj):\n    obj.helpers = obj\n    _n, w = helpers.make_pair()\n"
    )
    maps1 = _local_types_map(
        tmp_path, mod_cases, name="modshadow", extra={"helpers.py": _HELPERS_BANNER}
    )
    for fn in (
        "s_local",
        "s_param",
        "s_later",
        "s_for",
        "s_with_tuple",
        "s_walrus",
        "s_except",
        "s_ext_import",
        "s_nested_def",
        "s_match",
        "s_enclosing",
    ):
        assert maps1[fn].get("w") is None, (fn, maps1[fn])
    for fn in ("ok_match_val", "ok_class_attr", "ok_nested_local", "ok_attr_target"):
        assert maps1[fn].get("w") == "Banner", (fn, maps1[fn])

    # Imported function shadow vs unshadowed, and body-level project re-imports.
    fn_cases = (
        "from .helpers import make_pair\n\n"
        "def s_fn_local(supplied):\n    make_pair = supplied\n    _n, w = make_pair()\n\n"
        "def ok_fn_unshadowed():\n    _n, w = make_pair()\n\n"
        "def ok_body_from_fn():\n    from .helpers import make_pair\n    _n, w = make_pair()\n\n"
        "def ok_body_from_mod():\n    from . import helpers\n    _n, w = helpers.make_pair()\n\n"
        "def ok_body_alias():\n    from .helpers import make_pair as mp\n    _n, w = mp()\n"
    )
    maps2 = _local_types_map(
        tmp_path, fn_cases, name="fnshadow", extra={"helpers.py": _HELPERS_BANNER}
    )
    assert maps2["s_fn_local"].get("w") is None
    for fn in (
        "ok_fn_unshadowed",
        "ok_body_from_fn",
        "ok_body_from_mod",
        "ok_body_alias",
    ):
        assert maps2[fn].get("w") == "Banner", (fn, maps2[fn])


def test_tuple_typed_parameter_local_and_annotation_precedence(tmp_path: Path) -> None:
    maps = _local_types_map(
        tmp_path,
        _OPAQUE
        + "def from_param(p: tuple[int, Banner]) -> int:\n    _n, w = p\n    return w.render()\n\n"
        "def from_local() -> int:\n"
        "    q: tuple[Widget, Banner] = (Widget(), Banner())\n    w, b = q\n    return b.render()\n\n"
        "def from_untyped_call() -> int:\n"
        "    q: tuple[int, Banner] = opaque(1)\n    _n, w = q\n    return w.render()\n\n"
        "def precedence() -> int:\n"
        "    x: Banner = Widget()\n"
        "    y: Banner = opaque(1)\n"
        "    z: 'Banner' = opaque(1)\n"
        "    return x.render() + y.render() + z.render()\n",
    )
    assert maps["from_param"].get("w") == "Banner"
    assert maps["from_local"].get("w") == "Widget"
    assert maps["from_local"].get("b") == "Banner"
    assert maps["from_untyped_call"].get("w") == "Banner"
    assert (
        maps["precedence"].get("x"),
        maps["precedence"].get("y"),
        maps["precedence"].get("z"),
    ) == ("Widget", "Banner", "Banner")


def test_annotated_local_normalisation_and_container_loop_types(tmp_path: Path) -> None:
    body = (
        "from typing import List, Optional\n\n"
        + _OPAQUE
        + "def load() -> list[Widget]:\n    return [Widget()]\n\n"
        "def opt() -> int:\n    y: Optional[Banner] = opaque(1)\n    return y.render()\n\n"
        "def opt_q() -> int:\n    y: Optional['Banner'] = opaque(1)\n    return y.render()\n\n"
        "def pipe() -> int:\n    y: Banner | None = opaque(1)\n    return y.render()\n\n"
        "def quoted() -> int:\n    y: 'Banner' = opaque(1)\n    return y.render()\n\n"
        "def loop_from_value() -> int:\n"
        "    items: List[Widget] = load()\n    for w in items:\n        w.render()\n    return 0\n\n"
        "def loop_from_annot() -> int:\n"
        "    items: List[Widget] = opaque(1)\n    for w in items:\n        w.render()\n    return 0\n\n"
        "def unreadable_dict() -> int:\n"
        "    d: dict[str, Widget] = opaque(1)\n    for k in d:\n        k.render()\n    return 0\n"
    )
    maps = _local_types_map(tmp_path, body, name="norm")
    for fn in ("opt", "opt_q", "pipe", "quoted"):
        assert maps[fn].get("y") == "Banner", (fn, maps[fn])
    assert maps["loop_from_value"].get("w") == "Widget"
    assert maps["loop_from_annot"].get("items") == "list[Widget]"
    assert maps["loop_from_annot"].get("w") == "Widget"
    assert "d" not in maps["unreadable_dict"]
    assert "k" not in maps["unreadable_dict"]

    targets = _render_targets(tmp_path, body, name="norm_edges")
    for fn in ("opt", "opt_q", "pipe", "quoted"):
        assert targets.get(fn) == {"Banner"}, (fn, targets)
