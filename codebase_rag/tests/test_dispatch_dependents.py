"""Dispatch discovery tested against synthetic graphs (issue #3338)."""

from __future__ import annotations

from codebase_rag.dispatch_dependents import (
    ClassChange,
    ScannedFile,
    _descendant_methods,
    base_change_component_qns,
    build_class_changes,
    dispatch_target_prefixes,
    scan_python_classes,
)

PROJECT = "proj"


def _scanned(
    key: str, module_qn: str, source: str, *, package_init: bool = False
) -> ScannedFile:
    classes, imports = scan_python_classes(source.encode())
    return ScannedFile(key, module_qn, package_init, classes, imports)


def _change(
    qn: str,
    old_methods: set[str],
    new_methods: set[str],
    old_bases: tuple[str, ...] = (),
    new_bases: tuple[str, ...] = (),
) -> ClassChange:
    return ClassChange(
        qn, frozenset(old_methods), frozenset(new_methods), old_bases, new_bases
    )


def test_scan_python_classes_nesting_and_unparsable() -> None:
    source = """from typing import Generic, Protocol, TypeVar

T = TypeVar("T")


class Outer(Generic[T]):
    def outer_method(self): ...

    class Inner:
        def inner_method(self): ...

    def with_nested(self):
        class Local:
            def local_method(self): ...
"""
    classes, imports = scan_python_classes(source.encode())
    assert classes[("Outer",)].methods == {"outer_method", "with_nested"}
    assert classes[("Outer",)].bases == ("Generic",)
    assert classes[("Outer", "Inner")].methods == {"inner_method"}
    assert ("Outer", "with_nested", "Local") not in classes
    assert any(binding.name == "Protocol" for binding in imports)

    assert scan_python_classes(b"class Broken(:\n") == ({}, ())


def test_base_resolution_imports_shadowing_dotted_ambiguous_and_lifecycle() -> None:
    # Import vs same-module shadow.
    imp = _scanned(
        "pkg/mod.py",
        "proj.pkg.mod",
        "from base import Transformer\n\nclass Splitter(Transformer):\n    pass\n",
    )
    assert [
        c.new_bases
        for c in build_class_changes(
            [imp],
            {"proj.base.Transformer": "base.py"},
            {},
            {},
            PROJECT,
            changed_keys=["pkg/mod.py"],
        )
    ] == [("proj.base.Transformer",)]

    shadow = _scanned(
        "mod.py",
        "proj.mod",
        "from base import Transformer\n\nclass Transformer:\n    pass\n\n"
        "class Splitter(Transformer):\n    pass\n",
    )
    sh_changes = build_class_changes(
        [shadow],
        {"proj.base.Transformer": "base.py"},
        {},
        {},
        PROJECT,
        changed_keys=["mod.py"],
    )
    assert next(c for c in sh_changes if c.qn == "proj.mod.Splitter").new_bases == (
        "proj.mod.Transformer",
    )

    # Relative, aliased, and dotted imports.
    rel = _scanned(
        "pkg/sub/mod.py",
        "proj.pkg.sub.mod",
        "from ..base import Transformer\nfrom .sib import Helper as H\n\n"
        "class A(Transformer, H):\n    pass\n",
    )
    assert build_class_changes(
        [rel],
        {
            "proj.pkg.base.Transformer": "pkg/base.py",
            "proj.pkg.sub.sib.Helper": "pkg/sub/sib.py",
        },
        {},
        {},
        PROJECT,
        changed_keys=["pkg/sub/mod.py"],
    )[0].new_bases == ("proj.pkg.base.Transformer", "proj.pkg.sub.sib.Helper")

    for src, known, expected in (
        (
            "from pkg import base\n\nclass Child(base.Transformer):\n    def do_match(self): ...\n",
            {"proj.pkg.base.Transformer": "pkg/base.py"},
            ("proj.pkg.base.Transformer",),
        ),
        (
            "import pkg.mod as m\n\nclass Child(m.Transformer):\n    def do_match(self): ...\n",
            {"proj.pkg.mod.Transformer": "pkg/mod.py"},
            ("proj.pkg.mod.Transformer",),
        ),
        (
            "import base\n\nclass Child(base.Transformer):\n    def do_match(self): ...\n",
            {"proj.base.Transformer": "base.py"},
            ("proj.base.Transformer",),
        ),
    ):
        ch = build_class_changes(
            [_scanned("child.py", "proj.child", src)],
            known,
            {},
            {},
            PROJECT,
            changed_keys=["child.py"],
        )
        assert [c.new_bases for c in ch] == [expected]

    # Protocol and external bases produce no subclass edge.
    ext = _scanned(
        "real.py",
        "proj.real",
        "from typing import Protocol\n\nclass Client(Protocol):\n    def get(self): ...\n\n"
        "class MyDict(dict):\n    def get(self): ...\n",
    )
    by_qn = {
        c.qn: c
        for c in build_class_changes(
            [ext], {}, {}, {}, PROJECT, changed_keys=["real.py"]
        )
    }
    assert by_qn["proj.real.Client"].new_bases == ()
    assert by_qn["proj.real.MyDict"].new_bases == ()

    # Ambiguous bare same-named base falls back to all known.
    amb = _scanned(
        "split.py",
        "proj.split",
        "class Splitter(Transformer):\n    def do_match(self): ...\n",
    )
    amb_ch = build_class_changes(
        [amb],
        {"proj.a.Transformer": "a.py", "proj.b.Transformer": "b.py"},
        {},
        {},
        PROJECT,
        changed_keys=["split.py"],
    )
    assert set(amb_ch[0].new_bases) == {"proj.a.Transformer", "proj.b.Transformer"}

    # Graph-backed unchanged base and base added this run.
    gb = _scanned(
        "child.py",
        "proj.child",
        "from root import Root\n\nclass Child(Root):\n    def m(self): ...\n",
    )
    assert [
        c.new_bases
        for c in build_class_changes(
            [gb],
            {"proj.child.Child": "child.py"},
            {"proj.child.Child": {"m"}},
            {},
            PROJECT,
            changed_keys=["child.py"],
            graph_class_qns={"proj.root.Root"},
        )
    ] == [("proj.root.Root",)]

    base = _scanned("base.py", "proj.base", "class Base:\n    def m(self): ...\n")
    child = _scanned(
        "child.py",
        "proj.child",
        "from base import Base\n\nclass Child(Base):\n    def m(self): ...\n",
    )
    both = build_class_changes(
        [base, child], {}, {}, {}, PROJECT, changed_keys=["base.py", "child.py"]
    )
    assert next(c for c in both if c.qn == "proj.child.Child").new_bases == (
        "proj.base.Base",
    )

    # Matching scan -> no change; removed class -> old state only.
    same = _scanned(
        "split.py",
        "proj.split",
        "from base import Transformer\n\nclass Splitter(Transformer):\n    def do_match(self): ...\n",
    )
    assert (
        build_class_changes(
            [same],
            {"proj.split.Splitter": "split.py"},
            {"proj.split.Splitter": {"do_match"}},
            {"proj.split.Splitter": ["proj.base.Transformer"]},
            PROJECT,
            changed_keys=["split.py"],
        )
        == []
    )
    assert build_class_changes(
        [],
        {"proj.split.Splitter": "split.py"},
        {"proj.split.Splitter": {"do_match"}},
        {"proj.split.Splitter": ["proj.base.Transformer"]},
        PROJECT,
        changed_keys=["split.py"],
    ) == [
        ClassChange(
            "proj.split.Splitter",
            frozenset({"do_match"}),
            frozenset(),
            ("proj.base.Transformer",),
            (),
            present=False,
        )
    ]


def test_reexport_and_external_spelling_disambiguation() -> None:
    # Unresolved import comment-only and new unbacked subclass both report no change.
    unres = _scanned(
        "ext.py",
        "proj.ext",
        "from foo import Bar\n\nclass Child(Bar):\n    def get(self): ...\n",
    )
    assert (
        build_class_changes(
            [unres],
            {"proj.ext.Child": "ext.py"},
            {"proj.ext.Child": {"get"}},
            {"proj.ext.Child": ["foo.Bar"]},
            PROJECT,
            changed_keys=["ext.py"],
        )
        == []
    )
    assert (
        build_class_changes(
            [
                _scanned(
                    "t.py",
                    "proj.t",
                    "from foo import Bar\n\nclass Child(Bar):\n    pass\n",
                )
            ],
            {},
            {},
            {},
            PROJECT,
            changed_keys=["t.py"],
        )
        == []
    )

    # Unique re-export spelling: no-change on edit, defining base on new subclass.
    reexp = _scanned(
        "tests/test_client.py",
        "proj.tests.test_client",
        "from pkg import Client\n\nclass Child(Client):\n    pass\n",
    )
    assert (
        build_class_changes(
            [reexp],
            {"proj.tests.test_client.Child": "tests/test_client.py"},
            {},
            {"proj.tests.test_client.Child": ["proj.pkg._client.Client"]},
            PROJECT,
            changed_keys=["tests/test_client.py"],
            graph_class_qns={"proj.pkg._client.Client"},
        )
        == []
    )
    assert build_class_changes(
        [reexp],
        {},
        {},
        {},
        PROJECT,
        changed_keys=["tests/test_client.py"],
        graph_class_qns={"proj.pkg._client.Client"},
    )[0].new_bases == ("proj.pkg._client.Client",)

    # Ambiguous & deeper rivals report change on edit and retain defining classes on add.
    for rivals in (
        {"proj.pkg._client.Client", "proj.pkg._api.Client"},
        {"proj.pkg._client.Client", "proj.pkg.deep.impl.Client"},
    ):
        ed = build_class_changes(
            [reexp],
            {"proj.tests.test_client.Child": "tests/test_client.py"},
            {},
            {"proj.tests.test_client.Child": ["proj.pkg._client.Client"]},
            PROJECT,
            changed_keys=["tests/test_client.py"],
            graph_class_qns=rivals,
        )
        assert len(ed) == 1
        assert ed[0].new_bases == ()

    deep_new = build_class_changes(
        [reexp],
        {},
        {},
        {},
        PROJECT,
        changed_keys=["tests/test_client.py"],
        graph_class_qns={"proj.pkg.deep.impl.Client"},
    )
    assert deep_new[0].new_bases == ("proj.pkg.Client", "proj.pkg.deep.impl.Client")

    amb_new = build_class_changes(
        [reexp],
        {},
        {},
        {},
        PROJECT,
        changed_keys=["tests/test_client.py"],
        graph_class_qns={"proj.pkg._client.Client", "proj.pkg._api.Client"},
    )
    assert amb_new[0].new_bases == (
        "proj.pkg.Client",
        "proj.pkg._api.Client",
        "proj.pkg._client.Client",
    )

    reexp_m = _scanned(
        "tests/test_client.py",
        "proj.tests.test_client",
        "from pkg import Client\n\nclass Child(Client):\n    def m(self): ...\n",
    )
    rival_ch = build_class_changes(
        [reexp_m],
        {},
        {"proj.pkg._client.Client": {"m"}},
        {"proj.pkg._client.Client": []},
        PROJECT,
        changed_keys=["tests/test_client.py"],
        graph_class_qns={"proj.pkg._client.Client", "proj.pkg.deep.impl.Client"},
    )
    prefixes, base_qns = dispatch_target_prefixes(
        rival_ch,
        {"proj.pkg._client.Client": []},
        {"proj.pkg._client.Client": {"m"}, "proj.pkg.deep.impl.Client": {"other"}},
        {},
        PROJECT,
    )
    assert "proj.pkg._client.Client.m" in prefixes
    assert "proj.pkg._client.Client" in base_qns

    # External <-> first-party identity transitions & mixed bases.
    ext_to_fp = build_class_changes(
        [unres],
        {"proj.ext.Child": "ext.py"},
        {"proj.ext.Child": {"get"}},
        {"proj.ext.Child": ["foo.Bar"]},
        PROJECT,
        changed_keys=["ext.py"],
        graph_class_qns={"proj.foo.Bar"},
    )
    assert ext_to_fp[0].old_bases == ("foo.Bar",)
    assert ext_to_fp[0].new_bases == ("proj.foo.Bar",)
    p_fp, _ = dispatch_target_prefixes(
        ext_to_fp,
        {"proj.ext.Child": ["foo.Bar"]},
        {"proj.ext.Child": {"get"}, "proj.foo.Bar": {"get"}},
        {},
        PROJECT,
    )
    assert "proj.foo.Bar.get" in p_fp

    fp_to_ext = build_class_changes(
        [_scanned("ext.py", "proj.ext", "class Child(Bar):\n    def get(self): ...\n")],
        {"proj.ext.Child": "ext.py", "foo.Bar": "foo.py"},
        {"proj.ext.Child": {"get"}},
        {"proj.ext.Child": ["proj.foo.Bar"]},
        PROJECT,
        changed_keys=["ext.py"],
        graph_class_qns={"proj.foo.Bar"},
    )
    assert fp_to_ext[0].old_bases == ("proj.foo.Bar",)
    assert fp_to_ext[0].new_bases == ("foo.Bar", "proj.foo.Bar")

    added_base = _scanned("base.py", "proj.foo", "class Bar:\n    def get(self): ...\n")
    added_res = build_class_changes(
        [added_base, unres],
        {"proj.ext.Child": "ext.py"},
        {"proj.ext.Child": {"get"}},
        {"proj.ext.Child": ["foo.Bar"]},
        PROJECT,
        changed_keys=["base.py", "ext.py"],
    )
    ch_added = next(c for c in added_res if c.qn == "proj.ext.Child")
    assert ch_added.old_bases == ("foo.Bar",)
    assert ch_added.new_bases == ("proj.foo.Bar",)

    mixed = _scanned(
        "ext.py",
        "proj.ext",
        "from local import LocalBase\nfrom foo import ExternalBase\n\n"
        "class Child(LocalBase, ExternalBase):\n    def get(self): ...\n",
    )
    assert (
        build_class_changes(
            [mixed],
            {"proj.ext.Child": "ext.py"},
            {"proj.ext.Child": {"get"}},
            {"proj.ext.Child": ["foo.ExternalBase", "proj.local.LocalBase"]},
            PROJECT,
            changed_keys=["ext.py"],
            graph_class_qns={"proj.local.LocalBase"},
        )
        == []
    )


def test_subclass_targets_method_union_components_and_descendants() -> None:
    hierarchy = {
        "proj.m.Child": ["proj.m.Grandparent"],
        "proj.m.New": ["proj.m.Child"],
    }
    prefixes, bases = dispatch_target_prefixes(
        [_change("proj.m.New", set(), {"m"}, (), ("proj.m.Child",))],
        hierarchy,
        {"proj.m.Grandparent": {"m"}, "proj.m.Child": set()},
        {},
        PROJECT,
    )
    assert {"proj.m.Grandparent.m", "proj.m.Child.m"} <= prefixes
    assert bases == {"proj.m.Child"}

    tp_prefixes, tp_bases = dispatch_target_prefixes(
        [_change("proj.m.MyDict", set(), {"get"}, (), ("dict",))],
        {"proj.m.MyDict": ["dict"]},
        {},
        {},
        PROJECT,
    )
    assert tp_prefixes == set()
    assert tp_bases == set()

    u_prefixes, _ = dispatch_target_prefixes(
        [
            _change(
                "proj.m.Child",
                {"a", "b"},
                {"a", "c"},
                ("proj.m.Base",),
                ("proj.m.Base",),
            )
        ],
        {"proj.m.Child": ["proj.m.Base"]},
        {"proj.m.Base": {"a"}, "proj.m.Child": {"a", "b"}},
        {},
        PROJECT,
    )
    assert {
        "proj.m.Base.a",
        "proj.m.Child.a",
        "proj.m.Base.b",
        "proj.m.Child.b",
        "proj.m.Base.c",
        "proj.m.Child.c",
    } <= u_prefixes

    chain = {
        "proj.m.A": ["proj.m.Root"],
        "proj.m.Mid": ["proj.m.A"],
        "proj.m.Leaf": ["proj.m.Mid"],
        "proj.m.Unrelated": [],
    }
    assert base_change_component_qns(
        [_change("proj.m.Mid", set(), set(), ("proj.m.A",), ("proj.m.B",))],
        chain,
        PROJECT,
    ) == {"proj.m.Root", "proj.m.A", "proj.m.Mid", "proj.m.Leaf", "proj.m.B"}
    assert (
        base_change_component_qns(
            [_change("proj.m.Mid", set(), {"m"}, ("proj.m.A",), ("proj.m.A",))],
            chain,
            PROJECT,
        )
        == set()
    )
    assert base_change_component_qns(
        [_change("proj.m.MyDict", set(), set(), (), ("dict",))],
        {"proj.m.MyDict": ["dict"]},
        PROJECT,
    ) == {"proj.m.MyDict"}

    methods = {
        "proj.m.Root": {"root_method"},
        "proj.m.A": {"a"},
        "proj.m.Mid": {"m1", "m2"},
        "proj.m.Leaf": {"leaf"},
        "proj.m.Unrelated": {"u"},
    }
    assert _descendant_methods("proj.m.Root", chain, methods) == {
        "a",
        "m1",
        "m2",
        "leaf",
    }
    cyclic = {"proj.m.A": ["proj.m.B"], "proj.m.B": ["proj.m.A"]}
    assert _descendant_methods(
        "proj.m.A", cyclic, {"proj.m.A": {"a"}, "proj.m.B": {"b"}}
    ) == {"b"}


def test_protocol_conformance_removal_and_inherited_method_owners() -> None:
    proto = {"proj.lib.Client": {"get", "set"}}
    hier = {"proj.lib.Client": ["typing.Protocol"]}
    methods = {
        "proj.lib.Client": {"get", "set"},
        "proj.tests.Mock": {"get", "set"},
        "proj.real.Real": {"get"},
    }
    assert (
        dispatch_target_prefixes(
            [_change("proj.real.Real", set(), {"get"})], hier, methods, proto, PROJECT
        )[0]
        == set()
    )
    full_p, _ = dispatch_target_prefixes(
        [_change("proj.real.Real", {"get"}, {"get", "set"})],
        hier,
        methods,
        proto,
        PROJECT,
    )
    assert {
        "proj.lib.Client.get",
        "proj.real.Real.get",
        "proj.tests.Mock.get",
        "proj.real.Real.set",
    } <= full_p

    # Named implementer without full set & removal naming old targets.
    named_p, _ = dispatch_target_prefixes(
        [_change("proj.real.Client", set(), {"get"})],
        {"proj.lib.ClientProtocol": ["typing.Protocol"]},
        {"proj.lib.ClientProtocol": {"get", "set"}, "proj.real.Client": {"get"}},
        {"proj.lib.ClientProtocol": {"get", "set"}},
        PROJECT,
    )
    assert "proj.real.Client.get" in named_p
    assert "proj.real.Client.set" not in named_p

    rem_p, _ = dispatch_target_prefixes(
        [_change("proj.real.Real", {"get"}, set())],
        hier,
        {"proj.lib.Client": {"get"}, "proj.real.Real": {"get"}},
        {"proj.lib.Client": {"get"}},
        PROJECT,
    )
    assert {"proj.real.Real.get", "proj.lib.Client.get"} <= rem_p

    # Inherited method owner & conformance completed through inherited method.
    inh_hier = {
        "proj.lib.Client": ["typing.Protocol"],
        "proj.lib.B": ["proj.lib.A"],
    }
    own_p, _ = dispatch_target_prefixes(
        [_change("proj.real.Real", set(), {"get", "set"})],
        inh_hier,
        {
            "proj.lib.Client": {"get", "set"},
            "proj.lib.A": {"get"},
            "proj.lib.B": {"set"},
            "proj.real.Real": {"get", "set"},
        },
        proto,
        PROJECT,
    )
    assert {"proj.lib.A.get", "proj.lib.B.set", "proj.real.Real.get"} <= own_p

    comp_p, _ = dispatch_target_prefixes(
        [_change("proj.lib.A", {"get"}, {"get", "set"})],
        inh_hier,
        {
            "proj.lib.Client": {"get", "set", "put"},
            "proj.lib.A": {"get"},
            "proj.lib.B": {"put"},
        },
        {"proj.lib.Client": {"get", "set", "put"}},
        PROJECT,
    )
    assert {"proj.lib.Client.put", "proj.lib.B.put", "proj.lib.A.get"} <= comp_p


def test_protocol_named_uniqueness_across_old_and_new_states() -> None:
    proto = {"proj.lib.ClientProtocol": {"get", "set"}}
    # Per-state uniqueness: old partial unique, new partial non-unique.
    p1, _ = dispatch_target_prefixes(
        [_change("proj.b.Client", set(), {"get"})],
        {"proj.lib.ClientProtocol": ["typing.Protocol"]},
        {"proj.lib.ClientProtocol": {"get", "set"}, "proj.a.Client": {"get"}},
        proto,
        PROJECT,
    )
    assert "proj.a.Client.get" in p1
    assert "proj.b.Client.get" not in p1

    # Root base breaks named-implementer uniqueness (plus positive control).
    p_root, _ = dispatch_target_prefixes(
        [_change("proj.real.Client", set(), {"get"})],
        {
            "proj.lib.ClientProtocol": ["typing.Protocol"],
            "proj.lib.Child": ["proj.lib.Client"],
        },
        {
            "proj.lib.ClientProtocol": {"get", "set"},
            "proj.real.Client": {"get"},
            "proj.lib.Child": {"get"},
        },
        proto,
        PROJECT,
    )
    assert "proj.real.Client.get" not in p_root

    p_ctrl, _ = dispatch_target_prefixes(
        [_change("proj.real.Client", set(), {"get"})],
        {"proj.lib.ClientProtocol": ["typing.Protocol"]},
        {"proj.lib.ClientProtocol": {"get", "set"}, "proj.real.Client": {"get"}},
        proto,
        PROJECT,
    )
    assert "proj.real.Client.get" in p_ctrl

    # Modified class with dropped old shape breaks old uniqueness.
    p_drop, _ = dispatch_target_prefixes(
        [_change("proj.a.Client", {"get"}, {"get", "set"})],
        {"proj.lib.ClientProtocol": ["typing.Protocol"]},
        {"proj.lib.ClientProtocol": {"get", "set"}, "proj.b.Client": {"get"}},
        proto,
        PROJECT,
    )
    assert "proj.b.Client.get" not in p_drop
    assert {"proj.a.Client.get", "proj.a.Client.set"} <= p_drop

    # Removed class stays out of new-state uniqueness.
    removed = ClassChange(
        "proj.lib.Removed",
        frozenset({"get", "set"}),
        frozenset(),
        (),
        (),
        present=False,
    )
    p_rem, _ = dispatch_target_prefixes(
        [removed],
        {
            "proj.lib.RemovedProtocol": ["typing.Protocol"],
            "proj.lib.Survivor": ["proj.lib.Removed"],
        },
        {
            "proj.lib.RemovedProtocol": {"get", "set"},
            "proj.lib.Removed": {"get", "set"},
            "proj.other.Removed": {"get"},
            "proj.lib.Survivor": {"get"},
        },
        {"proj.lib.RemovedProtocol": {"get", "set"}},
        PROJECT,
    )
    assert {"proj.lib.Removed.get", "proj.other.Removed.get"} <= p_rem
