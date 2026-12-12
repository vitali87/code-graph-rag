# A Java method reference (`Type::m`, `obj::m`, `this::m`, `super::m`,
# `Type::new`) hands a method to someone else as a value, the way a C# method
# group or a Python callback argument does. It produced no edge at all, so a
# method used only through one (a collector's accumulator, a stream stage, a
# comparator) looked unreachable and `cgr dead-code` reported it (issue #2546).
# It is recorded as REFERENCES, the relationship every other language uses for
# a function passed as a value; `Type::new` also INSTANTIATES the type.
from __future__ import annotations

from pathlib import Path

from codebase_rag import constants as cs
from codebase_rag.tests.conftest import create_and_run_updater
from codebase_rag.types_defs import PropertyDict
from evals.dead_code import cgr_dead_code, default_dead_code_config

_JOINER = (
    "import java.util.List;\n"
    "import java.util.function.Function;\n"
    "import java.util.stream.Collector;\n"
    "import java.util.stream.Collectors;\n"
    "\n"
    "public final class Joiner {\n"
    "  static final class Acc {\n"
    "    private final StringBuilder sb = new StringBuilder();\n"
    "    Acc add(String s) { sb.append(s); return this; }\n"
    "    Acc merge(Acc o) { sb.append(o.sb); return this; }\n"
    "    String finish() { return sb.toString(); }\n"
    "  }\n"
    "\n"
    "  static String upper(String s) { return s.toUpperCase(); }\n"
    "\n"
    "  private static void unused() { }\n"
    "\n"
    "  public static Collector<String, Acc, String> joining() {\n"
    "    return Collector.of(Acc::new, Acc::add, Acc::merge, Acc::finish);\n"
    "  }\n"
    "\n"
    "  public static List<String> shout(List<String> xs) {\n"
    "    Function<String, String> f = Joiner::upper;\n"
    "    return xs.stream().map(f).collect(Collectors.toList());\n"
    "  }\n"
    "}\n"
)


def _write(root: Path, files: dict[str, str]) -> Path:
    pkg = root / "com" / "acme"
    pkg.mkdir(parents=True, exist_ok=True)
    for name, body in files.items():
        (pkg / name).write_text(f"package com.acme;\n\n{body}", encoding="utf-8")
    return root


def _index(
    temp_repo: Path, mock_ingestor, files: dict[str, str]
) -> list[tuple[str, str, str, PropertyDict]]:
    _write(temp_repo, files)
    create_and_run_updater(temp_repo, mock_ingestor, skip_if_missing="java")
    edges: list[tuple[str, str, str, PropertyDict]] = []
    for c in mock_ingestor.ensure_relationship_batch.call_args_list:
        props = (
            c.kwargs.get("properties") or (c.args[3] if len(c.args) > 3 else {}) or {}
        )
        edges.append((str(c.args[1]), str(c.args[0][2]), str(c.args[2][2]), props))
    return edges


def _targets(
    edges: list[tuple[str, str, str, PropertyDict]], rel: str, caller_suffix: str
) -> dict[str, str]:
    # target qn -> resolution label, for one relationship out of one caller.
    return {
        dst: str(props.get(cs.KEY_RESOLUTION))
        for rel_type, src, dst, props in edges
        if rel_type == rel and src.endswith(caller_suffix)
    }


def _ends(targets: dict[str, str], suffix: str) -> list[str]:
    return [t for t in targets if t.endswith(suffix)]


def _all_outgoing(
    edges: list[tuple[str, str, str, PropertyDict]], caller_suffix: str
) -> set[tuple[str, str]]:
    call_rels = {
        cs.RelationshipType.CALLS,
        cs.RelationshipType.REFERENCES,
        cs.RelationshipType.INSTANTIATES,
    }
    return {
        (rel_type, dst)
        for rel_type, src, dst, _ in edges
        if rel_type in call_rels and src.endswith(caller_suffix)
    }


# --- the forms of a method reference ---------------------------------------------


def test_method_reference_forms_static_unbound_bound_this_super_and_expressions(
    temp_repo: Path, mock_ingestor
) -> None:
    edges = _index(
        temp_repo,
        mock_ingestor,
        {
            "Joiner.java": _JOINER,
            "Sink.java": "public class Sink {\n  void accept(String s) { }\n}\n",
            "User.java": (
                "import java.util.List;\n"
                "public class User {\n"
                "  private final Sink field = new Sink();\n"
                "  void viaParam(List<String> xs, Sink sink) { xs.forEach(sink::accept); }\n"
                "  void viaLocal(List<String> xs) {\n"
                "    Sink local = new Sink();\n"
                "    xs.forEach(local::accept);\n"
                "  }\n"
                "  void viaField(List<String> xs) { xs.forEach(this.field::accept); }\n"
                "}\n"
            ),
            "Base.java": "public class Base {\n  String fmt(String s) { return s; }\n}\n",
            "Child.java": (
                "import java.util.List;\n"
                "public class Child extends Base {\n"
                '  String fmt(String s) { return s + "!"; }\n'
                "  void mine(List<String> xs) { xs.stream().map(this::fmt); }\n"
                "  void parent(List<String> xs) { xs.stream().map(super::fmt); }\n"
                "}\n"
            ),
            "Svc.java": (
                "import java.util.List;\n"
                "public class Svc {\n"
                "  static Svc make() { return new Svc(); }\n"
                "  static int helper(String s) { return 1; }\n"
                "  int inst(String s) { return 2; }\n"
                "  void chained(List<String> xs) { xs.stream().map(make()::inst); }\n"
                "  void created(List<String> xs) { xs.stream().map(new Svc()::inst); }\n"
                "  void cast(Object o, List<String> xs) { xs.stream().map(((Svc) o)::inst); }\n"
                "  void typeArgs(List<String> xs) { xs.stream().map(Svc::<String>helper); }\n"
                "}\n"
            ),
        },
    )
    # Static reference emits REFERENCES (exact), not CALLS.
    shout_refs = _targets(edges, "REFERENCES", ".Joiner.shout(List<String>)")
    assert _ends(shout_refs, ".Joiner.upper(String)"), shout_refs
    assert (
        shout_refs[_ends(shout_refs, ".Joiner.upper(String)")[0]]
        == cs.EdgeResolution.EXACT
    )
    assert not _ends(
        _targets(edges, "CALLS", ".Joiner.shout(List<String>)"), ".upper(String)"
    )

    # Unbound receiver references instance methods.
    join_refs = _targets(edges, "REFERENCES", ".Joiner.joining()")
    for member in (".Acc.add(String)", ".Acc.merge(Acc)", ".Acc.finish()"):
        assert _ends(join_refs, member), (member, join_refs)

    # Bound receivers (param, local, field).
    for caller in (
        ".User.viaParam(List<String>,Sink)",
        ".User.viaLocal(List<String>)",
        ".User.viaField(List<String>)",
    ):
        assert _ends(_targets(edges, "REFERENCES", caller), ".Sink.accept(String)"), (
            caller
        )

    # this:: vs super::.
    mine = _targets(edges, "REFERENCES", ".Child.mine(List<String>)")
    assert _ends(mine, ".Child.fmt(String)")
    assert not _ends(mine, ".Base.fmt(String)")
    parent = _targets(edges, "REFERENCES", ".Child.parent(List<String>)")
    assert _ends(parent, ".Base.fmt(String)")
    assert not _ends(parent, ".Child.fmt(String)")

    # Expression receivers (chained, new, cast, explicit type args).
    for caller, target in (
        (".Svc.chained(List<String>)", ".Svc.inst(String)"),
        (".Svc.created(List<String>)", ".Svc.inst(String)"),
        (".Svc.cast(Object,List<String>)", ".Svc.inst(String)"),
        (".Svc.typeArgs(List<String>)", ".Svc.helper(String)"),
    ):
        assert _ends(_targets(edges, "REFERENCES", caller), target), (caller, edges)


def test_constructor_references_overloaded_generic_nested_and_array(
    temp_repo: Path, mock_ingestor
) -> None:
    edges = _index(
        temp_repo,
        mock_ingestor,
        {
            "Box.java": "public class Box {\n  Box() { }\n  Box(int n) { }\n}\n",
            "Outer.java": (
                "public class Outer {\n"
                "  static class Inner { Inner() { } }\n"
                "  static class Cell<T> { Cell() { } }\n"
                "}\n"
            ),
            "User.java": (
                "import java.util.function.IntFunction;\n"
                "import java.util.function.Supplier;\n"
                "public class User {\n"
                "  Supplier<Box> make() { return Box::new; }\n"
                "  Supplier<Outer.Inner> nested() { return Outer.Inner::new; }\n"
                "  Supplier<Outer.Cell<String>> generic() { return Outer.Cell<String>::new; }\n"
                "  Object primArr() { IntFunction<Object> f = int[]::new; return f; }\n"
                "  Object refArr() { IntFunction<Object> f = Box[]::new; return f; }\n"
                "}\n"
            ),
        },
    )
    assert _ends(_targets(edges, "INSTANTIATES", ".User.make()"), ".Box")
    make_refs = _targets(edges, "REFERENCES", ".User.make()")
    ctors = {
        t: r for t, r in make_refs.items() if t.rsplit(".", 1)[-1].startswith("Box(")
    }
    assert {t.rsplit(".", 1)[-1] for t in ctors} == {"Box()", "Box(int)"}, make_refs
    assert set(ctors.values()) == {cs.EdgeResolution.OVERLOAD}, ctors
    assert not _targets(edges, "CALLS", ".User.make()")

    assert _ends(_targets(edges, "INSTANTIATES", ".User.nested()"), ".Outer.Inner")
    assert _ends(
        _targets(edges, "REFERENCES", ".User.nested()"), ".Outer.Inner.Inner()"
    )
    assert _ends(_targets(edges, "INSTANTIATES", ".User.generic()"), ".Outer.Cell")
    assert _ends(_targets(edges, "REFERENCES", ".User.generic()"), ".Outer.Cell.Cell()")

    # Array constructor references emit no edges.
    assert not _all_outgoing(edges, ".User.primArr()")
    assert not _all_outgoing(edges, ".User.refArr()")


def test_method_reference_scope_ownership_and_field_initializers(
    temp_repo: Path, mock_ingestor
) -> None:
    edges = _index(
        temp_repo,
        mock_ingestor,
        {
            "Own.java": (
                "import java.util.List;\n"
                "import java.util.function.Function;\n"
                "public class Own {\n"
                "  static final Function<String, String> F = Own::trim;\n"
                "  static String trim(String s) { return s.trim(); }\n"
                "  static int a(String s) { return 1; }\n"
                "  static int b(String s) { return 2; }\n"
                "  void lambda(List<String> xs) { xs.forEach(x -> xs.stream().map(Own::a)); }\n"
                "  Runnable anon() {\n"
                "    return new Runnable() {\n"
                "      public void run() { Function<String, Integer> f = Own::b; }\n"
                "    };\n"
                "  }\n"
                "}\n"
            ),
        },
    )
    assert _ends(
        _targets(edges, "REFERENCES", ".Own.lambda(List<String>)"), ".a(String)"
    )
    assert _ends(_targets(edges, "REFERENCES", ".Own.anon.run"), ".Own.b(String)")
    assert not _ends(_targets(edges, "REFERENCES", ".Own.anon()"), ".Own.b(String)")
    assert {
        dst
        for rel, _, dst, _ in edges
        if rel == cs.RelationshipType.REFERENCES and dst.endswith(".trim(String)")
    }


def test_overloaded_and_inherited_method_references(
    temp_repo: Path, mock_ingestor
) -> None:
    edges = _index(
        temp_repo,
        mock_ingestor,
        {
            "Fmt.java": (
                "public class Fmt {\n"
                '  static String of(int n) { return ""; }\n'
                "  static String of(String s) { return s; }\n"
                "}\n"
            ),
            "Root.java": 'public class Root {\n  String of(long n) { return ""; }\n}\n',
            "Base.java": (
                "public class Base extends Root {\n"
                '  String of(int n) { return ""; }\n'
                "  String of(String s) { return s; }\n"
                "}\n"
            ),
            "Leaf.java": (
                "public class Leaf extends Base {\n"
                '  @Override String of(int n) { return "leaf"; }\n'
                "}\n"
            ),
            "User.java": (
                "import java.util.function.BiFunction;\n"
                "import java.util.function.Function;\n"
                "public class User {\n"
                "  Function<String, String> pickFmt() { return Fmt::of; }\n"
                "  BiFunction<Leaf, String, String> pickLeaf() { return Leaf::of; }\n"
                "}\n"
            ),
        },
    )
    fmt_refs = _targets(edges, "REFERENCES", ".User.pickFmt()")
    fmt_overloads = {t: r for t, r in fmt_refs.items() if ".Fmt.of(" in t}
    assert {t.rsplit(".", 1)[-1] for t in fmt_overloads} == {"of(int)", "of(String)"}
    assert set(fmt_overloads.values()) == {cs.EdgeResolution.OVERLOAD}

    leaf_refs = _targets(edges, "REFERENCES", ".User.pickLeaf()")
    leaf_overloads = {
        t.rsplit(".", 2)[-2] + "." + t.rsplit(".", 1)[-1] for t in leaf_refs
    }
    assert leaf_overloads == {"Leaf.of(int)", "Base.of(String)", "Root.of(long)"}, (
        leaf_refs
    )
    assert set(leaf_refs.values()) == {cs.EdgeResolution.OVERLOAD}


def test_method_reference_liveness_and_negatives(
    temp_repo: Path, mock_ingestor
) -> None:
    # Dead-code liveness: methods used only through references stay live; unused is dead.
    dead_root = _write(temp_repo / "jref_dead", {"Joiner.java": _JOINER})
    dead = cgr_dead_code(dead_root, "jref_dead", default_dead_code_config(False, False))
    for member in (
        ".Acc.add(String)",
        ".Acc.merge(Acc)",
        ".Acc.finish()",
        ".Joiner.upper(String)",
    ):
        assert not [d for d in dead if d.endswith(member)], (member, sorted(dead))
    assert [d for d in dead if d.endswith(".Joiner.unused()")], sorted(dead)

    # Negatives: JDK refs stay external, lambdas keep CALLS, field access is not a ref,
    # and unrelated same-named methods are not bound.
    edges = _index(
        temp_repo / "jref_neg",
        mock_ingestor,
        {
            "Printer.java": (
                "public class Printer {\n"
                "  void println(String s) { }\n"
                '  static String valueOf(Object o) { return ""; }\n'
                "  void accept(String s) { }\n"
                "}\n"
            ),
            "Holder.java": "public class Holder {\n  int b;\n  int b() { return 1; }\n}\n",
            "Acc.java": "public class Acc {\n  Acc add(String s) { return this; }\n}\n",
            "Other.java": "public class Other {\n  Other add(String s) { return this; }\n}\n",
            "User.java": (
                "import java.util.List;\n"
                "import java.util.function.BiFunction;\n"
                "import java.util.function.Consumer;\n"
                "public class User {\n"
                "  static String foo(String s) { return s; }\n"
                "  void jdk(List<String> xs, Consumer<String> c) {\n"
                "    xs.forEach(System.out::println);\n"
                "    xs.stream().map(String::valueOf);\n"
                "    xs.forEach(c::accept);\n"
                "  }\n"
                "  void lambda(List<String> xs) { xs.stream().map(x -> foo(x)); }\n"
                "  int readField(Holder a) { return a.b; }\n"
                "  BiFunction<Acc, String, Acc> pickAcc() { return Acc::add; }\n"
                "}\n"
            ),
        },
    )
    jdk_out = _all_outgoing(edges, ".User.jdk(List<String>,Consumer<String>)")
    assert not [dst for _, dst in jdk_out if ".Printer." in dst], jdk_out
    assert _ends(_targets(edges, "CALLS", ".User.lambda(List<String>)"), ".foo(String)")
    assert not _ends(
        _targets(edges, "REFERENCES", ".User.lambda(List<String>)"), ".foo(String)"
    )
    assert not _all_outgoing(edges, ".User.readField(Holder)")
    acc_refs = _targets(edges, "REFERENCES", ".User.pickAcc()")
    assert _ends(acc_refs, ".Acc.add(String)")
    assert not _ends(acc_refs, ".Other.add(String)")
