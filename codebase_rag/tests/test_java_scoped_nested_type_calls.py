"""Java static calls and `new X()` receivers check enclosing types first (#4401)."""

from unittest.mock import MagicMock

import pytest

from codebase_rag import constants as cs
from codebase_rag.tests.conftest import create_and_run_updater, get_relationships

_EXACT = cs.EdgeResolution.EXACT

_FILES = {
    "m/Item.java": """package m;

public class Item {
    public static String of() { return "imported"; }
    public String name() { return "imported"; }
}
""",
    "m/Builder.java": """package m;

public class Builder {
    public static String of() { return "imported"; }
    public String build() { return "imported"; }
}
""",
    "m/Secret.java": """package m;

public class Secret {
    public static String of() { return "imported-secret"; }
    public String reveal() { return "imported-secret"; }
}
""",
    "m/Other.java": """package m;

public class Other {
    public String of() { return "other"; }
}
""",
    "u/Base.java": """package u;

public class Base {
    public static class Builder {
        public static String of() { return "inherited"; }
        public String build() { return "inherited"; }
    }

    private static class Secret {
        static String of() { return "private-secret"; }
        String reveal() { return "private-secret"; }
    }
}
""",
    "u/Use.java": """package u;

import m.Builder;
import m.Item;
import m.Other;
import m.Secret;

class Req {
    static class Builder {
        static String of() { return "req"; }
        String build() { return "req"; }
    }

    static String fresh() { return new Builder().build(); }
    static String made() { return Builder.of(); }
    static String typed(Builder b) { return b.build(); }
}

class Res {
    static class Builder {
        static String of() { return "res"; }
        String build() { return "res"; }
    }

    static String fresh() { return new Builder().build(); }
    static String made() { return Builder.of(); }
}

class Sub extends Base {
    static String freshInherited() { return new Builder().build(); }
    static String madeInherited() { return Builder.of(); }
    static String freshPrivateBase() { return new Secret().reveal(); }
    static String madePrivateBase() { return Secret.of(); }
}

public class Use {
    static class Item {
        static String of() { return "item"; }
        String name() { return "item"; }
    }

    static class Outer {
        static class Inner {
            static String of() { return "nested-outer-inner"; }
            String go() { return "nested-outer-inner"; }
        }
    }

    static String fresh() { return new Item().name(); }
    static String made() { return Item.of(); }
    static String nestedChain() {
        Outer.Inner.of();
        return new Outer.Inner().go();
    }
    static String paramShadowsType(Other Item) { return Item.of(); }
    static String localClassWins() {
        class Item {
            String name() { return "local"; }
        }
        return new Item().name();
    }
}
""",
}


@pytest.fixture(scope="module")
def edges(
    tmp_path_factory: pytest.TempPathFactory,
) -> dict[str, dict[str, set[tuple[str, str]]]]:
    root = tmp_path_factory.mktemp("java_scoped_nested") / "scoped"
    for rel, source in _FILES.items():
        dest = root / rel
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_text(source, encoding="utf-8")
    graph = MagicMock()
    create_and_run_updater(root, graph, skip_if_missing="java")
    prefix = f"{root.name}."
    by_kind: dict[str, dict[str, set[tuple[str, str]]]] = {}
    for kind in (
        cs.RelationshipType.CALLS.value,
        cs.RelationshipType.INSTANTIATES.value,
    ):
        bucket = by_kind.setdefault(kind, {})
        for edge in get_relationships(graph, kind):
            props = (
                edge.kwargs.get("properties")
                or (edge.args[3] if len(edge.args) > 3 else {})
                or {}
            )
            caller = str(edge.args[0][2]).removeprefix(prefix)
            callee = str(edge.args[2][2]).removeprefix(prefix)
            bucket.setdefault(caller, set()).add(
                (callee, str(props.get(cs.KEY_RESOLUTION)))
            )
    return by_kind


def test_enclosing_nested_types_disambiguate_and_shadow_imports(
    edges: dict[str, dict[str, set[tuple[str, str]]]],
) -> None:
    calls = edges[cs.RelationshipType.CALLS.value]
    inst = edges[cs.RelationshipType.INSTANTIATES.value]

    # Two sibling classes with same-named nested `Builder` each bind their own.
    assert calls.get("u.Use.Req.fresh()") == {("u.Use.Req.Builder.build()", _EXACT)}
    assert calls.get("u.Use.Req.made()") == {("u.Use.Req.Builder.of()", _EXACT)}
    assert calls.get("u.Use.Req.typed(Builder)") == {
        ("u.Use.Req.Builder.build()", _EXACT)
    }
    assert inst.get("u.Use.Req.fresh()") == {("u.Use.Req.Builder", _EXACT)}

    assert calls.get("u.Use.Res.fresh()") == {("u.Use.Res.Builder.build()", _EXACT)}
    assert calls.get("u.Use.Res.made()") == {("u.Use.Res.Builder.of()", _EXACT)}
    assert inst.get("u.Use.Res.fresh()") == {("u.Use.Res.Builder", _EXACT)}

    # Enclosing nested `Item` shadows `import m.Item;`.
    assert calls.get("u.Use.Use.fresh()") == {("u.Use.Use.Item.name()", _EXACT)}
    assert calls.get("u.Use.Use.made()") == {("u.Use.Use.Item.of()", _EXACT)}
    assert inst.get("u.Use.Use.fresh()") == {("u.Use.Use.Item", _EXACT)}

    # Qualified nested type under an enclosing nested class.
    assert calls.get("u.Use.Use.nestedChain()") == {
        ("u.Use.Use.Outer.Inner.of()", _EXACT),
        ("u.Use.Use.Outer.Inner.go()", _EXACT),
    }
    assert inst.get("u.Use.Use.nestedChain()") == {("u.Use.Use.Outer.Inner", _EXACT)}

    # Method-local class shadows both enclosing nested class and import.
    assert calls.get("u.Use.Use.localClassWins()") == {
        ("u.Use.Use.localClassWins.Item.name()", _EXACT)
    }
    assert inst.get("u.Use.Use.localClassWins()") == {
        ("u.Use.Use.localClassWins.Item", _EXACT)
    }

    # Parameter/variable expression name still beats same-named nested type (JLS 6.5.2).
    assert calls.get("u.Use.Use.paramShadowsType(Other)") == {
        ("m.Other.Other.of()", _EXACT)
    }


def test_inherited_nested_type_shadows_import_unless_private(
    edges: dict[str, dict[str, set[tuple[str, str]]]],
) -> None:
    calls = edges[cs.RelationshipType.CALLS.value]
    inst = edges[cs.RelationshipType.INSTANTIATES.value]

    # Public inherited `Base.Builder` shadows `import m.Builder;`.
    assert calls.get("u.Use.Sub.freshInherited()") == {
        ("u.Base.Base.Builder.build()", _EXACT)
    }
    assert calls.get("u.Use.Sub.madeInherited()") == {
        ("u.Base.Base.Builder.of()", _EXACT)
    }
    assert inst.get("u.Use.Sub.freshInherited()") == {("u.Base.Base.Builder", _EXACT)}

    # Private `Base.Secret` is not inherited (JLS 8.5), so `import m.Secret;` wins.
    assert calls.get("u.Use.Sub.freshPrivateBase()") == {
        ("m.Secret.Secret.reveal()", _EXACT)
    }
    assert calls.get("u.Use.Sub.madePrivateBase()") == {
        ("m.Secret.Secret.of()", _EXACT)
    }
    assert inst.get("u.Use.Sub.freshPrivateBase()") == {("m.Secret.Secret", _EXACT)}
