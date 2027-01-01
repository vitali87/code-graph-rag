"""Java static calls, constructions, and chains resolve through `import x.*` (#4367)."""

from pathlib import Path
from unittest.mock import MagicMock

import pytest

from codebase_rag import constants as cs
from codebase_rag.tests.conftest import create_and_run_updater, get_relationships

_EXACT = cs.EdgeResolution.EXACT
_MAIN = "src/main/java"
_TEST = "src/test/java"


def _collect_edges(
    root: Path, files: dict[str, str]
) -> dict[str, dict[str, set[tuple[str, str]]]]:
    for rel, source in files.items():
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
        cs.RelationshipType.REFERENCES.value,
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


_ISSUE_REPRO_FILES = {
    "com/acme/archive/Sink.java": """package com.acme.archive;

public class Sink {
    public static String open() { return "archive"; }
    public String write() { return "archive"; }
}
""",
    "com/acme/io/Sink.java": """package com.acme.io;

public class Sink {
    public static final Sink DEFAULT = new Sink();
    public static String open() { return "io"; }
    public String write() { return "io"; }
    public Sink self() { return this; }
}
""",
    "com/acme/io/Worker.java": """package com.acme.io;

public class Worker {
    public Worker(String tag) {}
    public String run() { return "worker"; }
}
""",
    "com/acme/io/Box.java": """package com.acme.io;

public class Box<T> {
    public T get() { return null; }
}
""",
    "com/acme/io/Codec.java": """package com.acme.io;

public interface Codec {
    static String create() { return "codec"; }
}
""",
    "com/acme/io/Mode.java": """package com.acme.io;

public enum Mode {
    FAST;
    public static Mode from(String s) { return FAST; }
    public String label() { return "fast"; }
}
""",
    "com/acme/io/Outer.java": """package com.acme.io;

public class Outer {
    public static class Inner {
        public Inner() {}
        public static String ping() { return "inner"; }
        public String run() { return "inner"; }
    }
}
""",
    "com/acme/app/Use.java": """package com.acme.app;

import com.acme.io.*;
import java.util.function.Function;
import java.util.function.Supplier;

public class Use {
    static String open() { return Sink.open(); }
    static String fresh() { return new Sink().write(); }
    static String typed(Sink s) { return s.write(); }
    static String chained() { return new Sink().self().write(); }
    static String fieldChain() { return Sink.DEFAULT.write(); }
    static String ctor() { return new Worker("ok").run(); }
    static String genericBox() { return new Box<String>().get(); }
    static String localVar() {
        var s = new Sink();
        return s.write();
    }
    static String ifaceAndEnum() {
        Mode.from("a");
        return Codec.create() + Mode.FAST.label();
    }
    static String nestedViaOuter() {
        Outer.Inner.ping();
        return new Outer.Inner().run();
    }
    static void refs() {
        Supplier<String> a = Sink::open;
        Supplier<Sink> b = Sink::new;
        Function<String, Worker> c = Worker::new;
    }
    public static void main(String[] args) {
        System.out.println(open() + " " + fresh() + " " + typed(new Sink()));
    }
}
""",
    "com/acme/app/NestedWildcard.java": """package com.acme.app;

import com.acme.io.Outer.*;

public class NestedWildcard {
    static String ping() { return Inner.ping(); }
    static String fresh() { return new Inner().run(); }
}
""",
    "com/acme/app/StaticNestedWildcard.java": """package com.acme.app;

import static com.acme.io.Outer.*;

public class StaticNestedWildcard {
    static String ping() { return Inner.ping(); }
    static String fresh() { return new Inner().run(); }
}
""",
}


@pytest.fixture(scope="module")
def repro_edges(
    tmp_path_factory: pytest.TempPathFactory,
) -> dict[str, dict[str, set[tuple[str, str]]]]:
    root = tmp_path_factory.mktemp("java_wildcard") / "repro"
    return _collect_edges(root, _ISSUE_REPRO_FILES)


def test_wildcard_import_static_call_construction_and_chains(
    repro_edges: dict[str, dict[str, set[tuple[str, str]]]],
) -> None:
    calls = repro_edges[cs.RelationshipType.CALLS.value]
    inst = repro_edges[cs.RelationshipType.INSTANTIATES.value]
    refs = repro_edges[cs.RelationshipType.REFERENCES.value]

    use = "com.acme.app.Use.Use"
    sink = "com.acme.io.Sink.Sink"
    worker = "com.acme.io.Worker.Worker"
    box = "com.acme.io.Box.Box"
    outer_inner = "com.acme.io.Outer.Outer.Inner"

    assert calls.get(f"{use}.open()") == {(f"{sink}.open()", _EXACT)}
    assert calls.get(f"{use}.fresh()") == {(f"{sink}.write()", _EXACT)}
    assert calls.get(f"{use}.typed(Sink)") == {(f"{sink}.write()", _EXACT)}
    assert inst.get(f"{use}.fresh()") == {(sink, _EXACT)}
    assert inst.get(f"{use}.main(String[])") == {(sink, _EXACT)}

    assert calls.get(f"{use}.chained()") == {
        (f"{sink}.self()", _EXACT),
        (f"{sink}.write()", _EXACT),
    }
    assert calls.get(f"{use}.fieldChain()") == {(f"{sink}.write()", _EXACT)}
    assert calls.get(f"{use}.ctor()") == {
        (f"{worker}.Worker(String)", _EXACT),
        (f"{worker}.run()", _EXACT),
    }
    assert inst.get(f"{use}.ctor()") == {(worker, _EXACT)}
    assert calls.get(f"{use}.genericBox()") == {(f"{box}.get()", _EXACT)}
    assert inst.get(f"{use}.genericBox()") == {(box, _EXACT)}
    assert calls.get(f"{use}.localVar()") == {(f"{sink}.write()", _EXACT)}
    assert inst.get(f"{use}.localVar()") == {(sink, _EXACT)}
    assert calls.get(f"{use}.ifaceAndEnum()") == {
        ("com.acme.io.Mode.Mode.from(String)", _EXACT),
        ("com.acme.io.Codec.Codec.create()", _EXACT),
        ("com.acme.io.Mode.Mode.label()", _EXACT),
    }
    assert calls.get(f"{use}.nestedViaOuter()") == {
        (f"{outer_inner}.ping()", _EXACT),
        (f"{outer_inner}.Inner()", _EXACT),
        (f"{outer_inner}.run()", _EXACT),
    }
    assert inst.get(f"{use}.nestedViaOuter()") == {(outer_inner, _EXACT)}
    assert refs.get(f"{use}.refs()") == {
        (f"{sink}.open()", _EXACT),
        (f"{worker}.Worker(String)", _EXACT),
    }
    assert inst.get(f"{use}.refs()") == {(sink, _EXACT), (worker, _EXACT)}


@pytest.mark.parametrize(
    "owner",
    [
        "com.acme.app.NestedWildcard.NestedWildcard",
        "com.acme.app.StaticNestedWildcard.StaticNestedWildcard",
    ],
)
def test_on_demand_import_of_nested_type_resolves_static_and_new(
    repro_edges: dict[str, dict[str, set[tuple[str, str]]]],
    owner: str,
) -> None:
    calls = repro_edges[cs.RelationshipType.CALLS.value]
    inst = repro_edges[cs.RelationshipType.INSTANTIATES.value]
    inner = "com.acme.io.Outer.Outer.Inner"

    assert calls.get(f"{owner}.ping()") == {(f"{inner}.ping()", _EXACT)}
    assert calls.get(f"{owner}.fresh()") == {
        (f"{inner}.Inner()", _EXACT),
        (f"{inner}.run()", _EXACT),
    }
    assert inst.get(f"{owner}.fresh()") == {(inner, _EXACT)}


_PRECEDENCE_FILES = {
    f"{_MAIN}/com/acme/io/Helper.java": """package com.acme.io;

public class Helper {}
""",
    f"{_MAIN}/com/acme/io/Sink.java": """package com.acme.io;

public class Sink {
    public static String open() { return "io"; }
    public String write() { return "io"; }
}
""",
    f"{_MAIN}/com/acme/io/Date.java": """package com.acme.io;

public class Date {
    public long getTime() { return 0L; }
}
""",
    f"{_MAIN}/com/acme/archive/Sink.java": """package com.acme.archive;

public class Sink {
    public static String open() { return "archive"; }
    public String write() { return "archive"; }
}
""",
    # Same package as `com.acme.io`, but under src/test/java while src/main/java
    # already holds `com/acme/io` so the directory probe pins the prefix there.
    f"{_TEST}/com/acme/io/TestSink.java": """package com.acme.io;

public class TestSink {
    public static String open() { return "test-io"; }
    public String write() { return "test-io"; }
}
""",
    f"{_TEST}/com/acme/app/CrossRoot.java": """package com.acme.app;

import com.acme.io.*;

public class CrossRoot {
    static String open() { return TestSink.open(); }
    static String fresh() { return new TestSink().write(); }
}
""",
    # Single-type import beats type-import-on-demand (JLS 6.5.5.1).
    f"{_MAIN}/com/acme/app/SingleBeatsStar.java": """package com.acme.app;

import com.acme.archive.Sink;
import com.acme.io.*;

public class SingleBeatsStar {
    static String open() { return Sink.open(); }
    static String fresh() { return new Sink().write(); }
}
""",
    # External single-type import shadows a project class in a wildcard package.
    f"{_MAIN}/com/acme/app/ExternalSingleBeatsStar.java": """package com.acme.app;

import java.util.Date;
import com.acme.io.*;

public class ExternalSingleBeatsStar {
    static long fresh() { return new Date().getTime(); }
}
""",
    # Enclosing nested class and local class both shadow `import x.*`.
    f"{_MAIN}/com/acme/app/NestedBeatsStar.java": """package com.acme.app;

import com.acme.io.*;

public class NestedBeatsStar {
    static class Sink {
        static String open() { return "nested"; }
        String write() { return "nested"; }
    }
    static String open() { return Sink.open(); }
    static String fresh() { return new Sink().write(); }
    static void localShadow() {
        class Sink {
            Sink() {}
        }
        new Sink();
    }
}
""",
    # Same-file top-level class shadows `import x.*`.
    f"{_MAIN}/com/acme/samefile/SameFileBeatsStar.java": """package com.acme.samefile;

import com.acme.io.*;

class Sink {
    static String open() { return "same-file"; }
    String write() { return "same-file"; }
}

public class SameFileBeatsStar {
    static String open() { return Sink.open(); }
    static String fresh() { return new Sink().write(); }
}
""",
    # Same-package sibling file shadows `import x.*`.
    f"{_MAIN}/com/acme/samepkg/Sink.java": """package com.acme.samepkg;

public class Sink {
    public static String open() { return "same-pkg"; }
    public String write() { return "same-pkg"; }
}
""",
    f"{_MAIN}/com/acme/samepkg/SamePkgBeatsStar.java": """package com.acme.samepkg;

import com.acme.io.*;

public class SamePkgBeatsStar {
    static String open() { return Sink.open(); }
    static String fresh() { return new Sink().write(); }
}
""",
    # Two wildcard imports supplying `Sink` are ambiguous and must not guess.
    f"{_MAIN}/com/acme/app/Ambiguous.java": """package com.acme.app;

import com.acme.io.*;
import com.acme.archive.*;

public class Ambiguous {
    static String open() { return Sink.open(); }
    static String fresh() { return new Sink().write(); }
}
""",
}


@pytest.fixture(scope="module")
def precedence_edges(
    tmp_path_factory: pytest.TempPathFactory,
) -> dict[str, dict[str, set[tuple[str, str]]]]:
    root = tmp_path_factory.mktemp("java_wildcard_prec") / "prec"
    return _collect_edges(root, _PRECEDENCE_FILES)


def test_wildcard_import_cross_source_root(
    precedence_edges: dict[str, dict[str, set[tuple[str, str]]]],
) -> None:
    calls = precedence_edges[cs.RelationshipType.CALLS.value]
    inst = precedence_edges[cs.RelationshipType.INSTANTIATES.value]
    caller = "src.test.java.com.acme.app.CrossRoot.CrossRoot"
    target = "src.test.java.com.acme.io.TestSink.TestSink"

    assert calls.get(f"{caller}.open()") == {(f"{target}.open()", _EXACT)}
    assert calls.get(f"{caller}.fresh()") == {(f"{target}.write()", _EXACT)}
    assert inst.get(f"{caller}.fresh()") == {(target, _EXACT)}


def test_wildcard_import_precedence_and_ambiguity(
    precedence_edges: dict[str, dict[str, set[tuple[str, str]]]],
) -> None:
    calls = precedence_edges[cs.RelationshipType.CALLS.value]
    inst = precedence_edges[cs.RelationshipType.INSTANTIATES.value]
    main = "src.main.java.com.acme"

    # Single-type import beats `import com.acme.io.*`.
    single = f"{main}.app.SingleBeatsStar.SingleBeatsStar"
    archive_sink = f"{main}.archive.Sink.Sink"
    assert calls.get(f"{single}.open()") == {(f"{archive_sink}.open()", _EXACT)}
    assert calls.get(f"{single}.fresh()") == {(f"{archive_sink}.write()", _EXACT)}
    assert inst.get(f"{single}.fresh()") == {(archive_sink, _EXACT)}

    # External single-type import never falls back to `com.acme.io.Date`.
    external = f"{main}.app.ExternalSingleBeatsStar.ExternalSingleBeatsStar"
    assert calls.get(f"{external}.fresh()", set()) == set()
    assert inst.get(f"{external}.fresh()", set()) == set()

    # Nested and local declarations beat `import com.acme.io.*`.
    nested_owner = f"{main}.app.NestedBeatsStar.NestedBeatsStar"
    nested_sink = f"{nested_owner}.Sink"
    assert calls.get(f"{nested_owner}.open()") == {(f"{nested_sink}.open()", _EXACT)}
    assert calls.get(f"{nested_owner}.fresh()") == {(f"{nested_sink}.write()", _EXACT)}
    assert inst.get(f"{nested_owner}.fresh()") == {(nested_sink, _EXACT)}
    local_sink = f"{nested_owner}.localShadow.Sink"
    assert inst.get(f"{nested_owner}.localShadow()") == {(local_sink, _EXACT)}
    assert calls.get(f"{nested_owner}.localShadow()") == {
        (f"{local_sink}.Sink()", _EXACT)
    }

    # Same-file top-level class beats `import com.acme.io.*`.
    same_file_owner = f"{main}.samefile.SameFileBeatsStar.SameFileBeatsStar"
    same_file_sink = f"{main}.samefile.SameFileBeatsStar.Sink"
    assert calls.get(f"{same_file_owner}.open()") == {
        (f"{same_file_sink}.open()", _EXACT)
    }
    assert calls.get(f"{same_file_owner}.fresh()") == {
        (f"{same_file_sink}.write()", _EXACT)
    }
    assert inst.get(f"{same_file_owner}.fresh()") == {(same_file_sink, _EXACT)}

    # Same-package sibling file beats `import com.acme.io.*`.
    same_pkg_owner = f"{main}.samepkg.SamePkgBeatsStar.SamePkgBeatsStar"
    same_pkg_sink = f"{main}.samepkg.Sink.Sink"
    assert calls.get(f"{same_pkg_owner}.open()") == {
        (f"{same_pkg_sink}.open()", _EXACT)
    }
    assert calls.get(f"{same_pkg_owner}.fresh()") == {
        (f"{same_pkg_sink}.write()", _EXACT)
    }
    assert inst.get(f"{same_pkg_owner}.fresh()") == {(same_pkg_sink, _EXACT)}

    # Ambiguous wildcard imports bind neither static nor instance calls.
    ambig = f"{main}.app.Ambiguous.Ambiguous"
    assert calls.get(f"{ambig}.open()", set()) == set()
    assert calls.get(f"{ambig}.fresh()", set()) == set()
