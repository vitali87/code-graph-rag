"""Issue #2937: an anonymous or local class's method sees the enclosing
method's parameters and locals.

A method declared in an anonymous class body (the pre-lambda closure:
adapters, listeners, comparators) calls what it captures from the method
that creates it, `codec.encode(in)` with `codec` a parameter of that method.
Its type map held only its own scope, so the receiver was untyped and the
call bound nothing, while the same call from a lambda bound exactly (gson:
28 sites).
"""

from __future__ import annotations

import sys
from collections import defaultdict
from pathlib import Path
from unittest.mock import MagicMock

import pytest
from tree_sitter import Node

from codebase_rag import constants as cs
from codebase_rag.ast_cache import BoundedASTCache
from codebase_rag.function_registry import FunctionRegistryTrie
from codebase_rag.parser_loader import load_parsers
from codebase_rag.parsers.import_processor import ImportProcessor
from codebase_rag.parsers.type_inference import TypeInferenceEngine
from codebase_rag.tests.test_rename_op import RecordedGraph, _index, _write

CODEC = """\
package com.acme;

public class Codec {
  public String encode(String s) {
    return s;
  }
}
"""

HANDLER = """\
package com.acme;

public interface Handler {
  String handle(String in);
}
"""

FACTORY = """\
package com.acme;

public class Factory {
  private Codec field = new Codec();

  static Handler fromParam(final Codec codec) {
    return new Handler() {
      @Override
      public String handle(String in) {
        return codec.encode(in);
      }
    };
  }

  static Handler fromLocal() {
    final Codec local = new Codec();
    return new Handler() {
      @Override
      public String handle(String in) {
        return local.encode(in);
      }
    };
  }

  static Handler nested(final Codec codec) {
    return new Handler() {
      @Override
      public String handle(String in) {
        Handler inner = new Handler() {
          @Override
          public String handle(String again) {
            return codec.encode(again);
          }
        };
        return inner.handle(in);
      }
    };
  }

  static Handler localClass(final Codec codec) {
    class Local implements Handler {
      @Override
      public String handle(String in) {
        return codec.encode(in);
      }
    }
    return new Local();
  }

  static Handler shadowed(final Codec codec) {
    return new Handler() {
      @Override
      public String handle(String codec) {
        return codec.trim();
      }
    };
  }

  static Handler lambdaFromParam(Codec codec) {
    return in -> codec.encode(in);
  }

  String direct(Codec codec) {
    return codec.encode("x");
  }
}
"""

OTHER = """\
package com.acme;

public class Other {
  public String encode(String s) {
    return s;
  }
}
"""

# Bot review on PR #2991: only what is in scope where the class is created is
# captured, and the method's own locals infer through the captures.
SCOPED = """\
package com.acme;

public class Scoped {
  static Handler sibling() {
    Handler first;
    {
      final Codec codec = new Codec();
      first = new Handler() {
        @Override
        public String handle(String in) {
          return codec.encode(in); // sibling-handler
        }
      };
    }
    {
      final Other codec = new Other();
      codec.encode("y");
    }
    return first;
  }

  static Handler alias(final Codec codec) {
    return new Handler() {
      @Override
      public String handle(String in) {
        var copy = codec;
        return copy.encode(in); // alias-call
      }
    };
  }

  static Handler localField(final Codec codec) {
    class Local implements Handler {
      private final Other codec = new Other();

      @Override
      public String handle(String in) {
        return codec.encode(in); // local-class-field
      }
    }
    return new Local();
  }

  static Handler anonymousField(final Codec codec) {
    return new Handler() {
      private final Other codec = new Other();

      @Override
      public String handle(String in) {
        return codec.encode(in); // anonymous-field
      }
    };
  }
}
"""

# Bot review on PR #2991: the nearest binding of a name wins. A lambda's
# parameter between the method and the class hides the field of that name,
# and a field the class inherits hides a captured local.
BASE = """\
package com.acme;

public class Base {
  protected Other codec = new Other();
}
"""

# Bot review on PR #2991: a private field is not inherited, so it hides no
# captured local in a subclass.
PRIVATE_BASE = """\
package com.acme;

public class PrivateBase {
  private Other codec = new Other();
}
"""

# Bot review on PR #2991: a package-private field is inherited only within
# its package, so in another package it hides no captured local either.
PKG_BASE = """\
package com.acme.other;

import com.acme.Other;

public class PkgBase {
  Other codec = new Other();
}
"""

PKG_SAME_BASE = """\
package com.acme;

public class PkgSameBase {
  Other codec = new Other();
}
"""

NEAREST = """\
package com.acme;

import com.acme.other.PkgBase;
import java.util.function.Function;

public class Nearest {
  private Codec codec = new Codec();

  Function<Other, Handler> typedLambda() {
    return (Other codec) -> {
      class Local implements Handler {
        @Override
        public String handle(String in) {
          return codec.encode(in); // lambda-parameter
        }
      }
      return new Local();
    };
  }

  static Base inherited(final Codec codec) {
    class Local extends Base {
      String run(String in) {
        return codec.encode(in); // inherited-field
      }
    }
    return new Local();
  }

  Handler caught() {
    try {
      return null;
    } catch (Other codec) {
      class Local implements Handler {
        @Override
        public String handle(String in) {
          return codec.encode(in); // catch-parameter
        }
      }
      return new Local();
    }
  }

  Handler withResource() {
    try (Other codec = new Other()) {
      return new Handler() {
        @Override
        public String handle(String in) {
          return codec.encode(in); // resource-variable
        }
      };
    }
  }

  Handler afterResource() {
    try (Other codec = new Other()) {
      return null;
    } finally {
      new Handler() {
        @Override
        public String handle(String in) {
          return codec.encode(in); // resource-out-of-scope
        }
      };
    }
  }

  static PrivateBase privateInherited(final Codec codec) {
    return new PrivateBase() {
      String run(String in) {
        return codec.encode(in); // private-field
      }
    };
  }

  static PkgBase otherPackage(final Codec codec) {
    return new PkgBase() {
      String run(String in) {
        return codec.encode(in); // other-package-field
      }
    };
  }

  static PkgSameBase samePackage(final Codec codec) {
    return new PkgSameBase() {
      String run(String in) {
        return codec.encode(in); // same-package-field
      }
    };
  }

  static Base anonymousInherited(final Codec codec) {
    return new Base() {
      String run(String in) {
        return codec.encode(in); // anonymous-inherited-field
      }
    };
  }

  java.util.List<Other> sources(Handler h) {
    return java.util.List.of();
  }

  // Greptile, PR #2991: the loop variable is in scope in the body only, so
  // a class created in the iterable reads the field.
  void loopSource() {
    for (Other codec : sources(new Handler() {
      @Override
      public String handle(String in) {
        return codec.encode(in); // loop-iterable
      }
    })) {
      codec.encode("x");
    }
  }

  // Greptile, PR #2991: a local in the lambda reads its parameter, and
  // `this` in a local class is that class's instance.
  Function<Other, Handler> lambdaAlias() {
    return (Other codec) -> {
      var copy = codec;
      class Local implements Handler {
        @Override
        public String handle(String in) {
          return copy.encode(in); // lambda-alias
        }
      }
      return new Local();
    };
  }

  Base inheritedThis() {
    class Local extends Base {
      String run(String in) {
        return this.codec.encode(in); // inherited-this-field
      }
    }
    return new Local();
  }
}
"""

# Bot review on PR #2991: a test source tree holds the same package as the
# main tree, so the package a file declares, not its folder, decides whether
# a package-private field is inherited.
SPLIT_TREE = """\
package com.acme;

import com.acme.PkgSameBase;

public class SplitTree {
  static PkgSameBase sameDeclaredPackage(final Codec codec) {
    return new PkgSameBase() {
      String run(String in) {
        return codec.encode(in); // test-tree-same-package
      }
    };
  }
}
"""

PREFIX = "src.main.java.com.acme"
TEST_PREFIX = "src.test.java.com.acme"
OTHER_ENCODE = "Other.Other.encode(String)"


def _scoped_line(marker: str, source: str = SCOPED) -> int:
    return next(
        number
        for number, text in enumerate(source.splitlines(), start=1)
        if marker in text
    )


ENCODE = "Codec.Codec.encode(String)"


@pytest.fixture(scope="module")
def graph(tmp_path_factory: pytest.TempPathFactory) -> RecordedGraph:
    root = tmp_path_factory.mktemp("jcapture") / "jcapture"
    base = PREFIX.replace(".", "/")
    _write(root, f"{base}/Codec.java", CODEC)
    _write(root, f"{base}/Handler.java", HANDLER)
    _write(root, f"{base}/Factory.java", FACTORY)
    _write(root, f"{base}/Other.java", OTHER)
    _write(root, f"{base}/Scoped.java", SCOPED)
    _write(root, f"{base}/Base.java", BASE)
    _write(root, f"{base}/PrivateBase.java", PRIVATE_BASE)
    _write(root, f"{base}/other/PkgBase.java", PKG_BASE)
    _write(root, f"{base}/PkgSameBase.java", PKG_SAME_BASE)
    _write(root, f"{base}/Nearest.java", NEAREST)
    _write(root, f"{TEST_PREFIX.replace('.', '/')}/SplitTree.java", SPLIT_TREE)
    return _index(root, MagicMock())


def _callers_of_encode(
    graph: RecordedGraph,
    target: str = ENCODE,
    source: str = "Factory",
    source_root: str = PREFIX,
) -> dict[int, str]:
    prefix = f"{graph.project}.{PREFIX}."
    return {
        int(props["line"]): str(props.get("resolution"))
        for src, rel, dst, props in graph.edges
        if rel == "CALLS"
        and dst == f"{prefix}{target}"
        and src.startswith(f"{graph.project}.{source_root}.{source}.")
        and props.get("line")
    }


def test_captured_variables_and_aliases_type_receivers(graph: RecordedGraph) -> None:
    # Captured parameter, local, two anonymous levels, local class, lambda, direct.
    factory_callers = _callers_of_encode(graph)
    for line in (10, 20, 32, 44, 60, 64):
        assert factory_callers.get(line) == "exact", line
    # Local assigned from a capture is typed; sibling block local is not captured.
    scoped_callers = _callers_of_encode(graph, source="Scoped")
    sibling_line = _scoped_line("sibling-handler")
    assert scoped_callers.get(sibling_line) == "exact"
    assert sibling_line not in _callers_of_encode(graph, OTHER_ENCODE, "Scoped")
    assert scoped_callers.get(_scoped_line("alias-call")) == "exact"


def test_fields_parameters_and_nearest_bindings_shadow_captures(
    graph: RecordedGraph,
) -> None:
    # Local class field, anonymous class field, and inner parameter shadow capture.
    local_field_line = _scoped_line("local-class-field")
    assert _callers_of_encode(graph, OTHER_ENCODE, "Scoped").get(local_field_line) == (
        "exact"
    )
    assert local_field_line not in _callers_of_encode(graph, source="Scoped")
    assert _scoped_line("anonymous-field") not in _callers_of_encode(
        graph, source="Scoped"
    )
    assert 54 not in _callers_of_encode(graph)

    # Nearest binding wins across lambda param, inherited fields, catch, resource, alias.
    nearest_other = _callers_of_encode(graph, OTHER_ENCODE, "Nearest")
    nearest_codec = _callers_of_encode(graph, source="Nearest")
    for marker in (
        "lambda-parameter",
        "inherited-field",
        "anonymous-inherited-field",
        "catch-parameter",
        "resource-variable",
        "lambda-alias",
    ):
        line = _scoped_line(marker, NEAREST)
        assert nearest_other.get(line) == "exact", marker
        assert line not in nearest_codec, marker

    # Enclosing instance's field does not type local class's `this`.
    assert _scoped_line("inherited-this-field", NEAREST) not in nearest_codec


def test_superclass_field_visibility_controls_capture_shadowing(
    graph: RecordedGraph,
) -> None:
    nearest_codec = _callers_of_encode(graph, source="Nearest")
    nearest_other = _callers_of_encode(graph, OTHER_ENCODE, "Nearest")

    # Private and other-package package-private superclass fields do not hide capture.
    for marker in ("private-field", "other-package-field"):
        line = _scoped_line(marker, NEAREST)
        assert nearest_codec.get(line) == "exact", marker
        assert line not in nearest_other, marker

    # Same-package (and split src/main + src/test same package) hides capture.
    same_pkg_line = _scoped_line("same-package-field", NEAREST)
    assert nearest_other.get(same_pkg_line) == "exact"
    assert same_pkg_line not in nearest_codec

    split_line = _scoped_line("test-tree-same-package", SPLIT_TREE)
    assert (
        _callers_of_encode(graph, OTHER_ENCODE, "SplitTree", TEST_PREFIX).get(
            split_line
        )
        == "exact"
    )
    assert split_line not in _callers_of_encode(
        graph, source="SplitTree", source_root=TEST_PREFIX
    )


def test_out_of_scope_loop_and_resource_variables_are_not_captured(
    graph: RecordedGraph,
) -> None:
    nearest_codec = _callers_of_encode(graph, source="Nearest")
    nearest_other = _callers_of_encode(graph, OTHER_ENCODE, "Nearest")
    for marker in ("loop-iterable", "resource-out-of-scope"):
        line = _scoped_line(marker, NEAREST)
        assert nearest_codec.get(line) == "exact", marker
        assert line not in nearest_other, marker


def _setup_source(statements: int) -> str:
    """A method that creates one handler amid blocks of `statements` lines."""
    filler = "\n".join(f"      Codec own{i} = make({i});" for i in range(statements))
    return f"""\
class Setup {{
  static void setUp(final Codec codec) {{
    if (on) {{
{filler}
    }}
    final Codec before = new Codec();
    for (Codec looped : all()) {{
      try (Codec opened = open(); Codec second = open()) {{
        use(opened);
      }} catch (Failure caught) {{
        var alias = before;
        register(new Handler() {{
          public String handle(String in) {{
            return codec.encode(in);
          }}
        }});
      }}
    }}
    Codec after = new Codec();
    for (Codec done : all()) {{
{filler}
    }}
  }}
}}
"""


def _handler_types(tmp_path: Path, statements: int) -> tuple[dict[str, str], int]:
    """The names the handler's method sees, and the calls it took to find them."""
    parsers, queries = load_parsers()
    lookup: dict[str, set[str]] = defaultdict(set)
    registry = FunctionRegistryTrie(simple_name_lookup=lookup)
    engine = TypeInferenceEngine(
        import_processor=ImportProcessor(
            repo_path=tmp_path,
            project_name="proj",
            ingestor=MagicMock(),
            function_registry=registry,
        ),
        function_registry=registry,
        repo_path=tmp_path,
        project_name="proj",
        ast_cache=BoundedASTCache(),
        queries=queries,
        module_qn_to_file_path={},
        class_inheritance={},
        simple_name_lookup=lookup,
    ).java_type_inference
    source = _setup_source(statements).encode()
    tree = parsers[cs.SupportedLanguage.JAVA].parse(source)
    node: Node | None = tree.root_node.descendant_for_byte_range(
        at := source.index(b"handle("), at
    )
    while node is not None and node.type != cs.TS_METHOD_DECLARATION:
        node = node.parent
    assert node is not None
    calls: list[str] = []
    previous = sys.getprofile()
    sys.setprofile(lambda _frame, event, _arg: calls.append(event))
    try:
        types = engine.build_variable_type_map(node, "proj.Setup")
    finally:
        sys.setprofile(previous)
    return types, len(calls)


def test_only_names_in_scope_at_the_class_are_captured(tmp_path: Path) -> None:
    types, _ = _handler_types(tmp_path, 2)
    captured = set(types) - {"in"}
    assert captured == {"codec", "before", "looped", "caught", "alias"}
    # `alias` takes the type of a local declared further out.
    assert types["alias"] == types["before"]


def test_work_does_not_grow_with_statements_the_class_is_not_inside(
    tmp_path: Path,
) -> None:
    # A generated `setUp` that registers hundreds of handlers was walked whole,
    # five times over, for every one of them.
    _, few = _handler_types(tmp_path, 2)
    _, many = _handler_types(tmp_path, 300)
    # Lazily filled caches move either count by a few calls.
    assert many < 2 * few
