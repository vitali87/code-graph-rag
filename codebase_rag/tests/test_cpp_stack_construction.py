# C++ stack-object constructions in declaration form (issue #871). Two
# shapes emit no construction edges today: `Point origin(10, 10)` (a plain
# init_declarator with an argument list) and the most-vexing-parse misparse
# `FlutterWindow window(project);`, which tree-sitter reads as a FUNCTION
# DECLARATION named `window` returning FlutterWindow. The misparse also
# mints a phantom Function node. Recovery is conservative: a declarator
# argument list counts as a construction only when every "parameter" is a
# bare type-less identifier and at least one names an in-scope local or
# parameter of the enclosing function, so genuine local prototypes
# (`int helper(int);`, `FlutterWindow maker(SomeType);`) keep working.


from __future__ import annotations

from pathlib import Path
from unittest.mock import MagicMock

import pytest

from codebase_rag import constants as cs
from codebase_rag.tests.conftest import run_updater

MAIN_CPP = """
class FlutterWindow {
 public:
  FlutterWindow(int project);
  ~FlutterWindow();
  bool Create();
};

FlutterWindow::FlutterWindow(int project) {}
FlutterWindow::~FlutterWindow() {}
bool FlutterWindow::Create() { return true; }

class Point {
 public:
  Point(int x, int y) {}
};

class SomeType {
 public:
  SomeType() {}
};

int wWinMain() {
  int project = 1;
  FlutterWindow window(project);
  Point origin(10, 10);
  if (!window.Create()) {
    return 1;
  }
  return 0;
}

int prototypes() {
  int helper(int);
  FlutterWindow maker(SomeType);
  FlutterWindow factory();
  return 0;
}

int laterShadow() {
  FlutterWindow protoA(SomeType);
  int SomeType = 1;
  return SomeType;
}

int nestedShadow() {
  FlutterWindow protoB(SomeType);
  if (1) {
    int SomeType = 2;
  }
  return 0;
}

int conditionInit() {
  if (int cproject = 1) {
    FlutterWindow cwindow(cproject);
  }
  return 0;
}

int lambdaScope() {
  auto g = [](int lproject) {
    FlutterWindow lwindow(lproject);
    return 0;
  };
  return g(1);
}

int lambdaCapture() {
  int kproject = 1;
  auto h = [kproject]() {
    FlutterWindow kwindow(kproject);
    return 0;
  };
  return h();
}

int lambdaInitCapture() {
  auto m = [mproject = 1]() {
    FlutterWindow mwindow(mproject);
    return 0;
  };
  return m();
}
"""


@pytest.fixture
def cpp_vexing_project(temp_repo: Path) -> Path:
    root = temp_repo / "vexing"
    root.mkdir()
    (root / "main.cpp").write_text(MAIN_CPP, encoding="utf-8")
    return root


def _rels(mock_ingestor: MagicMock, rel: str) -> set[tuple[str, str]]:
    return {
        (str(c.args[0][2]), str(c.args[2][2]))
        for c in mock_ingestor.ensure_relationship_batch.call_args_list
        if str(c.args[1]) == rel
    }


def _functions(mock_ingestor: MagicMock) -> set[str]:
    return {
        str(c.args[1][cs.KEY_QUALIFIED_NAME])
        for c in mock_ingestor.ensure_node_batch.call_args_list
        if str(c.args[0]) == cs.NodeLabel.FUNCTION.value
    }


def _has(edges: set[tuple[str, str]], src: str, dst: str) -> bool:
    return any(s.endswith(src) and d.endswith(dst) for s, d in edges)


def test_vexing_parse_mints_no_phantom_function(
    cpp_vexing_project: Path, mock_ingestor: MagicMock
):
    run_updater(cpp_vexing_project, mock_ingestor)
    functions = _functions(mock_ingestor)
    assert not any(qn.endswith(".main.window") for qn in functions), sorted(functions)


def test_vexing_parse_emits_construction_calls(
    cpp_vexing_project: Path, mock_ingestor: MagicMock
):
    # `FlutterWindow window(project);` runs the ctor now and the dtor at end
    # of lifetime; both get the redirect, like an explicit construction.
    run_updater(cpp_vexing_project, mock_ingestor)
    calls = _rels(mock_ingestor, cs.RelationshipType.CALLS.value)
    assert _has(calls, ".main.wWinMain", ".FlutterWindow.FlutterWindow"), sorted(calls)
    assert _has(calls, ".main.wWinMain", ".FlutterWindow.~FlutterWindow"), sorted(calls)


def test_vexing_parse_emits_instantiates(
    cpp_vexing_project: Path, mock_ingestor: MagicMock
):
    run_updater(cpp_vexing_project, mock_ingestor)
    inst = _rels(mock_ingestor, cs.RelationshipType.INSTANTIATES.value)
    assert _has(inst, ".main.wWinMain", ".main.FlutterWindow"), sorted(inst)


def test_init_declarator_construction_emits_ctor_call(
    cpp_vexing_project: Path, mock_ingestor: MagicMock
):
    # `Point origin(10, 10)` parses correctly yet emitted no edges either:
    # a declaration-shaped construction never reached the ctor redirect.
    run_updater(cpp_vexing_project, mock_ingestor)
    calls = _rels(mock_ingestor, cs.RelationshipType.CALLS.value)
    inst = _rels(mock_ingestor, cs.RelationshipType.INSTANTIATES.value)
    assert _has(calls, ".main.wWinMain", ".Point.Point"), sorted(calls)
    assert _has(inst, ".main.wWinMain", ".main.Point"), sorted(inst)


def test_genuine_local_prototypes_are_not_constructions(
    cpp_vexing_project: Path, mock_ingestor: MagicMock
):
    # `int helper(int);` (typed parameter), `FlutterWindow maker(SomeType);`
    # (a real type, no such local) and `FlutterWindow factory();` (the
    # standard says function declaration) all stay declarations: no ctor
    # call, no construction edges from `prototypes`.
    run_updater(cpp_vexing_project, mock_ingestor)
    calls = _rels(mock_ingestor, cs.RelationshipType.CALLS.value)
    assert not _has(calls, ".main.prototypes", ".FlutterWindow.FlutterWindow"), sorted(
        calls
    )
    assert not _has(calls, ".main.prototypes", ".SomeType.SomeType"), sorted(calls)


@pytest.mark.parametrize("init", ["", "{}", "{2}", " = {2}"])
def test_local_default_and_list_construction(
    temp_repo: Path, mock_ingestor: MagicMock, init: str
) -> None:
    (temp_repo / "main.cpp").write_text(
        "struct Log { Log(int level = 1) {} ~Log() {} };\n"
        f"void start() {{ Log *ptr = nullptr, log{init}; }}",
        encoding="utf-8",
    )
    run_updater(temp_repo, mock_ingestor)
    calls = _rels(mock_ingestor, cs.RelationshipType.CALLS.value)
    inst = _rels(mock_ingestor, cs.RelationshipType.INSTANTIATES.value)
    assert _has(calls, ".main.start", ".Log.Log")
    assert not _has(calls, ".main", ".Log.Log")
    assert _has(calls, ".main.start", ".Log.~Log")
    assert _has(inst, ".main.start", ".main.Log")


def test_indirect_locals_and_extern_do_not_construct(
    temp_repo: Path, mock_ingestor: MagicMock
) -> None:
    (temp_repo / "main.cpp").write_text(
        """
struct Log { Log() {} ~Log() {} };
void use(Log &other) {
    Log *ptr, *second{};
    Log &ref{other};
    extern Log global;
    Log factory();
}
""",
        encoding="utf-8",
    )
    run_updater(temp_repo, mock_ingestor)
    for kind in (cs.RelationshipType.CALLS, cs.RelationshipType.INSTANTIATES):
        assert not any(
            s.endswith(".main.use") for s, _ in _rels(mock_ingestor, kind.value)
        )


@pytest.mark.parametrize("init", ["(3)", "{3}"])
def test_member_construction_uses_header_field_type(
    temp_repo: Path, mock_ingestor: MagicMock, init: str
) -> None:
    (temp_repo / "engine.h").write_text(
        """
struct Config { Config(int) {} ~Config() {} };
struct Log { Log() {} void write() {} };
struct Engine {
    Config config_;
    Log *ptr_;
    Log &ref_;
    Engine(Log &log);
};
""",
        encoding="utf-8",
    )
    (temp_repo / "engine.cpp").write_text(
        '#include "engine.h"\n'
        f"Engine::Engine(Log &log) : config_{init}, ptr_(&log), ref_(log) {{ ptr_->write(); }}",
        encoding="utf-8",
    )
    run_updater(temp_repo, mock_ingestor)
    calls = _rels(mock_ingestor, cs.RelationshipType.CALLS.value)
    inst = _rels(mock_ingestor, cs.RelationshipType.INSTANTIATES.value)
    assert _has(calls, ".Engine.Engine", ".Config.Config")
    assert _has(inst, ".Engine.Engine", ".Config")
    assert not _has(calls, ".Engine.Engine", ".Config.~Config")
    assert not _has(calls, ".Engine.Engine", ".Log.Log")
    assert not _has(inst, ".Engine.Engine", ".Log")
    assert _has(calls, ".Engine.Engine", ".Log.write")


def test_nested_field_constructor(temp_repo: Path, mock_ingestor: MagicMock) -> None:
    (temp_repo / "table.cpp").write_text(
        """
struct Table {
    struct Key { Key(int) {} };
    Key key_;
    Table() : key_{1} {}
};
""",
        encoding="utf-8",
    )
    run_updater(temp_repo, mock_ingestor)
    calls = _rels(mock_ingestor, cs.RelationshipType.CALLS.value)
    assert _has(calls, ".Table.Table", ".Table.Key.Key")


def _edges_of(mock_ingestor: MagicMock, caller: str) -> set[str]:
    found: set[str] = set()
    for kind in (cs.RelationshipType.CALLS, cs.RelationshipType.INSTANTIATES):
        found |= {
            d.split(".main.", 1)[1]
            for s, d in _rels(mock_ingestor, kind.value)
            if s.endswith(f".main.{caller}")
        }
    return found


def test_a_nested_type_hides_the_outer_one(
    temp_repo: Path, mock_ingestor: MagicMock
) -> None:
    (temp_repo / "main.cpp").write_text(
        """
struct Key { Key(int) {} };
struct Table { struct Key { Key(int) {} }; Table() : key_(1) {} Key key_; };
struct Wider : Table { Wider() : other_(2) {} Key other_; };
struct Plain { Plain() : key_(1) {} Key key_; };
""",
        encoding="utf-8",
    )
    run_updater(temp_repo, mock_ingestor)
    nested = {"Table.Key", "Table.Key.Key"}
    assert _edges_of(mock_ingestor, "Table.Table") == nested
    assert _edges_of(mock_ingestor, "Wider.Wider") == nested | {"Table.Table"}
    assert _edges_of(mock_ingestor, "Plain.Plain") == {"Key", "Key.Key"}


def test_a_pointer_alias_builds_nothing(
    temp_repo: Path, mock_ingestor: MagicMock
) -> None:
    (temp_repo / "main.cpp").write_text(
        """
struct Log { Log() {} ~Log() {} void write() {} };
using LogPtr = Log*;
using LogRef = Log&;
using LogType = Log;
void declare() { LogPtr ptr; }
void convert(void *raw) { auto log = LogPtr(raw); }
struct Holder { Holder() : log_(nullptr) {} LogPtr log_; };
void build() { LogType log; }
void through(LogPtr log) { log->write(); }
void by_reference(LogRef log) { log.write(); }
""",
        encoding="utf-8",
    )
    run_updater(temp_repo, mock_ingestor)
    for caller in ("declare", "convert", "Holder.Holder"):
        assert not _edges_of(mock_ingestor, caller), caller
    assert _edges_of(mock_ingestor, "build") == {"Log", "Log.Log", "Log.~Log"}
    assert _edges_of(mock_ingestor, "through") == {"Log.write"}
    assert _edges_of(mock_ingestor, "by_reference") == {"Log.write"}


def test_each_function_builds_its_own_local_type(
    temp_repo: Path, mock_ingestor: MagicMock
) -> None:
    (temp_repo / "main.cpp").write_text(
        """
struct Version { void get(); void sample(); };
void Version::get() { struct State { State() {} }; State state; }
void Version::sample() { struct State { State() {} }; State state; }
""",
        encoding="utf-8",
    )
    run_updater(temp_repo, mock_ingestor)
    for method in ("get", "sample"):
        own = f"Version.{method}.State"
        assert _edges_of(mock_ingestor, f"Version.{method}") == {own, f"{own}.State"}


def test_a_macro_test_body_constructs_from_its_module(
    temp_repo: Path, mock_ingestor: MagicMock
) -> None:
    (temp_repo / "main.cpp").write_text(
        "struct Scanner { explicit Scanner(int) {} };\n"
        "BOOST_AUTO_TEST_CASE(simple)\n{\n  Scanner scanner(1);\n}\n"
        "void real() { Scanner scanner(2); }\n",
        encoding="utf-8",
    )
    run_updater(temp_repo, mock_ingestor)
    calls = _rels(mock_ingestor, cs.RelationshipType.CALLS.value)
    callers = {
        source.rsplit(".", 1)[-1]
        for source, target in calls
        if target.endswith(".Scanner.Scanner")
    }
    assert callers == {"main", "real"}
