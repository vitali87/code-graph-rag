# A Dart method passed as a tear-off (`Timer(d, _tick)`,
# `onPressed: _handleTap`, `controller.addListener(_update)`) is invoked by
# the receiving framework, never by first-party code, so dead-code flagged
# every callback handler: 129 of the wonderous app's remaining candidates
# were `_handleX` tear-offs. Mirror the C# method-group treatment: record the
# pass as a REFERENCES edge from the passing scope.


from __future__ import annotations

from pathlib import Path
from unittest.mock import MagicMock

import pytest

from codebase_rag import constants as cs
from codebase_rag.graph_updater import GraphUpdater
from codebase_rag.parser_loader import load_parsers

REFERENCES = cs.RelationshipType.REFERENCES.value


CALLS = cs.RelationshipType.CALLS.value


def _run_rels(tmp_path: Path, files: dict[str, str]) -> list[tuple[str, str, str]]:
    parsers, queries = load_parsers()
    if "dart" not in parsers:
        pytest.skip("dart parser not available")
    for rel, content in files.items():
        p = tmp_path / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(content, encoding="utf-8")
    mock = MagicMock()
    GraphUpdater(
        ingestor=mock, repo_path=tmp_path, parsers=parsers, queries=queries
    ).run()
    return [
        (c.args[0][2], str(c.args[1]), c.args[2][2])
        for c in mock.ensure_relationship_batch.call_args_list
    ]


def _has(
    rels: list[tuple[str, str, str]], caller_suffix: str, rel: str, callee_suffix: str
) -> bool:
    return any(
        a.endswith(caller_suffix) and r == rel and b.endswith(callee_suffix)
        for a, r, b in rels
    )


def test_positional_tearoff_to_external_callee_is_referenced(
    tmp_path: Path,
) -> None:
    files = {
        "app.dart": (
            "class Controller {\n"
            "  void tick() {}\n"
            "  void unused() {}\n"
            "  void start() {\n"
            "    schedule(tick);\n"
            "  }\n"
            "}\n"
        ),
    }
    rels = _run_rels(tmp_path, files)
    assert _has(rels, ".Controller.start", REFERENCES, ".Controller.tick"), rels
    assert not _has(rels, ".Controller.start", REFERENCES, ".Controller.unused")
    # A tear-off hands the method over without invoking it; it must never
    # double as a CALLS edge.
    assert not _has(rels, ".Controller.start", CALLS, ".Controller.tick")


def test_named_argument_tearoff_is_referenced(tmp_path: Path) -> None:
    files = {
        "app.dart": (
            "class Panel {\n"
            "  void handleTap() {}\n"
            "  void build() {\n"
            "    render(onPressed: handleTap, count: 3);\n"
            "  }\n"
            "}\n"
        ),
    }
    rels = _run_rels(tmp_path, files)
    assert _has(rels, ".Panel.build", REFERENCES, ".Panel.handleTap"), rels


def test_conditional_tearoff_references_both_branches(tmp_path: Path) -> None:
    # `onUpdate: isRight ? _handleRightDrag : _handleLeftDrag` hands one of
    # two methods over; both are live. Dart's conditional_expression orders
    # operands [condition, consequence, alternative], unlike Python's
    # [body, condition, alternative], so index-based expansion must not
    # reference the condition.
    files = {
        "app.dart": (
            "class Selector {\n"
            "  void goRight() {}\n"
            "  void goLeft() {}\n"
            "  bool get isRight => true;\n"
            "  void build() {\n"
            "    render(onUpdate: isRight ? goRight : goLeft);\n"
            "  }\n"
            "}\n"
        ),
    }
    rels = _run_rels(tmp_path, files)
    assert _has(rels, ".Selector.build", REFERENCES, ".Selector.goRight"), rels
    assert _has(rels, ".Selector.build", REFERENCES, ".Selector.goLeft"), rels
    # The condition is never handed over as a value, but truthiness-testing
    # a GETTER invokes it: the getter-read pass (issue #869) records that
    # read. An operand-order regression is caught by the positive
    # assertions above (the consequence would go missing).
    assert _has(rels, ".Selector.build", REFERENCES, ".Selector.isRight"), rels


def test_constructor_argument_direct_tearoff_is_referenced(tmp_path: Path) -> None:
    files = {
        "app.dart": (
            "class Footer {\n"
            "  final void Function()? onReset;\n"
            "  Footer({this.onReset});\n"
            "}\n"
            "class Screen {\n"
            "  void _handleReset() {}\n"
            "  Footer build() {\n"
            "    return Footer(onReset: _handleReset);\n"
            "  }\n"
            "}\n"
        ),
    }
    rels = _run_rels(tmp_path, files)
    assert _has(rels, ".Screen.build", REFERENCES, ".Screen._handleReset"), rels


def test_tearoff_value_positions(tmp_path: Path) -> None:
    source = """
        typedef Cb = int Function(int);

        int _asArgument(int x) => x;
        int _asDefault(int x) => x + 1;
        int _asFallback(int x) => x + 2;
        int _asReturn(int x) => x + 3;
        int _asTernary(int x) => x + 4;
        int _asListItem(int x) => x + 5;

        List<int> mapped(List<int> xs) => xs.map(_asArgument).toList();
        int withDefault(int v, [Cb cb = _asDefault]) => cb(v);
        Cb orFallback(Cb? c) => c ?? _asFallback;
        Cb returned() => _asReturn;
        Cb picked(bool b) => b ? _asTernary : returned();
        List<Cb> pipeline() => [_asListItem];
    """
    rels = _run_rels(tmp_path, {"handlers.dart": source})
    for caller, target in (
        ("mapped", "_asArgument"),
        ("withDefault", "_asDefault"),
        ("orFallback", "_asFallback"),
        ("returned", "_asReturn"),
        ("picked", "_asTernary"),
        ("pipeline", "_asListItem"),
    ):
        assert _has(rels, f".handlers.{caller}", REFERENCES, f".{target}")
        assert not _has(rels, f".handlers.{caller}", CALLS, f".{target}")
        assert not _has(rels, ".handlers", REFERENCES, f".{target}")
    assert not _has(rels, ".picked", REFERENCES, ".returned")


def test_tearoff_members_and_shadowing(tmp_path: Path) -> None:
    source = """
        typedef Cb = int Function(int);
        int _global(int i) => i;
        final registry = <String, Cb>{'one': _global, 'two': Panel.fallback};
        final direct = _global;
        class Panel {
          final Cb handler;
          Panel({this.handler = fallback});
          static int fallback(int i) => i;
          int _onTap(int i) => i;
          Cb get tap => _onTap;
          Cb get block { return this._onTap; }
          Cb choose(bool b) => b ? this._onTap : Panel.fallback;
          List<Cb> actions() => [_onTap, Panel.fallback, tap];
          Cb pass(Cb _onTap) => _onTap;
          Cb qualified(Cb _onTap) => this._onTap;
          int call(int x) => _onTap(x);
          int explicitly(int x) => this._onTap(x);
        }
    """
    rels = _run_rels(tmp_path, {"handlers.dart": source})
    assert _has(rels, ".handlers", REFERENCES, "._global")
    assert _has(rels, ".handlers", REFERENCES, ".Panel.fallback")
    for caller in ("tap", "block", "choose", "actions", "qualified"):
        assert _has(rels, f".Panel.{caller}", REFERENCES, ".Panel._onTap")
    for caller in ("Panel", "choose", "actions"):
        assert _has(rels, f".Panel.{caller}", REFERENCES, ".Panel.fallback")
    for caller in ("pass", "call", "explicitly"):
        assert not _has(rels, f".Panel.{caller}", REFERENCES, ".Panel._onTap")
    assert not _has(rels, ".handlers", REFERENCES, ".Panel._onTap")


def test_tearoff_sites_in_arguments_and_collection_elements(tmp_path: Path) -> None:
    source = """
        typedef Cb = void Function();
        void save() {}
        void send(List<Cb> values) {}
        void submit(bool ready) {
          send([save]);
          send([if (ready) save, for (int i = 0; i < 2; i++) save]);
        }
        void forward(List<Cb> save) { send(save); }
        class Form {
          final Cb save;
          Form(this.save);
          Cb get handler => save;
          Cb get explicit => this.save;
        }
    """
    rels = _run_rels(tmp_path, {"handlers.dart": source})
    module = f"{tmp_path.name}.handlers"
    assert rels.count((f"{module}.submit", REFERENCES, f"{module}.save")) == 3
    for caller in ("forward", "Form.handler", "Form.explicit"):
        assert not _has(rels, f".{caller}", REFERENCES, ".handlers.save")


def test_qualified_values_need_a_matching_receiver(tmp_path: Path) -> None:
    source = """
        class Routes { static const login = 'sign-in'; }
        class Auth { void login() {} }
        String get screen => Routes.login;
        void Function() submit(Auth auth) => auth.login;
        void Function() relay(Auth auth) => (auth.login);
    """
    rels = _run_rels(tmp_path, {"handlers.dart": source})
    assert not _has(rels, ".screen", REFERENCES, ".Auth.login")
    assert _has(rels, ".submit", REFERENCES, ".Auth.login")
    assert _has(rels, ".relay", REFERENCES, ".Auth.login")


def test_stored_tearoffs_and_shadowing(tmp_path: Path) -> None:
    source = """
        void reset() {}
        class Form {
          void Function()? onClose;
          Form() { onClose = _cleanup; }
          void _cleanup() {}
          void store(void Function() reset) {
            onClose = reset;
            final cb = this._cleanup;
            onClose = cb;
          }
          void update() { onClose ??= reset; }
        }
    """
    rels = _run_rels(tmp_path, {"form.dart": source})
    for caller in ("Form", "store"):
        assert _has(rels, f".Form.{caller}", REFERENCES, ".Form._cleanup")
        assert not _has(rels, f".Form.{caller}", CALLS, ".Form._cleanup")
    assert _has(rels, ".Form.update", REFERENCES, ".form.reset")
    assert not _has(rels, ".Form.store", REFERENCES, ".form.reset")


_CONSTRUCTORS = """
    void callback() {}
    Object wrap(Object f) => f;
    class Base { Base(Object x); }
"""


def test_constructor_initializers_own_their_tearoffs(tmp_path: Path) -> None:
    source = f"""{_CONSTRUCTORS}
        class Child extends Base {{ Child() : super(wrap(callback)); }}
        class Bodied {{ Object h; Bodied() : h = callback {{ wrap(1); }} }}
        class Named {{ Object h; Named.make() : this.h = callback; }}
    """
    rels = _run_rels(tmp_path, {"box.dart": source})
    sources = {src for src, rel, _ in rels if rel == REFERENCES}
    assert {src.partition(".box")[2] for src in sources} == {
        ".Child.Child",
        ".Bodied.Bodied",
        ".Named.make",
    }


def test_constructor_parameters_hide_functions_in_initializers(tmp_path: Path) -> None:
    source = f"""{_CONSTRUCTORS}
        class Plain extends Base {{
          Object h;
          Plain(callback) : h = callback, super(callback) {{ wrap(callback); }}
          Plain.up(super.callback) : h = callback;
        }}
        class Field {{
          Object callback;
          Field(this.callback) : assert(wrap(callback) == 1);
        }}
    """
    rels = _run_rels(tmp_path, {"box.dart": source})
    assert not [edge for edge in rels if edge[1] == REFERENCES]


def test_inherited_tearoffs_and_untyped_fields(tmp_path: Path) -> None:
    source = """
        void schedule(Object f) {}
        void reset() {}
        void start() {}
        class Base { void handle() {} void start() {} final reset = 0; }
        class Child extends Base {
          void run() { schedule(handle); }
          void again() { schedule(this.handle); }
          void lexical() { schedule(start); }
          Object inherited() => reset;
        }
        class Form { final reset = 0; Object value() => reset; }
        class Late { late final reset; Object value() => this.reset; }
        class Fixed { static const reset = 3; final Object copy = reset; }
        enum Mode { a; final reset = 1; Object value() => reset; }
    """
    rels = _run_rels(tmp_path, {"form.dart": source})
    references = {
        (src.partition(".form.")[2], dst.partition(".form.")[2])
        for src, rel, dst in rels
        if rel == REFERENCES
    }
    # A name written bare is the library's before it is an inherited one.
    assert references == {
        ("Child.run", "Base.handle"),
        ("Child.again", "Base.handle"),
        ("Child.lexical", "start"),
        ("Child.inherited", "reset"),
    }
