"""Storing a function keeps it reachable without inventing a call (#3076)."""

from collections import Counter
from pathlib import Path
from unittest.mock import MagicMock

from codebase_rag import constants as cs
from codebase_rag.tests.test_rename_op import _index, _write


def _references(
    root: Path, mock: MagicMock, filename: str, source: str
) -> Counter[tuple[str, str]]:
    if filename.endswith(".rs"):
        _write(
            root,
            "Cargo.toml",
            '[package]\nname="fv"\nversion="0.1.0"\nedition="2021"\n',
        )
    _write(root, filename, source)
    graph = _index(root, mock)
    prefix = graph.project + "."
    assert not any(kind == cs.RelationshipType.CALLS for _, kind, _, _ in graph.edges)
    return Counter(
        (src.removeprefix(prefix), dst.removeprefix(prefix))
        for src, kind, dst, _ in graph.edges
        if kind == cs.RelationshipType.REFERENCES
    )


def test_csharp_assignment_event_and_delegate_groups(
    temp_repo: Path, mock_ingestor: MagicMock
) -> None:
    refs = _references(
        temp_repo,
        mock_ingestor,
        "Form.cs",
        """using System;
namespace Ui {
 public class Form {
    public event EventHandler Closed;
    private Action _onClose;
    public Form() {
        Closed += OnClosed;
        _onClose = Cleanup;
    }
    public void Detach() { Closed -= this.OnClosed; }
    public void Store(Action Cleanup) {
        _onClose = Cleanup;
        Action cb = this.Cleanup;
        _onClose = Form.Static<int>;
    }
    private void OnClosed(object sender, EventArgs e) {}
    private void Cleanup() {}
    private static void Static<T>() {}
 }
}
""",
    )
    assert refs == Counter(
        {
            ("Form.Ui.Form.Form", "Form.Ui.Form.OnClosed(object, EventArgs)"): 1,
            ("Form.Ui.Form.Form", "Form.Ui.Form.Cleanup"): 1,
            ("Form.Ui.Form.Detach", "Form.Ui.Form.OnClosed(object, EventArgs)"): 1,
            ("Form.Ui.Form.Store(Action)", "Form.Ui.Form.Cleanup"): 1,
            ("Form.Ui.Form.Store(Action)", "Form.Ui.Form.Static"): 1,
        }
    )


def test_rust_stores_bare_and_scoped_items_but_not_shadowing_bindings(
    temp_repo: Path, mock_ingestor: MagicMock
) -> None:
    refs = _references(
        temp_repo,
        mock_ingestor,
        "src/lib.rs",
        """type Handler = fn(i32) -> i32;
fn double(n:i32)->i32 { n*2 }
mod math {
    pub fn half(n:i32)->i32 { n/2 }
    pub fn identity<T>(n:T)->T { n }
}
pub struct Form { scale: Handler }
impl Form {
    pub fn new() -> Form { let f = double; Form { scale: f } }
    fn invert(n:i32) -> i32 { -n }
    pub fn flipped() -> Form { Form { scale: Self::invert } }
    pub fn change(&mut self) { self.scale = math::half; }
    pub fn hidden(double: Handler) -> Form { let f = double; Form {scale:f} }
    pub fn tuple(p: Handler) -> Form {
        let (double, _) = (p, p);
        let f = double;
        Form {scale:f}
    }
    pub fn plain() -> Form { Form {scale:math::identity::<i32>} }
    pub fn local() -> Form { let double = math::half; Form {scale:double} }
}
""",
    )
    assert refs == Counter(
        {
            ("src.lib.Form.new", "src.lib.double"): 1,
            ("src.lib.Form.flipped", "src.lib.Form.invert"): 1,
            ("src.lib.Form.change", "src.lib.math.half"): 1,
            ("src.lib.Form.plain", "src.lib.math.identity"): 1,
            ("src.lib.Form.local", "src.lib.math.half"): 1,
        }
    )


def test_cpp_constructor_qualified_names_and_file_tables(
    temp_repo: Path, mock_ingestor: MagicMock
) -> None:
    refs = _references(
        temp_repo,
        mock_ingestor,
        "win.cpp",
        """using Handler = int (*)(int);
static int twice(int n) {return n*2;}
struct Form {
   Handler scale;
   Form() { scale = &twice; }
};
struct WindowClass { Handler proc; };
int freeProc(int n) {return n;}
namespace ns { int nsProc(int n) {return n;} }
struct Win {
  static int WndProc(int n) {return n;}
  static int Other(int n) {return n;}
  void Run() {
    WindowClass a;
    a.proc = Win::WndProc;
    WindowClass b = {&Win::Other};
    WindowClass c = {freeProc};
    WindowClass d = {ns::nsProc};
    Handler h = twice;
  }
};
WindowClass table[] = {{.proc = &Win::Other}, {ns::nsProc}};
void shadow(Handler twice) { Handler h = twice; }
""",
    )
    assert refs == Counter(
        {
            ("win.Form.Form", "win.twice"): 1,
            ("win.Win.Run", "win.Win.WndProc"): 1,
            ("win.Win.Run", "win.Win.Other"): 1,
            ("win.Win.Run", "win.freeProc"): 1,
            ("win.Win.Run", "win.ns.nsProc"): 1,
            ("win.Win.Run", "win.twice"): 1,
            ("win", "win.Win.Other"): 1,
            ("win", "win.ns.nsProc"): 1,
        }
    )


def test_cpp_qualified_handler_stays_in_its_own_program(
    temp_repo: Path, mock_ingestor: MagicMock
) -> None:
    _write(temp_repo, "other.cpp", "struct Win { static void run() {} };")
    refs = _references(
        temp_repo,
        mock_ingestor,
        "app.cpp",
        """struct Win { static void run() {} };
        void bind() { auto h = &Win::run; }
        """,
    )
    assert refs == Counter({("app.bind", "app.Win.run"): 1})


def test_generic_receiver_keeps_the_method_name(
    temp_repo: Path, mock_ingestor: MagicMock
) -> None:
    refs = _references(
        temp_repo,
        mock_ingestor,
        "Bind.cs",
        """using System;
class Handlers<T> { public static void Run() {} }
class Bind { void Store() { Action cb = Handlers<int>.Run; } }
""",
    )
    assert refs == Counter({("Bind.Bind.Store", "Bind.Handlers.Run"): 1})


def test_rust_pattern_binding_is_local_only_in_the_body(
    temp_repo: Path, mock_ingestor: MagicMock
) -> None:
    refs = _references(
        temp_repo,
        mock_ingestor,
        "src/lib.rs",
        """fn handler() {}
fn bind(xs: Vec<fn()>, opt: Option<fn()>) {
    for handler in xs { let saved = handler; }
    if let Some(handler) = opt { let saved = handler; }
    while let Some(handler) = opt { let saved = handler; break; }
    let saved = handler;
}
""",
    )
    assert refs == Counter({("src.lib.bind", "src.lib.handler"): 1})


def test_cpp_stored_names_follow_the_lexical_or_global_namespace(
    temp_repo: Path, mock_ingestor: MagicMock
) -> None:
    _write(temp_repo, "app.hpp", "struct Win { static void run() {} };")
    refs = _references(
        temp_repo,
        mock_ingestor,
        "bind.cpp",
        """#include "app.hpp"
void handler() {}
namespace other {
    struct Win { static void run() {} };
    void handler() {}
    void bind() { auto h = &::Win::run; auto f = handler; }
}
""",
    )
    assert refs == Counter(
        {
            ("bind.other.bind", "app.Win.run"): 1,
            ("bind.other.bind", "bind.other.handler"): 1,
        }
    )


def test_cpp_stored_method_can_belong_to_a_function_local_class(
    temp_repo: Path, mock_ingestor: MagicMock
) -> None:
    refs = _references(
        temp_repo,
        mock_ingestor,
        "wrap.cpp",
        """void install() {
    struct Wrapper { static void DoNothing() {} };
    auto handler = &Wrapper::DoNothing;
}
""",
    )
    assert refs == Counter({("wrap.install", "wrap.install.Wrapper.DoNothing"): 1})
