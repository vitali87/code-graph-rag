//! Methods of small projects marked as properties and as overrides of the
//! standard library's, whose table `fold::tests` holds.
//! `codebase_rag/tests/test_python_engine_methods.py` holds both marks to
//! Python's on generated projects.

use super::super::fold::tests::{folded, python, File};
use super::super::props::OVERRIDES_EXTERNAL;
use super::*;
use crate::engine::merge::Held;

/// The methods of `files` that `key` marks.
fn marked(key: &str, test: &str, files: &[File<'_>], held: Vec<(Held, bool)>) -> Vec<String> {
    let fold = folded(test, files, held);
    let rows = fold.files.iter().flat_map(|file| &file.rows);
    let is_marked = |row: &&NodeRow| row.properties.contains(&(key_of(key), Value::Bool(true)));
    rows.filter(is_marked)
        .map(|row| row.qualified_name.clone())
        .collect()
}

fn key_of(key: &str) -> &'static str {
    [IS_PROPERTY, OVERRIDES_EXTERNAL]
        .into_iter()
        .find(|known| *known == key)
        .unwrap()
}

fn overriding(test: &str, files: &[File<'_>]) -> Vec<String> {
    marked(OVERRIDES_EXTERNAL, test, files, Vec::new())
}

fn properties(test: &str, files: &[File<'_>]) -> Vec<String> {
    marked(IS_PROPERTY, test, files, Vec::new())
}

#[test]
fn a_method_overrides_one_of_the_library_s_class_its_own_extends() {
    let text = "import cmd, pdb as d\nfrom debug import Pdb\n\
        class A(cmd.Cmd):\n def precmd(self): pass\n def other(self): pass\n\
        class B(d.Pdb):\n def set_trace(self): pass\n def cmdloop(self): pass\n\
        class C(A, Pdb):\n def set_trace(self): pass\n\
        class D(A):\n def precmd(self): pass\n\
        class E:\n def precmd(self): pass\n\
        def precmd(): pass\n";

    let found = overriding("library", &[python("a.py", text)]);

    assert_eq!(
        found,
        [
            "p.a.A.precmd",
            "p.a.B.set_trace",
            "p.a.B.cmdloop",
            "p.a.C.set_trace"
        ]
    );
}

#[test]
fn a_nested_class_s_method_overrides_by_its_own_class_s_bases() {
    let text = "import cmd\n\
        class A(cmd.Cmd):\n class B:\n  def precmd(self): pass\n\
        \x20class C(cmd.Cmd):\n  def precmd(self):\n   def cmdloop(): pass\n\
        \x20def cmdloop(self): pass\n";

    let found = overriding("nested", &[python("a.py", text)]);

    assert_eq!(found, ["p.a.A.cmdloop", "p.a.A.C.precmd"]);
}

#[test]
fn a_class_the_project_has_by_then_is_not_the_library_s() {
    // `pdb` is the project's own module here.
    let uses = "from pdb import Pdb\nclass A(Pdb):\n def cmdloop(self): pass\n";

    let found = overriding(
        "own",
        &[python("pdb.py", "class Pdb: pass\n"), python("z.py", uses)],
    );

    assert!(found.is_empty());
}

#[test]
fn a_decorator_makes_a_property_by_its_name_or_its_class() {
    let decorators = "class Get:\n def __get__(self, o, t): pass\n\
        class Below(Get): pass\n\
        class Call(Get):\n def __call__(self): pass\n\
        class Cached(cached_property): pass\n\
        class Plain: pass\n\
        def property(f): return f\n";
    let uses = "import functools, lib\nfrom lib import reify\n\
        from pkg import Get, Below as B, Call, Cached, Plain, property as named\n\
        class A:\n\
        \x20@property\n def a(self): pass\n\
        \x20@ functools.cached_property (1)\n def b(self): pass\n\
        \x20@Get\n def c(self): pass\n\
        \x20@B\n def d(self): pass\n\
        \x20@Call\n def e(self): pass\n\
        \x20@Cached\n def f(self): pass\n\
        \x20@Plain\n def g(self): pass\n\
        \x20@named\n def h(self): pass\n\
        \x20@other\n @reify\n def i(self): pass\n\
        \x20@property.setter\n def j(self): pass\n\
        @property\ndef k(): pass\n";

    let found = properties(
        "decorators",
        &[python("a.py", uses), python("pkg/__init__.py", decorators)],
    );

    assert_eq!(
        found,
        ["p.a.A.a", "p.a.A.b", "p.a.A.c", "p.a.A.d", "p.a.A.f", "p.a.A.i"]
    );
}

#[test]
fn another_language_s_class_is_no_decorator() {
    let held = Held {
        qualified_name: "p.a.reify".to_owned(),
        natural: "p.a.reify".to_owned(),
        line: 1,
        column: 0,
        origin: None,
    };
    let text = "class A:\n @reify\n def m(self): pass\n";

    let found = marked(
        IS_PROPERTY,
        "foreign",
        &[python("a.py", text)],
        vec![(held, true)],
    );

    assert_eq!(found, ["p.a.A.m"]);
}
