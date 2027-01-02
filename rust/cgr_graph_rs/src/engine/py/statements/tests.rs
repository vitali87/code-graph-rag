//! How a module's statements bind a name, on the corners of each rule. The
//! expected values are Python's: `test_python_engine_imports.py` holds what is
//! made of them against the call pass.

use super::super::tests::parse;
use super::*;

fn read(source: &str) -> Statements {
    Statements::of(parse(source).root_node(), source.as_bytes())
}

/// What `name` of the module is once all of it has run, and how many of its
/// statements bind it.
fn bound(source: &str, name: &str) -> (State, usize) {
    let read = read(source);
    let bound = read.bound(&read.body, read.asked(name));
    (bound.state, bound.count)
}

/// The place of the `nth` `text` in `source`.
fn place(read: &Statements, source: &str, text: &str, nth: usize) -> Position {
    let (at, _) = source.match_indices(text).nth(nth).unwrap();
    read.position(at)
}

#[test]
fn the_last_statement_that_surely_binds_a_name_says_what_it_is() {
    for (source, expected) in [
        ("x = 1", (State::Unbound, 0)),
        ("import run", (State::Imported, 1)),
        ("from a import b as run", (State::Imported, 1)),
        ("from a import run as b", (State::Unbound, 0)),
        ("import run.b", (State::Imported, 1)),
        ("import a.run", (State::Unbound, 0)),
        ("def run(): pass", (State::Defined, 1)),
        ("class run: pass", (State::Defined, 1)),
        ("import run\ndef run(): pass", (State::Defined, 2)),
        ("def run(): pass\nimport run", (State::Imported, 2)),
        (
            "def run(): pass\nfrom a import *",
            (State::DefinedThenStar, 2),
        ),
        ("import run\nrun = 1", (State::Uncertain, 2)),
        ("import run\ndel run", (State::Uncertain, 2)),
        ("import run\nwith a() as run: pass", (State::Uncertain, 2)),
        ("import run\nwith (a() as run): pass", (State::Uncertain, 2)),
        (
            "import run\nwith lambda: a() as run: pass",
            (State::Uncertain, 2),
        ),
        (
            "import run\nwith b if c else a() as run: pass",
            (State::Uncertain, 2),
        ),
        (
            "import run\ntry: a()\nexcept b if c else d as run: pass",
            (State::Uncertain, 2),
        ),
        ("if x:\n    import run", (State::Uncertain, 1)),
        ("def f():\n    import run", (State::Unbound, 0)),
    ] {
        assert_eq!(bound(source, "run"), expected, "{source}");
    }
}

#[test]
fn a_name_the_module_never_writes_is_a_star_s_or_nobody_s() {
    assert_eq!(bound("import a", "run"), (State::Unbound, 0));
    let read = read("from a import *");
    assert_eq!(read.binding(&read.body, read.asked("run")), [0]);
}

#[test]
fn a_place_is_a_line_and_the_bytes_before_it() {
    let source = "a = 'é'; run()\n\nrun()\n";
    let read = read(source);
    assert_eq!(place(&read, source, "run", 0), read.position(10));
    assert_ne!(
        place(&read, source, "run", 0),
        place(&read, source, "run", 1)
    );
    assert!(place(&read, source, "run", 0) < place(&read, source, "run", 1));
}

#[test]
fn a_caller_is_found_by_its_name_and_by_its_marker() {
    let source = "class K:\n    def f(self):\n        def g(): pass\n\
                  def f(): pass\ndef f():\n    def h(): pass\n";
    let read = read(source);
    let around = |caller: &str| {
        let found = read.enclosing("m", &format!("m.{caller}"));
        found.map(|functions| functions.len())
    };
    assert_eq!(read.enclosing("m", "m").map(|found| found.len()), Some(0));
    assert_eq!(around("K"), Some(0));
    assert_eq!(around("K.f"), Some(1));
    assert_eq!(around("K.f.g"), Some(2));
    assert_eq!(around("K.g"), None);
    // The first `f` has no `h`; the second one is named after its line.
    assert_eq!(around("f.h"), None);
    assert_eq!(around("f@5.h"), Some(2));
    assert!(read.enclosing("m", "other.f").is_none());
}

#[test]
fn a_call_in_a_lambda_stands_in_it_and_in_the_function_around_it() {
    let source = "def f(a):\n    return lambda run: run()\nrun()\n";
    let read = read(source);
    let of = |nth| {
        let position = Some(place(&read, source, "run", nth));
        read.closures("m", if nth == 2 { "m" } else { "m.f" }, position)
            .unwrap()
    };
    let inside = of(1);
    assert_eq!((inside.functions.len(), inside.lambdas.len()), (1, 1));
    assert!(inside.lambdas[0].takes(read.asked("run")));
    assert!(!inside.lambdas[0].takes(read.asked("a")));
    assert!(read.has_parameter(inside.functions[0], read.asked("a")));
    let module = of(2);
    assert_eq!((module.functions.len(), module.lambdas.len()), (0, 0));
}

#[test]
fn a_function_writes_the_module_s_name_by_global_and_another_s_by_nonlocal() {
    let source = "def f():\n    global run\n    import run\n\
                  def g():\n    run = 1\n    def h():\n        nonlocal run\n        run = 2\n";
    let read = read(source);
    let run = read.asked("run");
    assert_eq!(read.global_writers(run).len(), 1);
    let functions = read.enclosing("m", "m.g.h").unwrap();
    assert_eq!(read.outer(functions[0], run), None);
    assert_eq!(read.outer(functions[1], run), Some(Outer::Nonlocal));
    assert_eq!(read.nonlocal_writers(functions[0], run).len(), 1);
}

#[test]
fn a_statement_that_does_not_parse_leaves_the_others() {
    let source = "import run\nprint 'x'\nclass (:\ndef f():\n    import stop\n";
    let read = read(source);
    assert_eq!(
        read.bound(&read.body, read.asked("run")).state,
        State::Imported
    );
    assert!(read.enclosing("m", "m.f").is_some());
}

#[test]
fn a_string_may_write_dunder_all_with_escapes() {
    for (source, expected) in [
        (r#"globals()["__all__"] = []"#, true),
        (r#"globals()["\x5f_all__"] = []"#, true),
        (r#"globals()["_\u005F\141\x6Cl\137_"] = []"#, true),
        (r#"globals()["_\N{Low Line}al" "l__"] = []"#, true),
        ("globals()[\"__al\\\nl__\"] = []", true),
        (r#"globals()[r"\x5f_all__"] = []"#, false),
        (r#"globals()["\x5e_all__"] = []"#, false),
        (r#"globals()["\\x5f_all__"] = []"#, false),
        (r#"globals()["__all__\n"] = []"#, false),
    ] {
        assert_eq!(read(source).may_define_all, expected, "{source}");
    }
}
