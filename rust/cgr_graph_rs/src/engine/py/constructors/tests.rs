//! What each class's constructor keeps, on the corners of each rule. The
//! edges made of it are Python's: `test_python_engine_callbacks.py`.

use super::super::tests::parse;
use super::*;

/// Each class with its parameters, `name=attribute` for one that is kept
/// under another name, in the order they are read.
fn read(source: &str) -> Vec<String> {
    let found = constructors(parse(source).root_node(), source.as_bytes());
    let shown = found.into_iter().map(|(class, constructor)| {
        let each = constructor.parameters.iter().map(|parameter| {
            let attribute = constructor.attribute(parameter);
            if attribute == parameter {
                parameter.clone()
            } else {
                format!("{parameter}={attribute}")
            }
        });
        format!("{class}({})", each.collect::<Vec<_>>().join(", "))
    });
    shown.collect()
}

#[test]
fn an_initializer_s_parameters_are_kept_under_the_names_it_gives_them() {
    for (init, expected) in [
        (
            "def __init__(self, fn, *more, last=None, **named): pass",
            "A(fn, last)",
        ),
        (
            "def __init__(self, fn: F = None): self.held = fn",
            "A(fn=held)",
        ),
        ("def __init__(self, fn): self.fn = fn", "A(fn)"),
        ("def __init__(self, fn): self.held = other", "A(fn)"),
        ("def __init__(self, fn): self.held = fn()", "A(fn)"),
        ("def __init__(self, fn): held.fn = fn", "A(fn)"),
        ("def __init__(self, fn): self.a.b = fn", "A(fn=a.b)"),
        ("def __init__(fn, self): pass", "A(fn, self)"),
        ("def __init__(cls, fn): pass", "A(fn)"),
        (
            "def __init__(self, fn):\n        if fn:\n            self.held = fn",
            "A(fn=held)",
        ),
        (
            "def __init__(self, fn):\n        def go(): self.held = fn",
            "A(fn)",
        ),
        ("@deco\n    def __init__(self, fn): pass", "A(fn)"),
        ("x = 1\n    def run(self, fn): pass", "A()"),
    ] {
        let source = format!("class A:\n    {init}\n");
        assert_eq!(read(&source), [expected], "{source}");
    }
}

#[test]
fn a_class_without_one_takes_its_annotated_names() {
    let source = "class A(NamedTuple):\n    fn: F\n    x = 1\n    last: int = 0\n    a.b: F\n";
    assert_eq!(read(source), ["A(fn, last)"]);
}

#[test]
fn a_class_is_named_by_the_classes_around_it_and_none_is_read_in_a_function() {
    let source = "\
class A:
    if x:
        class B:
            fn: F
    def run(self):
        class C: pass
@deco
class D: pass
def go():
    class E: pass
class : pass
";
    let mut found = read(source);
    found.sort();
    assert_eq!(found, ["A()", "A.B(fn)", "D()"]);
}

#[test]
fn the_first_of_two_classes_of_a_name_is_read_last() {
    let source = "class A:\n    one: F\nclass A:\n    two: F\n";
    assert_eq!(read(source), ["A(two)", "A(one)"]);
}
