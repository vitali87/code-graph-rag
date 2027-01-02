//! The type facts, parameters, fields, enum members and constants of small
//! sources (`facts`). The expected values are what Python's pass 2 queues and
//! writes for the same sources;
//! `codebase_rag/tests/test_python_engine_facts.py` compares the two on
//! written and generated repositories.

use std::fs;
use std::time::{Duration, Instant};

use super::*;
use crate::engine::go::facts::PendingFacts;
use crate::engine::go::props::{NodeRow, Value};
use crate::engine::js_ts::facts::{Edge, Groups};
use crate::engine::js_ts::resolve::files::Files;
use crate::engine::py::resolve::{Layout, Project};
use crate::engine::py::stdlib::Library;
use crate::engine::py::tests::Stub;
use crate::engine::py::{python_parser, Claim, PythonFile, WalkRules};
use crate::engine::tests::Scratch;
use crate::engine::Engine;
use crate::trees::tests::rules;

/// The longest value kept, in characters, by the sources' constants.
const LIMIT: usize = 12;
const ALL: Groups = Groups {
    parameters: true,
    fields: true,
    variants: true,
    constants: Some(LIMIT),
    no_local_methods: false,
};
/// How many type parameters a generated function declares, and how many times
/// its return annotation names the last, in quotes and not.
const MANY: usize = 20_000;
/// What reading it may take on a debug build, far past what it takes.
const BUDGET: Duration = Duration::from_secs(10);

/// What the engine reads of `source`, in a folder called `name`, as the
/// module `proj.m`.
fn read(name: &str, source: &str, groups: Groups) -> PythonFile {
    let scratch = Scratch::new(&format!("py-facts-{name}"));
    fs::write(scratch.0.join("m.py"), source).unwrap();
    let trees = rules();
    let walk = WalkRules {
        trees: &trees,
        interface: None,
        library: Library::default(),
        no_local_methods: false,
        groups,
    };
    let (files, layout) = (Files::new(&scratch.0), Layout::default());
    let project = Project {
        name: "proj",
        layout: &layout,
        files: &files,
    };
    let claim = Claim {
        path: "m.py".to_owned(),
        module_qn: "proj.m".to_owned(),
        notebook: false,
    };
    let engine = Engine::new(1).unwrap();
    let mut read = engine.python_read(&project, &[claim], &walk, &Stub);
    read.pop().unwrap().unwrap()
}

/// A property of a member, None for one it has not.
fn property(row: &NodeRow, key: &str) -> Option<Value> {
    let (_, value) = row.properties.iter().find(|(held, _)| *held == key)?;
    Some(value.clone())
}

fn text_of(text: &str) -> Option<Value> {
    Some(Value::Text(text.to_owned()))
}

/// Each member of `source` under `label`: its name past the module's, and
/// its place among its owner's, where it has one.
fn members(name: &str, source: &str, label: &str) -> Vec<(String, Option<usize>)> {
    let found = read(name, source, ALL).members.into_iter();
    found
        .filter(|member| member.row.label == label)
        .map(|member| {
            let named = member.row.qualified_name.strip_prefix("proj.m.");
            let index = match member.edge {
                Edge::Parameter(index) | Edge::Variant(index) => Some(index),
                _ => None,
            };
            (named.unwrap().to_owned(), index)
        })
        .collect()
}

fn names(name: &str, source: &str, label: &str) -> Vec<String> {
    let found = members(name, source, label).into_iter();
    found.map(|(name, _)| name).collect()
}

/// The facts held of the definition `definition` of `source`.
fn facts(name: &str, source: &str, definition: &str) -> TypeFacts {
    let found = read(name, source, Groups::default()).pending.type_facts;
    let of = |held: &PendingFacts| held.qualified_name == format!("proj.m.{definition}");
    found.into_iter().find(of).unwrap().facts
}

fn span(text: &str, row: usize, column: usize) -> Option<Span> {
    Some(Span {
        text: text.to_owned(),
        row,
        column,
    })
}

#[test]
fn the_grammar_has_none_of_the_other_languages_kinds() {
    let parser = python_parser().unwrap();
    let language = parser.language().unwrap();
    // `parameter` is a supertype of Python's, which no node is.
    let in_trees = |kind: &str| {
        let id = language.id_for_node_kind(kind, true);
        id != 0 && language.node_kind_is_visible(id)
    };
    for kind in OTHER_LANGUAGES_KINDS {
        assert!(!in_trees(kind), "{kind}");
    }
    assert!(in_trees(py::CONSTRAINED_TYPE));
}

#[test]
fn a_function_has_one_type_for_each_parameter() {
    let source = "def f(self, a: int, /, b: 'B' = 1, *c: C, d=2, **e) -> dict[str, D]: ...\n";

    let found = facts("each", source, "f");

    assert_eq!(found.return_type.as_deref(), Some("dict[str, D]"));
    assert_eq!(found.return_span, span("dict[str, D]", 0, 55));
    let types = ["", "int", "'B'", "C", "", ""].map(str::to_owned);
    assert_eq!(found.param_types, Some(types.to_vec()));
    let spans = [
        None,
        span("int", 0, 15),
        span("'B'", 0, 26),
        span("C", 0, 39),
        None,
        None,
    ];
    assert_eq!(found.param_spans, Some(spans.to_vec()));
}

#[test]
fn nothing_is_held_of_what_has_no_parameters_and_no_annotations() {
    let source = "def f(): ...\nclass A: pass\n";

    let pending = read("nothing", source, Groups::default()).pending;

    assert!(pending.type_facts.is_empty());
}

#[test]
fn a_type_parameter_in_scope_is_blanked_in_place() {
    let source = "class A[T: int]:\n\
                  \x20def f[Ts](self, a: list[T], b: a.T, c: Ts) -> dict[T, U]: ...\n";

    let found = facts("scope", source, "A.f");

    assert_eq!(found.return_type.as_deref(), Some("dict[T, U]"));
    assert_eq!(found.return_span, span("dict[ , U]", 1, 47));
    let spans = [
        None,
        span("list[ ]", 1, 20),
        span("a.T", 1, 32),
        span("  ", 1, 40),
    ];
    assert_eq!(found.param_spans, Some(spans.to_vec()));
}

#[test]
fn so_is_one_in_quotes_but_as_a_part_of_a_dotted_name() {
    let of = |annotation: &str| {
        let source = format!("def f[T, é](a: {annotation}): ...\n");
        let span = facts("quotes", &source, "f").param_spans.unwrap().remove(0);
        span.unwrap().text
    };

    assert_eq!(of("'T | xT | T1 | 1T'"), "'  | xT | T1 | 1 '");
    assert_eq!(
        of("'a.T | T.b | a . T | T\t. b'"),
        "'a.T | T.b | a . T | T\t. b'"
    );
    assert_eq!(of("'é | éT | 1é'"), "'   | éT | 1  '");
    assert_eq!(of("'''\nT\n'''"), "'''\n \n'''");
    assert_eq!(of("'a' 'T'"), "'a' ' '");
}

#[test]
fn many_type_parameters_take_no_time() {
    let declared: Vec<String> = (0..MANY).map(|n| format!("T{n}")).collect();
    let used = format!("T{}, 'T{}', ", MANY - 1, MANY - 1).repeat(MANY);
    let source = format!("def f[{}](a) -> t[{used}]: ...\n", declared.join(", "));

    let started = Instant::now();
    let found = facts("many", &source, "f").return_span.unwrap();

    assert!(started.elapsed() < BUDGET, "{:?}", started.elapsed());
    assert!(!found.text.contains('T'));
}

#[test]
fn a_method_s_receiver_is_no_parameter() {
    let source = "class A:\n\
                  \x20def f(self, a): ...\n\
                  \x20@classmethod\n\
                  \x20def g(cls, *a): ...\n\
                  \x20@staticmethod\n\
                  \x20def h(self, a): ...\n\
                  \x20def i(this, self): ...\n\
                  def j(self): ...\n";

    let found = members("receiver", source, "Parameter");

    let expected = [
        ("j.0", 0),
        ("A.f.0", 0),
        ("A.g.0", 0),
        ("A.h.0", 0),
        ("A.h.1", 1),
        ("A.i.0", 0),
        ("A.i.1", 1),
    ];
    let expected = expected.map(|(name, index)| (name.to_owned(), Some(index)));
    assert_eq!(found, expected);
}

#[test]
fn a_parameter_says_its_type_and_whether_it_has_a_star() {
    let source = "def f(a, *b: int, c: 'C' = 1, **d): ...\n";

    let file = read("says", source, ALL);

    let said: Vec<_> = file
        .members
        .iter()
        .map(|member| {
            let of = |key| property(&member.row, key);
            (of("name"), of("type_name"), of("is_variadic"))
        })
        .collect();
    let flag = |held: bool| Some(Value::Bool(held));
    let expected = [
        (text_of("a"), None, flag(false)),
        (text_of("b"), text_of("int"), flag(true)),
        (text_of("c"), text_of("'C'"), flag(false)),
        (text_of("d"), None, flag(true)),
    ];
    assert_eq!(said, expected);
    let queued = file.pending.parameter_types.into_iter();
    let queued: Vec<_> = queued.map(|held| held.type_name).collect();
    assert_eq!(queued, ["int", "'C'"]);
}

#[test]
fn a_class_declares_what_its_body_and_its_methods_assign() {
    let source = "class A:\n\
                  \x20x: int = 1\n\
                  \x20a, (b, c) = d\n\
                  \x20[g, h] = d\n\
                  \x20__slots__ = ('s', f't')\n\
                  \x20if x: y = 1\n\
                  \x20def f(self):\n\
                  \x20 self.p = self.x = 1\n\
                  \x20 for _ in x: self.q: int = 2\n\
                  \x20 self.r, other.u = 1, 2\n\
                  \x20 self.s.v = self.w[0] = 3\n\
                  \x20 def g(self): self.z = 1\n";

    let found = names("fields", source, "Field");

    let expected = ["x", "a", "s", "t", "p", "r", "q"];
    assert_eq!(found, expected.map(|name| format!("A.{name}")));
}

#[test]
fn an_enum_s_members_are_what_its_body_assigns() {
    let source = "from enum import Enum, nonmember\n\
                  import functools as ft\n\
                  class A(Enum):\n\
                  \x20_ignore_ = 'no, nor'\n\
                  \x20X = Y = 1\n\
                  \x20a, [b], c = 1, 2, 3\n\
                  \x20X = 2\n\
                  \x20Z: int\n\
                  \x20no = nor = 4\n\
                  \x20__p = _order_ = 5\n\
                  \x20_q = __r__ = 6\n\
                  \x20f = lambda: 1\n\
                  \x20g = property(f)\n\
                  \x20h = nonmember(1)\n\
                  \x20i = ft.cached_property(f)\n\
                  \x20j = other.property(f)\n";

    let found = members("members", source, "EnumVariant");

    let expected = ["X", "Y", "a", "c", "_q", "j"].into_iter().enumerate();
    let expected: Vec<_> = expected
        .map(|(index, name)| (format!("A.{name}"), Some(index)))
        .collect();
    assert_eq!(found, expected);
}

#[test]
fn a_class_of_no_enum_base_has_no_members() {
    let source = "from other import Enum\n\
                  import enum as e\n\
                  class Flag: X = 1\n\
                  class A(Enum): X = 1\n\
                  class B(Flag): X = 1\n\
                  class C(int, e.Flag): X = 1\n\
                  class D(C): X = 1\n";

    assert_eq!(names("no-enum", source, "EnumVariant"), ["C.X"]);
}

#[test]
fn a_module_s_constants_are_in_capitals_or_final() {
    let source = "MAX = 1\n\
                  _A = B1 = 2\n\
                  C, D = 3\n\
                  low = 4\n\
                  e: Final = 5\n\
                  f: t.Final[int] = 6\n\
                  g: 'Final' = 7\n\
                  h: x.Finally = 8\n\
                  __J__: Final = 9\n\
                  K: str\n\
                  if MAX: L = 1\n\
                  class M: N = 1\n";

    let found = names("constants", source, "Constant");

    assert_eq!(found, ["MAX", "B1", "e", "f", "K"]);
}

#[test]
fn a_constant_s_value_is_kept_whole_or_not_at_all() {
    let source = "A = 'éééééééééé'\nB = 'ééééééééééé'\nC: Final[ int ] = 1\nD: int\n";

    let file = read("values", source, ALL);

    let said: Vec<_> = file
        .members
        .iter()
        .map(|member| {
            let of = |key| property(&member.row, key);
            (of("value"), of("type_name"))
        })
        .collect();
    let expected = [
        (text_of("'éééééééééé'"), None),
        (None, None),
        (text_of("1"), text_of("int")),
        (None, text_of("int")),
    ];
    assert_eq!(said, expected);
}

#[test]
fn a_group_that_is_off_declares_nothing() {
    let source = "from enum import Enum\nMAX = 1\nclass A(Enum):\n X = 1\n def f(self, a): ...\n";
    let labels = |groups: Groups| -> Vec<&str> {
        let members = read("groups", source, groups).members.into_iter();
        members.map(|member| member.row.label).collect()
    };
    let none = Groups::default();

    assert!(labels(none).is_empty());
    let parameters = Groups {
        parameters: true,
        ..none
    };
    assert_eq!(labels(parameters), ["Parameter"]);
    let fields = Groups {
        fields: true,
        ..none
    };
    assert_eq!(labels(fields), ["Field"]);
    let variants = Groups {
        variants: true,
        ..none
    };
    assert_eq!(labels(variants), ["EnumVariant"]);
    let constants = Groups {
        constants: Some(LIMIT),
        ..none
    };
    assert_eq!(labels(constants), ["Constant"]);
}

#[test]
fn what_declares_a_member_is_named_as_the_file_names_it() {
    let source = "MAX = 1\ndef f(a):\n class B:\n  x = 1\n  def g(self, b): self.y = b\n";

    let file = read("owners", source, ALL);

    let owners = file.members.iter();
    let mut owners: Vec<_> = owners
        .map(|member| (member.owner_label, member.owner_qn.as_str()))
        .collect();
    owners.sort_unstable();
    let expected = [
        ("Class", "proj.m.f.B"),
        ("Class", "proj.m.f.B"),
        ("Function", "proj.m.f"),
        ("Method", "proj.m.f.B.g"),
        ("Module", "proj.m"),
    ];
    assert_eq!(owners, expected);
}
