//! The Python engine's grammar, its read on the pool, the definitions its
//! walk finds and the names its extraction registers, on the corners of each
//! rule. The expected values are what pass 2 registers for the same sources;
//! `codebase_rag/tests/test_python_engine_definition_props.py` compares the
//! two on every Python source the tests write.

use std::fs;

use tree_sitter::{Node, Tree};

use super::extract::{extract, Definitions, Reading};
use super::literal::Names;
use super::resolve::Layout;
use super::*;
use crate::engine::go::props::{Value, DOCSTRING, IS_EXPORTED, NAME};
use crate::engine::js_ts::resolve::files::Files;
use crate::engine::tests::Scratch;
use crate::trees::tests::rules;
use crate::trees::Preorder;

const MODULE_QN: &str = "proj.m";
const BULLET: char = '\u{2022}';

/// An interpreter that knows one character and one encoding.
pub(super) struct Stub;

impl Names for Stub {
    fn character(&self, name: &str) -> Option<char> {
        (name == "BULLET").then_some(BULLET)
    }
}

impl Interpreter for Stub {
    fn decoded(&self, path: &str, _source: &[u8]) -> Option<Vec<u8>> {
        (path == "asked.py").then(|| b"def told(): pass\n".to_vec())
    }

    fn holds(&self, test: Test, text: &str) -> bool {
        match test {
            Test::Alphanumeric | Test::Identifier => text.chars().all(char::is_alphanumeric),
            Test::Decimal => text.chars().all(char::is_numeric),
        }
    }
}

pub(super) fn parse(source: &str) -> Tree {
    python_parser().unwrap().parse(source, None).unwrap()
}

fn read(source: &str) -> Vec<NodeRow> {
    read_with(source, false)
}

/// `read`, where the run may leave local classes' methods out.
fn read_with(source: &str, no_local_methods: bool) -> Vec<NodeRow> {
    read_file(source, no_local_methods).rows
}

fn read_file(source: &str, no_local_methods: bool) -> PythonFile {
    let trees = rules();
    let walk = WalkRules {
        trees: &trees,
        interface: None,
        library: Library::default(),
        no_local_methods,
        groups: Groups::default(),
    };
    let reading = Reading {
        path: "pkg/m.py",
        rules: &walk,
        interpreter: &Stub,
        mapping: &[],
    };
    let extracted = extract(parse(source).root_node(), source.as_bytes(), &reading);
    let file = PythonFile {
        path: reading.path.to_owned(),
        module_qn: MODULE_QN.to_owned(),
        digest: String::new(),
        rows: Vec::new(),
        exported: None,
        imports: Vec::new(),
        bindings: bindings::ImportTables::default(),
        runtime: None,
        parents: Vec::new(),
        members: Vec::new(),
        pending: Pending::default(),
        folded: Vec::new(),
        invoked: Vec::new(),
        constructors: Vec::new(),
    };
    Unnamed { file, extracted }
        .named(&mut Registry::default(), &Library::default(), true)
        .0
}

/// Each definition's label and its name in the module, in order.
fn names(source: &str) -> Vec<(&'static str, String)> {
    names_of(read(source))
}

fn names_of(rows: Vec<NodeRow>) -> Vec<(&'static str, String)> {
    let mut rows = rows.into_iter();
    let module = rows.next().unwrap();
    assert_eq!(
        (module.label, module.qualified_name.as_str()),
        ("Module", MODULE_QN)
    );
    rows.map(|row| {
        let name = row.qualified_name.strip_prefix("proj.m.").unwrap();
        (row.label, name.to_owned())
    })
    .collect()
}

fn assert_names(source: &str, expected: &[(&'static str, &str)]) {
    let expected: Vec<_> = expected
        .iter()
        .map(|(label, name)| (*label, (*name).to_owned()))
        .collect();
    assert_eq!(names(source), expected, "{source}");
}

fn property(source: &str, name: &str, key: &str) -> Option<Value> {
    let found = read(source)
        .into_iter()
        .find(|row| row.qualified_name == format!("{MODULE_QN}.{name}"))?;
    let value = found
        .properties
        .into_iter()
        .find(|(known, _)| *known == key);
    value.map(|(_, value)| value)
}

#[test]
fn the_methods_of_a_function_s_classes_can_be_left_out() {
    let source = "class A:\n\
                  \x20def kept(self):\n\
                  \x20 class B:\n\
                  \x20  def out(self):\n\
                  \x20   def inner(): pass\n\
                  \x20class C:\n\
                  \x20 def kept(self): pass\n\
                  lazy = lambda: 1\n";

    let found = names_of(read_with(source, true));

    let expected = [
        ("Function", "A.kept.B.out.inner"),
        ("Class", "A"),
        ("Method", "A.kept"),
        ("Class", "A.kept.B"),
        ("Class", "A.C"),
        ("Method", "A.C.kept"),
    ];
    assert_eq!(
        found,
        expected.map(|(label, name)| (label, name.to_owned()))
    );
    assert_eq!(names(source).len(), expected.len() + 1);
}

#[test]
fn every_name_is_the_grammars() {
    let language = language().unwrap();
    for kind in syntax::NODE_KINDS {
        assert_ne!(language.id_for_node_kind(kind, true), 0, "{kind}");
    }
    for token in syntax::TOKENS {
        assert_ne!(language.id_for_node_kind(token, false), 0, "{token}");
    }
    for field in syntax::FIELDS {
        assert!(language.field_id_for_name(field).is_some(), "{field}");
    }
}

#[test]
fn functions_register_before_classes_and_each_class_before_its_methods() {
    assert_names(
        "class A:\n    def m(self):\n        def inner(): pass\n    class B:\n        def k(self): pass\n\ndef f():\n    class C:\n        def j(self): pass\n",
        &[
            ("Function", "A.m.inner"),
            ("Function", "f"),
            ("Class", "A"),
            ("Method", "A.m"),
            ("Class", "A.B"),
            ("Method", "A.B.k"),
            ("Class", "f.C"),
            ("Method", "f.C.j"),
        ],
    );
}

#[test]
fn a_name_taken_again_carries_its_line_and_then_its_column() {
    assert_names(
        "def f(): pass\ndef f(): pass\nif x: f = 1; y = 2\nclass C:\n    def m(self): pass\n    def m(self): pass\n",
        &[
            ("Function", "f"),
            ("Function", "f@2"),
            ("Class", "C"),
            ("Method", "C.m"),
            ("Method", "C.m@6"),
        ],
    );
}

#[test]
fn a_class_keeps_the_plain_name_from_a_function_below_it() {
    assert_names(
        "class C: pass\ndef C(): pass\n",
        &[("Function", "C@2"), ("Class", "C")],
    );
    // A function above the class takes the name as Python binds it first.
    assert_names(
        "def C(): pass\nclass C: pass\n",
        &[("Function", "C"), ("Class", "C@2")],
    );
}

#[test]
fn a_stub_an_implementation_follows_is_none_of_the_files_definitions() {
    let stub = "from typing import overload\n@overload\ndef f(a: int): ...\n";
    assert_names(&format!("{stub}def f(a): pass\n"), &[("Function", "f")]);
    assert_names(stub, &[("Function", "f")]);
}

#[test]
fn a_file_says_where_the_stubs_it_leaves_out_start() {
    let import = "from typing import overload\n";
    let stub = "@overload\ndef f(a: int): ...\n";
    let first = import.len() + stub.find("def").unwrap();
    let source = format!("{import}{stub}{stub}def f(a): pass\n");
    let folded = read_file(&source, false).folded;
    assert_eq!(folded, [first, first + stub.len()]);

    // Stubs that describe no other definition are definitions themselves.
    let folded = read_file(&format!("{import}{stub}{stub}"), false).folded;
    assert!(folded.is_empty(), "{folded:?}");
}

#[test]
fn a_definition_in_a_function_is_not_exported_and_a_listed_private_name_is() {
    let source = "__all__ = ['_b']\ndef a():\n    def c(): pass\ndef _b(): pass\ndef _d(): pass\n";
    for (name, exported) in [("a", true), ("a.c", false), ("_b", true), ("_d", false)] {
        let found = property(source, name, IS_EXPORTED);
        assert_eq!(found, Some(Value::Bool(exported)), "{name}");
    }
}

#[test]
fn a_docstring_is_the_string_a_body_opens_with() {
    for (body, docstring) in [
        ("'''Doc.\n  '''", Some("Doc.")),
        ("x = 1; 'no'", None),
        ("'a' 'b'", None),
        ("''", Some("")),
    ] {
        let expected = docstring.map_or(Value::Null, |text| Value::Text(text.to_owned()));
        let source = format!("def f(): {body}\n");
        assert_eq!(property(&source, "f", DOCSTRING), Some(expected), "{body}");
    }
}

#[test]
fn a_tree_whose_root_is_an_error_has_no_docstring() {
    let docstring = |source| {
        let module = read(source).swap_remove(0).properties.into_iter();
        module.map(|(key, _)| key).any(|key| key == DOCSTRING)
    };
    assert!(docstring("'text'\nx = 1\n"));
    assert!(!docstring("'text'\n'''\\ \\u\\1"));
}

#[test]
fn only_a_class_under_the_flag_itself_is_a_type_checkers() {
    let guarded = |condition: &str| {
        let source = format!("if {condition}:\n    class C: pass\nelse:\n    class D: pass\n");
        assert_eq!(property(&source, "D", props::TYPE_CHECKING_ONLY), None);
        property(&source, "C", props::TYPE_CHECKING_ONLY).is_some()
    };
    assert!(guarded("TYPE_CHECKING"));
    assert!(guarded("typing.TYPE_CHECKING"));
    assert!(!guarded("not TYPE_CHECKING"));
    assert!(!guarded("TYPE_CHECKING.x"));
    assert!(!guarded("x"));
}

/// Every function and class of `root`, asked of every node.
fn every_definition(root: Node<'_>) -> Vec<usize> {
    let kinds = [syntax::FUNCTION_DEFINITION, syntax::CLASS_DEFINITION];
    Preorder::new(root)
        .filter(|node| kinds.contains(&node.kind()))
        .map(|node| node.id())
        .collect()
}

#[test]
fn the_walk_that_skips_expressions_finds_every_definition() {
    let whole = "@d\nclass A(B, m=[c for c in d]):\n    x = {1: lambda: 2}\n    async def f(self, a=(1, 2)): return [a]\n\
                 match x:\n    case A(b=1):\n        def g(): pass\n\
                 with a as b, c:\n    for i in x:\n        while y:\n            def h(): pass\n\
                 try:\n    pass\nexcept* E:\n    def i(): pass\nelse:\n    def j(): pass\nfinally:\n    class K: pass\n";
    let tree = parse(whole);
    assert_eq!(every_definition(tree.root_node()).len(), 7);
    // The same source, cut at every byte and with every byte taken out, which
    // puts definitions inside the nodes the parser recovers.
    for at in 0..whole.len() {
        for source in [
            whole[..at].to_owned(),
            format!("{}{}", &whole[..at], &whole[at + 1..]),
            format!("{}({}", &whole[..at], &whole[at..]),
        ] {
            let tree = parse(&source);
            let found = Definitions::of(tree.root_node(), source.as_bytes());
            let found: Vec<usize> = found.all.iter().map(|found| found.node.id()).collect();
            assert_eq!(found, every_definition(tree.root_node()), "{source}");
        }
    }
}

#[test]
fn the_read_keeps_the_order_and_leaves_out_what_it_cannot_read() {
    let scratch = Scratch::new("python_read");
    fs::write(scratch.0.join("a.py"), "def f(): pass\n").unwrap();
    fs::write(
        scratch.0.join("latin.py"),
        b"# coding: latin-1\ndef \xe9(): pass\n",
    )
    .unwrap();
    fs::write(scratch.0.join("asked.py"), b"# coding: no-such\n").unwrap();
    fs::write(scratch.0.join("refused.py"), b"# coding: no-such\n").unwrap();
    let claims: Vec<Claim> = ["a", "latin", "gone", "asked", "refused"]
        .into_iter()
        .map(|name| Claim {
            path: format!("{name}.py"),
            module_qn: format!("proj.{name}"),
            notebook: false,
        })
        .collect();
    let trees = rules();
    let walk = WalkRules {
        trees: &trees,
        interface: None,
        library: Library::default(),
        no_local_methods: false,
        groups: Groups::default(),
    };

    let (files, layout) = (Files::new(&scratch.0), Layout::default());
    let project = Project {
        name: "proj",
        layout: &layout,
        files: &files,
    };

    let read = |threads| {
        Engine::new(threads)
            .unwrap()
            .python_read(&project, &claims, &walk, &Stub)
    };

    let one = read(1);
    let last = |file: &PythonFile| file.rows.last().unwrap().qualified_name.clone();
    let found: Vec<_> = one.iter().map(|file| file.as_ref().map(last)).collect();
    let expected = [
        Some("proj.a.f"),
        Some("proj.latin.é"),
        None,
        Some("proj.asked.told"),
        None,
    ];
    assert_eq!(found, expected.map(|name| name.map(str::to_owned)));
    let first = one[0].as_ref().unwrap();
    assert_eq!(first.digest, md5_bytes(b"def f(): pass\n"));
    let file_name = (NAME, Value::Text("a.py".to_owned()));
    assert!(first.rows[0].properties.contains(&file_name));
    assert_eq!(read(4), one);
}

/// Nodes the grammar renames (`print`, `match`, a target of `as`), tokens, a
/// missing node, an error and what a repair skips.
const KINDS_OF_ALL_SORTS: &str = "\
@d.e(1)
async def f(a, *b, c: int = 1, **d) -> str:
    print(a, match, type, _)
    match a:
        case {'k': [x, *_]} | P(y=1) as z if z: pass
    with open(a) as (g, h), i as j.k: await g
    return f'{a!r:>{b}}' + \"\\n\" if a else (yield)
class C[T](B, metaclass=M):
    x: 'int' = lambda *a, k=1: {**a, 1: 2}
    try: pass
    except* E as e: raise E from e
type A[T] = list[T]
def (
  ]] = $ 1 +
";

#[test]
fn a_kind_looked_up_by_its_id_is_the_node_s() {
    let tree = parse(KINDS_OF_ALL_SORTS);
    let nodes: Vec<Node<'_>> = Preorder::new(tree.root_node()).collect();
    assert!(nodes.iter().any(Node::is_error));
    assert!(nodes.len() > 200);
    for node in nodes {
        assert_eq!(kind_of(node), node.kind(), "{node:?}");
    }
}
