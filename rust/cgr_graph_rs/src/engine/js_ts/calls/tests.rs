//! The types of callers' variables on small projects: what a receiver reads
//! at one place of its source, by the caller's kind and the name.
//! `codebase_rag/tests/test_js_ts_engine_types.py` holds the same answers to
//! Python's on every JS/TS source the tests write and on generated ones.

use std::collections::HashMap;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::Arc;
use std::time::{Duration, Instant};

use super::file::{Arena, Store};
use super::nodes::{preorder, CALLABLES};
use super::reach::{guarded_regions, write_reach};
use super::view::{method_parts, Facts, Linked, ModuleTables};
use super::{file::File, CallerNode, CallerTypes};
use crate::engine::go::extract::text;
use crate::engine::js_ts::extract::kind_in;
use crate::engine::js_ts::facts::Groups;
use crate::engine::js_ts::fold::tests::filled;
use crate::engine::js_ts::{Grammar, Parsers};
use crate::engine::tests::Scratch;
use crate::engine::Engine;

/// What typing one adversarial file may take on a debug build, far past
/// what it takes.
const BUDGET: Duration = Duration::from_secs(20);
const CLASSES: &str = "class Lid { seal() {} }\nclass Box { lid() { return new Lid(); } }\n";
const LIBRARY: &str = "\
export class Lid {}
export class Box {
  static it: Box;
  static create(): Box { return new Box(); }
  static cached() { if (!Box.it) { Box.it = new Box(); } return Box.it; }
  static made() { const made = new Box(); return made; }
  static either(k: number) { if (k) { return new Lid(); } return new Box(); }
  static called() { return (() => { return new Lid(); })(); }
  self() { return this; }
}
export default class Shelf {}
export function boxed(): Box { return new Box(); }
export function* each(): Generator<Box> {}
";

/// A project on the disk and what its fold leaves for the calls.
struct Project {
    scratch: Scratch,
    linked: Linked,
    sources: HashMap<String, String>,
}

impl Project {
    fn new(name: &str, files: &[(&str, &str)]) -> Project {
        let scratch = Scratch::new(name);
        let nothing = (Vec::new(), Vec::new());
        let (index, folded, private) =
            filled(&scratch, files, nothing, (Groups::default(), true), |_| {});
        let linked = Linked {
            root: scratch.0.clone(),
            index,
            modules: ModuleTables::of(&folded),
            private,
            missing: Default::default(),
        };
        let sources = files
            .iter()
            .map(|(path, source)| {
                let stem = path.rsplit_once('.').unwrap().0;
                let module_qn = format!("proj.{}", stem.replace('/', "."));
                (module_qn, (*source).to_owned())
            })
            .collect();
        Project {
            scratch,
            linked,
            sources,
        }
    }

    /// The types of the function `name` names in the module.
    fn typed(&self, module_qn: &str, name: &str, facts: &Facts) -> CallerTypes {
        let source = &self.sources[module_qn];
        let caller = caller(source, name);
        let asked = [(module_qn.to_owned(), vec![caller])];
        let mut found = Engine::new(1)
            .unwrap()
            .js_ts_local_types(&self.linked, facts, &asked);
        found
            .remove(0)
            .remove(0)
            .expect("the caller is in the file")
    }

    /// The class a receiver has in a function where the source holds
    /// `read`, which starts with the receiver's name: the innermost
    /// stretch's around it, else the function's one type.
    fn class_at(&self, module_qn: &str, name: &str, read: &str) -> Option<String> {
        let found = self.typed(module_qn, name, &Facts::default());
        class_at(&found, &self.sources[module_qn], read)
    }
}

fn class_at(found: &CallerTypes, source: &str, read: &str) -> Option<String> {
    assert_eq!(source.matches(read).count(), 1, "{read} is written once");
    let at = source.find(read).unwrap();
    let variable = read.split('.').next().unwrap();
    let span = found
        .spans
        .iter()
        .filter(|(start, end, name, _)| name == variable && *start <= at && at < *end)
        .min_by_key(|(start, end, _, _)| end - start);
    match span {
        Some((_, _, _, class)) => Some(class.clone()).filter(|class| !class.is_empty()),
        None => found.types.get(variable).cloned(),
    }
}

/// The callable of a source that a declaration, a method or a variable
/// names `name`; the whole module for none.
fn caller(source: &str, name: &str) -> CallerNode {
    let tree = Parsers::default()
        .of(Grammar::TypeScript)
        .unwrap()
        .parse(source, None)
        .unwrap();
    let node = preorder(tree.root_node())
        .find(|node| {
            let holder = if node.kind() == "arrow_function" {
                node.parent().unwrap()
            } else {
                *node
            };
            kind_in(*node, &CALLABLES)
                && holder
                    .child_by_field_name("name")
                    .is_some_and(|held| text(held, source.as_bytes()) == name)
        })
        .unwrap_or(tree.root_node());
    (node.start_byte(), node.end_byte(), node.kind().to_owned())
}

/// What each `(read, class)` of a function `f` of one file reads.
fn assert_reads(name: &str, source: &str, reads: &[(&str, Option<&str>)]) {
    let source = format!("{CLASSES}{source}");
    let project = Project::new(name, &[("a.ts", &source)]);
    let found = project.typed("proj.a", "f", &Facts::default());
    for (read, class) in reads {
        assert_eq!(
            class_at(&found, &source, read).as_deref(),
            *class,
            "{read} in {source}: {found:?}"
        );
    }
}

const BOX: Option<&str> = Some("proj.a.Box");
const LID: Option<&str> = Some("proj.a.Lid");

#[test]
fn a_variable_has_the_class_it_is_declared_or_constructed_as() {
    assert_reads(
        "types-declared",
        "interface Opener { open(): Lid }\nfunction f(a: Opener, b: Lid) {\n\
         let c: Lid; const d = new Box(), e = (new Lid() as unknown)!;\n\
         a.x(); b.x(); c.x(); d.x(); e.x(); }\n",
        &[
            ("a.x", Some("proj.a.Opener")),
            // A parameter's class is what its callers pass, not its type.
            ("b.x", None),
            ("c.x", LID),
            ("d.x", BOX),
        ],
    );
}

#[test]
fn a_loop_variable_has_the_class_of_the_containers_elements() {
    assert_reads(
        "types-loops",
        "function f(k) {\nconst boxes: Box[] = k, lids = new Set<Lid>();\n\
         for (const a of boxes) { a.x(); }\nfor (const b of [new Lid()]) { b.x(); }\n\
         for (const c in boxes) { c.x(); }\nfor (const [d] of boxes) { d.x(); } }\n",
        &[("a.x", BOX), ("b.x", LID), ("c.x", None), ("d.x", None)],
    );
}

#[test]
fn each_blocks_declaration_holds_in_its_block() {
    assert_reads(
        "types-blocks",
        "function f(k) {\nswitch (k) {\n case 1: { const a = new Box(); a.one(); break; }\n\
         case 2: { const a = new Lid(); a.two(); } }\n\
         let b = new Box();\n{ let b = new Lid(); b.one(); }\nb.two();\n\
         if (k) { var c = new Box(); c.one(); }\nc.two(); }\n",
        &[
            ("a.one", BOX),
            ("a.two", LID),
            ("b.one", LID),
            ("b.two", BOX),
            ("c.one", BOX),
            ("c.two", BOX),
        ],
    );
}

#[test]
fn a_write_that_may_be_skipped_leaves_the_class_unknown_after_it() {
    assert_reads(
        "types-writes",
        "function f(k) {\nlet a = new Box();\nif (k) { a = new Lid(); a.one(); }\na.two();\n\
         let b = new Box();\nb = new Lid();\nb.one();\n\
         let c = new Box();\nk && (c = new Lid());\nc.one();\n\
         let d = new Box();\nd = k();\nd.one(); }\n",
        &[
            ("a.one", LID),
            ("a.two", None),
            ("b.one", LID),
            ("c.one", None),
            ("d.one", None),
        ],
    );
}

#[test]
fn a_test_narrows_the_code_it_guards() {
    assert_reads(
        "types-narrowed",
        "function f(a, b, c, d) {\nif (a instanceof Box) { a.one(); } else { a.two(); }\n\
         if (!(b instanceof Box)) { b.one(); return; }\nb.two();\n\
         c instanceof Lid && c.one();\n\
         if (d instanceof Box) { d = new Lid(); d.one(); } }\n",
        &[
            ("a.one", BOX),
            ("a.two", None),
            ("b.one", None),
            ("b.two", BOX),
            ("c.one", LID),
        ],
    );
}

#[test]
fn a_nested_function_reads_the_variables_around_it() {
    let source = format!(
        "{CLASSES}function outer(k) {{\n  const a = new Box(), b = new Box();\n\
         let c = new Box();\n  c = new Lid();\n  if (k) {{ const d = new Box(); }}\n\
         function inner(b) {{ a.x(); b.x(); c.x(); d.x(); }}\n\
         class a {{ m() {{ a.y(); }} }}\n}}\n"
    );
    let project = Project::new("types-captured", &[("a.ts", &source)]);

    assert_eq!(project.class_at("proj.a", "inner", "a.x").as_deref(), BOX);
    // Its own parameter, a variable of two classes, and another block's.
    assert_eq!(project.class_at("proj.a", "inner", "b.x"), None);
    assert_eq!(project.class_at("proj.a", "inner", "c.x"), None);
    assert_eq!(project.class_at("proj.a", "inner", "d.x"), None);
    // The class around the method takes the name.
    assert_eq!(project.class_at("proj.a", "m", "a.y"), None);
}

#[test]
fn a_call_has_the_class_its_callable_returns() {
    let reads = [
        ("a.x", Some("proj.lib.Box")),
        ("b.x", Some("proj.lib.Box")),
        ("c.x", Some("proj.lib.Box")),
        ("e.x", Some("proj.lib.Lid")),
        ("g.x", Some("proj.lib.Box")),
        ("i.x", None),
        ("j.x", Some("proj.lib.Shelf")),
    ];
    let source = "\
import Shelf, { Box, Lid, boxed, each } from './lib';
async function f(k) {
  const a = Box.create(), b = Box.cached(), c = Box.made(), e = Box.called();
  let g = new Lid();
  g = boxed();
  g.x();
  let i = new Lid();
  i = each();
  i.x();
  const j = new Shelf();
  a.x(); b.x(); c.x(); e.x(); j.x();
}
";
    let project = Project::new("types-calls", &[("lib.ts", LIBRARY), ("a.ts", source)]);
    let found = project.typed("proj.a", "f", &Facts::default());

    for (read, class) in reads.iter().filter(|(read, _)| source.contains(read)) {
        assert_eq!(class_at(&found, source, read).as_deref(), *class, "{read}");
    }
    let either =
        "import { Box } from './lib';\nfunction f(k) { const d = Box.either(k); d.x(); }\n";
    let project = Project::new("types-either", &[("lib.ts", LIBRARY), ("a.ts", either)]);
    // It returns no one class, so the call names none.
    assert_eq!(project.class_at("proj.a", "f", "d.x"), None);
}

#[test]
fn a_functions_variable_is_called_as_what_it_holds_there() {
    assert_reads(
        "types-factories",
        "function f(k) {\nlet make = () => new Box();\nlet a;\na = make();\na.one();\n\
         make = () => new Lid();\na = make();\na.two();\n\
         function made() { return new Lid(); }\nlet b;\nb = made();\nb.one(); }\n",
        &[("a.one", BOX), ("a.two", LID), ("b.one", LID)],
    );
}

#[test]
fn the_compilers_class_of_an_expression_comes_before_the_sources() {
    let source = format!("{CLASSES}function f(k) {{ const a = k(); a.x(); }}\n");
    let project = Project::new("types-compiler", &[("a.ts", &source)]);
    let line = source.lines().nth(2).unwrap();
    let facts = Facts {
        expression_types: HashMap::from([(
            ("a.ts".to_owned(), 3, line.find("k()").unwrap()),
            "proj.a.Lid".to_owned(),
        )]),
    };

    let read = |facts: &Facts| class_at(&project.typed("proj.a", "f", facts), &source, "a.x");

    assert_eq!(read(&facts).as_deref(), LID);
    // The source alone tells only what it calls.
    assert_eq!(read(&Facts::default()).as_deref(), Some("k"));
}

#[test]
fn a_caller_or_a_file_the_run_does_not_hold_has_no_answer() {
    let project = Project::new("types-missing", &[("a.ts", CLASSES), ("b.py", "x = 1\n")]);
    let whole = (0, CLASSES.len(), "program".to_owned());
    let asked = [
        (
            "proj.a".to_owned(),
            vec![whole.clone(), (0, 1, "program".to_owned())],
        ),
        ("proj.b".to_owned(), vec![whole.clone()]),
        ("proj.gone".to_owned(), vec![whole.clone()]),
    ];
    let engine = Engine::new(1).unwrap();

    let found = engine.js_ts_local_types(&project.linked, &Facts::default(), &asked);

    assert_eq!(
        found,
        [
            vec![Some(CallerTypes::default()), None],
            vec![None],
            vec![None]
        ]
    );
    std::fs::remove_file(project.scratch.0.join("a.ts")).unwrap();
    let found = engine.js_ts_local_types(&project.linked, &Facts::default(), &asked[..1]);
    assert_eq!(found, [vec![None, None]]);
}

#[test]
fn a_file_of_nested_and_repeated_functions_is_typed_in_time() {
    const DEEP: usize = 60;
    const WIDE: usize = 400;
    let mut source = CLASSES.to_owned();
    source.push_str("function f(k) {\nlet a = new Box();\n");
    source.push_str(&"if (k) { a = new Lid(); a.x();\n".repeat(WIDE));
    source.push_str(&"}".repeat(WIDE));
    source.push_str(&"a = new Box(); k(() => { a.y(); });\n".repeat(WIDE));
    source.push_str("}\n");
    source.push_str(&"function g() { let a = new Box(); a = new Lid();\n".repeat(DEEP));
    source.push_str(&"}".repeat(DEEP));
    let project = Project::new("types-budget", &[("a.ts", &source)]);
    let tree = Parsers::default()
        .of(Grammar::TypeScript)
        .unwrap()
        .parse(&source, None)
        .unwrap();
    let callers: Vec<CallerNode> = preorder(tree.root_node())
        .filter(|node| kind_in(*node, &CALLABLES))
        .map(|node| (node.start_byte(), node.end_byte(), node.kind().to_owned()))
        .collect();
    let asked = [("proj.a".to_owned(), callers)];

    let started = Instant::now();
    let found =
        Engine::new(1)
            .unwrap()
            .js_ts_local_types(&project.linked, &Facts::default(), &asked);
    let elapsed = started.elapsed();

    assert_eq!(found[0].len(), WIDE + DEEP + 3);
    assert!(found[0].iter().all(Option::is_some));
    assert!(elapsed < BUDGET, "{elapsed:?}");
}

/// What `read` says of the node of a source whose text is `written`.
fn with_node<R>(
    source: &str,
    written: &str,
    read: impl for<'t> FnOnce(&File<'t>, tree_sitter::Node<'t>) -> R,
) -> R {
    static MADE: AtomicUsize = AtomicUsize::new(0);
    let made = MADE.fetch_add(1, Ordering::Relaxed);
    let scratch = Scratch::new(&format!("types-node-{made}"));
    std::fs::write(scratch.0.join("a.ts"), source).unwrap();
    let store = Store::new(&scratch.0);
    let held = store.read("a.ts", Grammar::TypeScript).unwrap();
    let file = File::new(&held, "a.ts", "proj.a", Grammar::TypeScript, true);
    let node = preorder(file.root)
        .find(|node| text(*node, source.as_bytes()) == written)
        .expect("the source holds it");
    read(&file, node)
}

/// The stretches after the write `a = 1` as the source reads there.
fn reached(source: &str) -> Vec<(String, bool)> {
    with_node(source, "a = 1", |file, write| {
        write_reach(file, write, source.len())
            .into_iter()
            .map(|reach| {
                let there = source[reach.start..reach.end].trim();
                (there.to_owned(), reach.is_certain)
            })
            .collect()
    })
}

#[test]
fn a_write_reaches_to_where_it_may_not_have_run() {
    let certain = |text: &str| (text.to_owned(), true);
    let unsure = |text: &str| (text.to_owned(), false);

    assert_eq!(reached("a = 1; b"), [certain("; b")]);
    assert_eq!(reached("if (a = 1) c; b"), [certain(") c; b")]);
    assert_eq!(
        reached("if (k) { a = 1; c } b"),
        [certain("; c }"), unsure("b")]
    );
    assert_eq!(reached("k && (a = 1); b"), [certain(")"), unsure("; b")]);
    assert_eq!(
        reached("while (k) { a = 1; } b"),
        [certain("; }"), unsure("b")]
    );
    assert_eq!(
        reached("switch (k) { case 1: a = 1; case 2: c } b"),
        [certain(";"), unsure("case 2: c } b")]
    );
    assert_eq!(
        reached("switch (k) { case 1: a = 1; break; case 2: c } b"),
        [certain("; break;"), unsure("b")]
    );
    assert_eq!(
        reached("try { a = 1; } finally {} b"),
        [certain("; } finally {} b")]
    );
}

/// The code that runs only when `k instanceof B` holds, as written.
fn guarded(source: &str) -> Vec<String> {
    with_node(source, "k instanceof B", |file, test| {
        guarded_regions(file, test)
            .into_iter()
            .map(|(start, end)| source[start..end].trim().to_owned())
            .collect()
    })
}

#[test]
fn a_tests_truth_is_followed_to_the_branch_it_decides() {
    let none: [&str; 0] = [];

    assert_eq!(guarded("if (k instanceof B) { x } else { y }"), ["{ x }"]);
    assert_eq!(
        guarded("if (!(k instanceof B)) { x } else { y }"),
        ["else { y }"]
    );
    assert_eq!(guarded("{ if (!(k instanceof B)) { return } z }"), ["z }"]);
    assert_eq!(guarded("{ if (!(k instanceof B)) { x } z }"), none);
    assert_eq!(guarded("k instanceof B && x"), ["&& x"]);
    assert_eq!(guarded("k instanceof B || x"), none);
    assert_eq!(
        guarded("if (!(k instanceof B) || c) { x } else { y }"),
        ["|| c", "else { y }"]
    );
    assert_eq!(guarded("k instanceof B ? x : y"), ["x"]);
    assert_eq!(guarded("f(k instanceof B) ? x : y"), none);
}

#[test]
fn a_store_gives_a_file_read_before_again() {
    let scratch = Scratch::new("types-store");
    std::fs::write(scratch.0.join("a.ts"), CLASSES).unwrap();
    let store = Store::new(&scratch.0);

    let first = store.read("a.ts", Grammar::TypeScript).unwrap();
    std::fs::write(scratch.0.join("a.ts"), "").unwrap();
    let again = store.read("a.ts", Grammar::TypeScript).unwrap();

    assert!(Arc::ptr_eq(&first, &again));
    assert!(store.read("b.ts", Grammar::TypeScript).is_none());
}

#[test]
fn an_arena_keeps_each_value_where_it_is() {
    let arena: Arena<Box<usize>> = Arena::default();
    let first = arena.keep(Box::new(0));
    let second = arena.keep(Box::new(1));
    assert_eq!((**first, **second), (0, 1));
}

#[test]
fn a_methods_name_is_taken_apart() {
    assert_eq!(
        method_parts("proj.a.Box.lid"),
        Some(("proj.a", "Box", "lid"))
    );
    assert_eq!(method_parts("Box.lid"), None);
    assert_eq!(method_parts("lid"), None);
}
