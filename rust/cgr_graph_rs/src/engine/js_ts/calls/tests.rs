//! The types of callers' variables on small projects: what a receiver reads
//! at one place of its source, by the caller's kind and the name; and the
//! getters and setters their member accesses run, what their calls resolve
//! to and the edges a whole file writes.
//! `codebase_rag/tests/test_js_ts_engine_recorded.py` holds the same answers
//! to Python's, recorded on written and on generated sources.

use std::collections::HashMap;
use std::convert::Infallible;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::Arc;
use std::time::{Duration, Instant};

use super::asked::{AccessorCaller, CallerNode, CallsQuery, NameQuery};
use super::edges::{CallEdges, Edge};
use super::file::{Arena, Store};
use super::flow::Flows;
use super::mro::linearized;
use super::nodes::{preorder, CALLABLES};
use super::reach::{guarded_regions, write_reach};
use super::resolver::{Receiver, Resolved, Verdict};
use super::view::{method_parts, Facts, Linked, ModuleTables};
use super::walk::FileEdges;
use super::{file::File, CallerTypes};
use crate::engine::generics::{applied, is_name, type_text};
use crate::engine::go::calls::{Property, Row};
use crate::engine::go::extract::text;
use crate::engine::js_ts::extract::kind_in;
use crate::engine::js_ts::facts::Groups;
use crate::engine::js_ts::fold::tests::filled;
use crate::engine::js_ts::{Grammar, HeldBytes, Parsers, Sources};
use crate::engine::md5_bytes;
use crate::engine::merge::Label;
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
        let (index, folded, private) = filled(&scratch, files, nothing, Groups::default(), |_| {});
        let linked = Linked {
            root: scratch.0.clone(),
            sources: Arc::default(),
            project_name: "proj".to_owned(),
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
         const g: Box | null = k();\n\
         a.x(); b.x(); c.x(); d.x(); e.x(); g.x(); }\n",
        &[
            ("a.x", Some("proj.a.Opener")),
            // A parameter's class is what its callers pass, not its type.
            ("b.x", None),
            ("c.x", LID),
            ("d.x", BOX),
            ("g.x", BOX),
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
fn a_loop_over_unlike_or_unknown_elements_types_nothing() {
    assert_reads(
        "types-unlike",
        "function load(): Lid[] { return JSON.parse('[]'); }\nfunction f(k) {\n\
         const load = (): Box[] => JSON.parse('[]');\nconst boxes: Box[] = k, item: Lid = k;\n\
         for (const a of [new Box(), new Lid()]) { a.x(); }\n\
         for (const b of [new Box(), k]) { b.x(); }\n\
         for (const item of k) { item.one(); }\n\
         for (const item of boxes) { item.two(); }\nitem.three();\n\
         for (const c of load()) { c.x(); } }\n",
        &[
            ("a.x", None),
            ("b.x", None),
            // The loop's own variable, not the one around it.
            ("item.one", None),
            ("item.two", BOX),
            ("item.three", LID),
            // Two functions of the name.
            ("c.x", None),
        ],
    );
}

#[test]
fn many_loops_each_over_the_last_ones_variable_are_typed_without_a_call_per_loop() {
    const DEPTH: usize = 501;
    let own: String = (1..=DEPTH)
        .rev()
        .map(|at| format!("{{ let v{at} = new Lid(); }}\n"))
        .collect();
    let loops: String = (1..=DEPTH)
        .map(|at| format!("for (const v{at} of v{}) {{\n", at - 1))
        .collect();
    let source = format!(
        "function f(k) {{\nlet v0: Box[] = k;\n{own}{loops}v1.x(); v{DEPTH}.x();\n{}}}\n",
        "}\n".repeat(DEPTH)
    );

    // An element of no container has no elements of a type of their own.
    let last = format!("v{DEPTH}.x");
    assert_reads("types-loop-chain", &source, &[("v1.x", BOX), (&last, None)]);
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
        ..Facts::default()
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
    let sources = Sources::new();
    let store = Store::new(&scratch.0, &sources);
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
fn a_store_reads_the_bytes_the_run_holds() {
    let scratch = Scratch::new("types-store-held");
    std::fs::write(scratch.0.join("a.ts"), "").unwrap();
    let held: HeldBytes = Arc::new(CLASSES.as_bytes().to_vec());
    let sources = Sources::from([("a.ts".to_owned(), held)]);

    let read = Store::new(&scratch.0, &sources).read("a.ts", Grammar::TypeScript);

    assert_eq!(read.unwrap().bytes, CLASSES.as_bytes());
}

#[test]
fn a_store_gives_a_file_read_before_again() {
    let scratch = Scratch::new("types-store");
    std::fs::write(scratch.0.join("a.ts"), CLASSES).unwrap();
    let sources = Sources::new();
    let store = Store::new(&scratch.0, &sources);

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

const ACCESSORS: &str = "\
class Lid { get size() { return 1; } set last(k) {} static get size() { return 0; } }
class Box { get size() { return 1; } set size(k) {} get last() { return 1; } }
class Low extends Box { get last() { return 2; } static set last(k) {} }
";

/// A caller by its node: a function when `class` is none, else a member of
/// the class, whose types are asked for.
fn accessor_caller(node: CallerNode, name: &str, class: Option<&str>) -> AccessorCaller {
    AccessorCaller {
        node,
        qualified_name: format!("proj.a.{name}"),
        class_context: class.map(|class| format!("proj.a.{class}")),
        include_root: false,
        is_typed: true,
    }
}

impl Project {
    /// What the caller's accesses run in `proj.a`: each access as written, a
    /// colon and the accessor's name after the module's, `*` after one of
    /// several.
    fn uses(&self, caller: AccessorCaller, facts: &Facts) -> Vec<String> {
        let source = &self.sources["proj.a"];
        let asked = [("proj.a".to_owned(), vec![caller])];
        let mut found = Engine::new(1)
            .unwrap()
            .js_ts_accessor_uses(&self.linked, facts, &asked);
        let uses = found.remove(0).remove(0);
        uses.expect("the caller is in the file")
            .into_iter()
            .map(|found| {
                assert_eq!(found.label, Label::Method);
                format!(
                    "{}: {}{}",
                    &source[found.start..found.end],
                    found.target.trim_start_matches("proj."),
                    if found.is_overload { "*" } else { "" }
                )
            })
            .collect()
    }
}

/// What the function `f` of one file runs.
fn assert_uses(name: &str, source: &str, uses: &[&str]) {
    let source = format!("{ACCESSORS}{source}");
    let project = Project::new(name, &[("a.ts", &source)]);
    let caller = accessor_caller(caller(&source, "f"), "f", None);

    assert_eq!(project.uses(caller, &Facts::default()), uses, "{source}");
}

#[test]
fn a_receiver_is_of_the_class_it_is_constructed_annotated_or_cast_as() {
    assert_uses(
        "accessors-receivers",
        "function f(a: Box, { b }: { b: Box }, k) {\n\
         const c = new Lid(), d: Lid = k, e = d, g: Box = new Lid(), { h } = c;\n\
         a.size; b.size; c.size; d.size; e.size; g.size; h.size; k.size;\n\
         (k as Box).last; (c)!.size; Lid.size; Box.size; new Lid().size; a.other; }\n",
        &[
            "a.size: a.Box.size",
            "c.size: a.Lid.size",
            "d.size: a.Lid.size",
            "e.size: a.Lid.size",
            "g.size: a.Lid.size",
            "(k as Box).last: a.Box.last",
            "(c)!.size: a.Lid.size",
            "Lid.size: a.Lid.size@1",
        ],
    );
}

#[test]
fn a_read_runs_the_getter_a_write_the_setter_and_an_update_both() {
    assert_uses(
        "accessors-kinds",
        "function f(a: Box, b: Lid, k) {\n\
         a.size = 1; a.size += 1; a.size++; [a.size, b.last] = k;\n\
         ({ x: a.size, y: b.last = b.size } = k); (a.size as any) = 1;\n\
         for (a.size of k) {} a.size.x = 1; k[a.size] = 1; b.last; a.last = 1; }\n",
        &[
            "a.size: a.Box.size@2",
            "a.size: a.Box.size",
            "a.size: a.Box.size@2",
            "a.size: a.Box.size",
            "a.size: a.Box.size@2",
            "a.size: a.Box.size@2",
            "b.last: a.Lid.last",
            "a.size: a.Box.size@2",
            "b.last: a.Lid.last",
            "b.size: a.Lid.size",
            "a.size: a.Box.size@2",
            "a.size: a.Box.size@2",
            "a.size: a.Box.size",
            "a.size: a.Box.size",
        ],
    );
}

#[test]
fn this_and_super_are_the_class_a_member_is_in() {
    let source = format!(
        "{ACCESSORS}class Own extends Low {{\n\
         run(k) {{ this.size; super.last; k(() => this.last);\n\
         k(function () {{ this.size; }}); k({{ go() {{ this.size; }} }}); }}\n\
         static go() {{ this.last = 1; super.last = 1; this.size; }}\n\
         get size() {{ return this.size + super.size; }}\n}}\n"
    );
    let project = Project::new("accessors-this", &[("a.ts", &source)]);
    let uses = |head: &str, name: &str| {
        let start = source.find(head).unwrap();
        let tree = Parsers::default()
            .of(Grammar::TypeScript)
            .unwrap()
            .parse(&source, None)
            .unwrap();
        let member = preorder(tree.root_node())
            .filter(|node| node.kind() == "method_definition")
            .find(|node| (node.start_byte()..node.end_byte()).contains(&start))
            .unwrap();
        let node = (member.start_byte(), member.end_byte(), "method_definition");
        let node = (node.0, node.1, node.2.to_owned());
        let caller = accessor_caller(node, &format!("Own.{name}"), Some("Own"));
        project.uses(caller, &Facts::default())
    };

    assert_eq!(
        uses("run(k)", "run"),
        [
            "this.size: a.Own.size",
            "super.last: a.Low.last",
            "this.last: a.Low.last"
        ]
    );
    assert_eq!(
        uses("static go()", "go"),
        ["this.last: a.Low.last@3", "super.last: a.Low.last@3"]
    );
}

#[test]
fn a_variable_holds_a_class_in_its_scope_until_it_may_be_written() {
    assert_uses(
        "accessors-scopes",
        "function f(k) {\nlet a = new Box(), b = new Box(), c = new Box(), d = new Box();\n\
         { const a = new Lid(); a.size; }\na.last;\n\
         if (k) { b = new Lid(); b.size; } else b.last;\nb.last;\n\
         { c = new Lid(); }\nc.size;\n\
         while (k) { d.last; d = new Lid(); d.size; }\nd.last;\n\
         k && (a = new Lid()); a.size;\n\
         try { k(); } catch (c) { c.size; }\n\
         { var e = new Lid(); }\ne.size;\n\
         { let c; { c = new Box(); } c.last; }\nc.size; }\n",
        &[
            "a.size: a.Lid.size",
            "a.last: a.Box.last",
            "b.size: a.Lid.size",
            "b.last: a.Box.last",
            "c.size: a.Lid.size",
            "d.size: a.Lid.size",
            "e.size: a.Lid.size",
            "c.last: a.Box.last",
            "c.size: a.Lid.size",
        ],
    );
}

#[test]
fn a_loops_variable_holds_what_its_iterable_does() {
    assert_uses(
        "accessors-loops",
        "function made(): Lid[] { return []; }\nconst some = () => [new Box(), new Box()];\n\
         class Shop { static all(): Box[] { return []; } }\n\
         function f(k) {\nconst lids: Lid[] = k;\n\
         for (const a of [new Box(), new Lid()]) { a.size; }\n\
         for (const a of lids) { a.size; }\nfor (const a of made()) { a.size; }\n\
         for (const a of some()) { a.last; }\nfor (const a of Shop.all()) { a.last; }\n\
         for (const a in made()) { a.size; }\nfor (var b of [new Box()]) {}\nb.last;\n\
         for (let c = new Lid(); c.size; c = k) { c.size; } }\n",
        &[
            "a.size: a.Lid.size",
            "a.size: a.Lid.size",
            "a.last: a.Box.last",
            "a.last: a.Box.last",
            "b.last: a.Box.last",
        ],
    );
}

#[test]
fn a_name_from_around_holds_what_its_scope_leaves_it_and_a_type_may_hide_a_class() {
    assert_uses(
        "accessors-around",
        "const shared = new Lid();\nlet again = new Box(); again = new Lid();\n\
         function outer(a: Box, k) {\nlet b = new Box();\n\
         function f<Lid>(c: Lid, d: Box, k) {\n\
         shared.size; again.size; a.last; b.last; c.size; d.last; e.last;\n\
         (k as Lid).size; k((shared: Box) => shared.last); }\n\
         if (k) { b = k; }\nconst e = new Box(); }\n",
        &[
            "shared.size: a.Lid.size",
            "a.last: a.Box.last",
            "d.last: a.Box.last",
            "e.last: a.Box.last",
            "shared.last: a.Box.last",
        ],
    );
}

#[test]
fn a_function_with_a_name_is_read_as_a_caller_of_its_own() {
    assert_uses(
        "accessors-functions",
        "function f(k) {\nconst a = new Box();\nk(() => { a.last; });\n\
         const named = () => { a.last; };\nk(function named() { a.last; });\n\
         class In { m() { a.last; } }\nk({ on: () => a.last, off() { a.size; } }); }\n",
        &["a.last: a.Box.last"],
    );
}

#[test]
fn a_fields_value_is_read_itself_and_its_variables_have_no_types() {
    let source = format!("{ACCESSORS}const a = new Box();\nclass Own {{ held = a.last; }}\n");
    let project = Project::new("accessors-fields", &[("a.ts", &source)]);
    let start = source.find("a.last").unwrap();
    let node = (
        start,
        start + "a.last".len(),
        "member_expression".to_owned(),
    );
    let mut caller = accessor_caller(node, "Own", Some("Own"));

    assert!(project.uses(caller.clone(), &Facts::default()).is_empty());
    caller.include_root = true;
    caller.is_typed = false;
    assert_eq!(
        project.uses(caller, &Facts::default()),
        ["a.last: a.Box.last"]
    );
}

#[test]
fn an_accessor_does_not_run_itself_and_one_of_several_says_so() {
    let source = "class Box {\n  get size() { return this.size; }\n}\n\
                  class Low { get last() { return 1; } }\n\
                  class Low { get last() { return 2; } }\n\
                  function f(a: Low) { a.last; }\n";
    let project = Project::new("accessors-self", &[("a.ts", source)]);
    let start = source.find("get size").unwrap();
    let end = start + "get size() { return this.size; }".len();
    let node = (start, end, "method_definition".to_owned());

    let own = accessor_caller(node, "Box.size", Some("Box"));
    assert!(project.uses(own, &Facts::default()).is_empty());
    let of = accessor_caller(caller(source, "f"), "f", None);
    assert_eq!(project.uses(of, &Facts::default()), ["a.last: a.Low.last"]);
}

#[test]
fn a_caller_no_file_holds_runs_no_accessor() {
    let project = Project::new("accessors-missing", &[("a.ts", ACCESSORS)]);
    let whole = accessor_caller((0, ACCESSORS.len(), "program".to_owned()), "a", None);
    let part = accessor_caller((0, 1, "program".to_owned()), "a", None);
    let asked = [
        ("proj.a".to_owned(), vec![whole.clone(), part]),
        ("proj.gone".to_owned(), vec![whole]),
    ];

    let found =
        Engine::new(1)
            .unwrap()
            .js_ts_accessor_uses(&project.linked, &Facts::default(), &asked);

    assert_eq!(found, [vec![Some(Vec::new()), None], vec![None]]);
}

#[test]
fn deep_and_wide_sources_are_read_in_time() {
    const DEEP: usize = 300;
    const WIDE: usize = 4_000;
    let deep = |open: &str, inner: &str, close: &str| {
        format!(
            "function f(k) {{ let b = new Box(); {}{inner}{} }}\n",
            open.repeat(DEEP),
            close.repeat(DEEP)
        )
    };
    let shapes = [
        ("blocks", deep("{ b = new Box(); ", "b.last;", "}")),
        ("branches", deep("if (k) { b.last; b = k; ", "", "}")),
        ("loops", deep("while (k) { b = new Box(); ", "b.last;", "}")),
        ("functions", deep("k(() => { ", "b.last;", " });")),
        ("ternaries", deep("k ? (b = k) : ", "b.last;", "")),
        ("wrappers", deep("(", "b", ")") + "b.last;"),
        (
            "wide",
            format!(
                "function f(b: Box, k) {{ {} }}\n",
                "b.last; { b.size = k; }".repeat(WIDE)
            ),
        ),
    ];
    let shapes = shapes.map(|(name, source)| (name, format!("{ACCESSORS}{source}")));

    for (name, source) in shapes {
        let project = Project::new(&format!("accessors-{name}"), &[("a.ts", &source)]);
        let caller = accessor_caller(caller(&source, "f"), "f", None);
        let started = Instant::now();
        project.uses(caller, &Facts::default());
        let elapsed = started.elapsed();
        assert!(elapsed < BUDGET, "{name}: {elapsed:?}");
    }
}

/// The call `written(` of a caller, the only one the source holds: a `void`
/// before the name tells it from the name's declaration.
fn name_query(source: &str, name: &str, class: Option<&str>, written: &str) -> NameQuery {
    let call = format!("{written}(");
    assert_eq!(source.matches(&call).count(), 1, "{call} is written once");
    let called = written.trim_start_matches("void ");
    let held = class.map_or(String::new(), |class| format!("{class}."));
    NameQuery {
        name: called.to_owned(),
        types: Default::default(),
        class_context: class.map(|class| format!("proj.a.{class}")),
        caller: Some(format!("proj.a.{held}{name}")),
        node: Some(caller(source, name)),
        point: Some(source.find(&call).unwrap() + written.len() - called.len()),
        receiver: Receiver::Other,
        binds_bare: true,
        is_tag: false,
    }
}

impl Project {
    /// What the names resolve to in `proj.a`, each with its caller's types:
    /// the definition after the project's name, `?` after a guess and `~3`
    /// after one of three; `-` for none.
    fn resolved(&self, queries: Vec<NameQuery>) -> Vec<String> {
        let engine = Engine::new(1).unwrap();
        let facts = Facts::default();
        let nodes = queries.iter().filter_map(|query| query.node.clone());
        let asked = [("proj.a".to_owned(), nodes.collect())];
        let types = engine.js_ts_local_types(&self.linked, &facts, &asked);
        let typed = |(query, types): (NameQuery, &Option<CallerTypes>)| NameQuery {
            types: types
                .as_ref()
                .expect("the caller is in the file")
                .types
                .clone(),
            ..query
        };
        let queries = queries.into_iter().zip(&types[0]).map(typed).collect();
        let asked = [("proj.a".to_owned(), queries)];
        let mut found = engine.js_ts_resolved_names(&self.linked, &facts, &asked);
        let shown = |found: Option<Resolved>| {
            let found = found.expect("the caller is in the file");
            let Some((_, target)) = found.target else {
                return "-".to_owned();
            };
            let sure = match found.verdict {
                Verdict::Exact => String::new(),
                Verdict::Name { candidates, .. } => format!("~{candidates}"),
                _ => "?".to_owned(),
            };
            format!("{}{sure}", target.trim_start_matches("proj."))
        };
        found.remove(0).into_iter().map(shown).collect()
    }
}

/// What each `(call, definition)` of a function `f`, or of the member `f`
/// of a class, resolves to in the first of the files.
fn assert_resolves(
    name: &str,
    files: &[(&str, &str)],
    class: Option<&str>,
    calls: &[(&str, &str)],
) {
    let project = Project::new(name, files);
    let source = files[0].1;
    let queries = calls
        .iter()
        .map(|(written, _)| name_query(source, "f", class, written))
        .collect();
    let expected: Vec<&str> = calls.iter().map(|(_, target)| *target).collect();

    assert_eq!(project.resolved(queries), expected, "{source}");
}

const KIT: &str = "\
export class Lid { seal() {} }
export class Box {
  static create() { return new Box(); }
  open() { return new Lid(); }
  self() { return this; }
}
export function pack() { return new Box(); }
export default pack;
";

#[test]
fn a_bare_name_is_what_the_scopes_around_the_call_bind() {
    assert_resolves(
        "names-bare",
        &[(
            "a.ts",
            "function go() {}\nfunction stop() {}\nclass Kit { held() {} }\n\
             function f(stop) { function inner() {}\n\
             void inner(); void go(); void stop(); void held(); Kit(); }\n",
        )],
        None,
        &[
            ("void inner", "a.f.inner"),
            ("void go", "a.go"),
            ("void stop", "-"),
            ("void held", "-"),
            ("Kit", "a.Kit"),
        ],
    );
}

#[test]
fn an_import_is_followed_to_where_its_name_is_declared() {
    assert_resolves(
        "names-imports",
        &[
            (
                "a.ts",
                "import wrap, { pack as bundle } from './barrel';\nimport { Box } from './kit';\n\
                 import * as kit from './barrel';\nimport { gone } from './barrel';\n\
                 function f() { wrap(); bundle(); Box.create(); kit.pack();\n\
                 void gone(); kit.gone(); }\n",
            ),
            (
                "barrel.ts",
                "export { pack } from './kit';\nexport { default } from './kit';\n",
            ),
            ("kit.ts", KIT),
        ],
        None,
        &[
            ("wrap", "kit.pack"),
            ("bundle", "kit.pack"),
            ("Box.create", "kit.Box.create"),
            ("kit.pack", "kit.pack"),
            ("void gone", "-"),
            ("kit.gone", "-"),
        ],
    );
}

#[test]
fn a_name_nothing_binds_is_a_guess_among_its_namesakes() {
    assert_resolves(
        "names-guess",
        &[
            (
                "a.ts",
                "import { go, stop } from './gone';\nfunction f() { go(); stop(); }\n",
            ),
            ("near.ts", "export function go() {}\n"),
            (
                "q/far.ts",
                "export function go() {}\nexport function stop() {}\n",
            ),
        ],
        None,
        &[("go", "near.go~2"), ("stop", "q.far.stop~1")],
    );
}

#[test]
fn this_and_super_reach_the_side_the_member_is_on() {
    const BASE: &str = "class Base { go() {} static of() {} }\n\
                        class Kit extends Base { seal() {} static made() {}\n";
    let calls = "{ this.seal(); this.go(); this.made(); super.go(); super.of(); } }\n";
    let sides = [
        (
            "f()",
            ["a.Kit.seal", "a.Base.go", "-", "a.Base.go"],
            "super.go",
        ),
        (
            "static f()",
            ["-", "-", "a.Kit.made", "a.Base.of"],
            "super.of",
        ),
    ];
    for (member, targets, inherited) in sides {
        let names = ["this.seal", "this.go", "this.made", inherited];
        assert_resolves(
            &format!("names-side-{}", member.len()),
            &[("a.ts", &format!("{BASE}{member} {calls}"))],
            Some("Kit"),
            &[0, 1, 2, 3].map(|at| (names[at], targets[at])),
        );
    }
}

#[test]
fn each_call_of_a_chain_types_what_the_next_is_made_on() {
    assert_resolves(
        "names-chains",
        &[
            (
                "a.ts",
                "import { Box, pack } from './kit';\nclass Decoy { open() {} seal() {} }\n\
                 function f(k) { const box = new Box(); box.open().seal();\n\
                 pack().self().open(); new Box().self().self(); k().seal();\n\
                 Box.create().open(); }\n",
            ),
            ("kit.ts", KIT),
        ],
        None,
        &[
            ("box.open().seal", "kit.Lid.seal"),
            ("pack().self().open", "kit.Box.open"),
            ("new Box().self().self", "kit.Box.self"),
            ("k().seal", "-"),
            ("Box.create().open", "kit.Box.open"),
        ],
    );
}

#[test]
fn a_chain_past_the_bound_types_nothing() {
    let source = "class Kit { go() { return this; } }\nfunction f() { new Kit().go(); }\n";
    let project = Project::new("names-bound", &[("a.ts", source)]);
    let of = |hops: usize| NameQuery {
        name: format!("new Kit(){}.go", ".go()".repeat(hops - 1)),
        ..name_query(source, "f", None, "new Kit().go")
    };

    assert_eq!(project.resolved(vec![of(64), of(65)]), ["a.Kit.go", "-"]);
}

#[test]
fn a_caller_no_file_holds_resolves_no_name() {
    let source = "function go() {}\nfunction f() { void go(); }\n";
    let project = Project::new("names-missing", &[("a.ts", source)]);
    let query = name_query(source, "f", None, "void go");
    let beside = NameQuery {
        node: Some((0, 3, "function_declaration".to_owned())),
        ..query.clone()
    };
    let asked = [
        ("proj.a".to_owned(), vec![beside]),
        ("proj.gone".to_owned(), vec![query]),
    ];

    let found =
        Engine::new(1)
            .unwrap()
            .js_ts_resolved_names(&project.linked, &Facts::default(), &asked);

    assert_eq!(found, [vec![None], vec![None]]);
}

#[test]
fn names_deep_in_a_file_and_of_many_definitions_resolve_in_time() {
    const DEEP: usize = 300;
    const WIDE: usize = 1_500;
    let opened: String = (0..DEEP)
        .map(|at| format!("function n{at}() {{ "))
        .collect();
    let source = format!(
        "function go() {{}}\n{opened}function f(k) {{ void go(); void lost(); k.lost();\n\
         new C{}().first(); }}{}\n",
        WIDE - 1,
        " }".repeat(DEEP),
    );
    let heirs: String = (1..WIDE)
        .map(|at| format!("class C{at} extends C{} {{ lost() {{}} }}\n", at - 1))
        .collect();
    let source = format!("class C0 {{ first() {{}} }}\n{heirs}{source}");
    let project = Project::new("names-in-time", &[("a.ts", &source)]);
    let chain = format!("new C{}().first", WIDE - 1);
    let names = ["void go", "void lost", "k.lost", &chain];
    let queries = names.map(|name| name_query(&source, "f", None, name));
    let queries = queries.into_iter().cycle().take(1_200);
    let started = Instant::now();

    let found = project.resolved(queries.collect());

    let elapsed = started.elapsed();
    assert_eq!(found[..4], ["a.go", "-", "-", "a.C0.first"]);
    assert!(elapsed < BUDGET, "{elapsed:?}");
}

impl Project {
    /// The calls of the function, or of the class's member, `name` of
    /// `proj.a`, each as it is written and with what it writes.
    fn written(&self, name: &str, class: Option<&str>) -> Vec<(String, CallEdges)> {
        let source = &self.sources["proj.a"];
        let node = caller(source, name);
        let tree = Parsers::default()
            .of(Grammar::TypeScript)
            .unwrap()
            .parse(source, None)
            .unwrap();
        let calls: Vec<CallerNode> = preorder(tree.root_node())
            .filter(|call| kind_in(*call, &["call_expression", "new_expression"]))
            .filter(|call| node.0 <= call.start_byte() && call.end_byte() <= node.1)
            .map(|call| (call.start_byte(), call.end_byte(), call.kind().to_owned()))
            .collect();
        let shown = calls.iter().map(|call| source[call.0..call.1].to_owned());
        let shown: Vec<String> = shown.collect();
        let held = class.map_or(String::new(), |class| format!("{class}."));
        let query = CallsQuery {
            node,
            qualified_name: format!("proj.a.{held}{name}"),
            class_context: class.map(|class| format!("proj.a.{class}")),
            calls,
        };
        let asked = [("proj.a".to_owned(), vec![query])];
        let mut found =
            Engine::new(1)
                .unwrap()
                .js_ts_call_edges(&self.linked, &Facts::default(), &asked);
        let found = found
            .remove(0)
            .remove(0)
            .expect("the caller is in the file");
        let found = found
            .into_iter()
            .map(|call| call.expect("the lookup ended"));
        shown.into_iter().zip(found).collect()
    }
}

/// An edge by its target, a construction as `new`, a reference as `&`.
fn shown_edge(edge: &Edge) -> String {
    let end = edge.target.trim_start_matches("proj.");
    format!("{}{end}", mark(edge.rel_type))
}

fn mark(rel_type: &str) -> &'static str {
    match rel_type {
        "CALLS" => "",
        "INSTANTIATES" => "new ",
        _ => "&",
    }
}

/// What each call of `f`, a function or a member of the class, writes in the
/// first of the files.
fn assert_writes(name: &str, files: &[(&str, &str)], class: Option<&str>, calls: &[(&str, &str)]) {
    let written = Project::new(name, files).written("f", class);
    let shown: Vec<(String, String)> = written
        .into_iter()
        .map(|(call, found)| {
            let edges: Vec<String> = found.edges.iter().map(shown_edge).collect();
            (call, edges.join(" "))
        })
        .collect();
    let shown: Vec<(&str, &str)> = shown
        .iter()
        .map(|(call, edges)| (call.as_str(), edges.as_str()))
        .collect();

    assert_eq!(shown, calls, "{}", files[0].1);
}

#[test]
fn a_call_writes_what_it_runs() {
    assert_writes(
        "edges-runs",
        &[(
            "a.ts",
            "class Kit { constructor() {} }\nclass Bare {}\n\
             interface Shown { show(): void }\nclass Page implements Shown { show() {} }\n\
             function go() {}\nfunction go() {}\n\
             function f(shown: Shown, rack: Kit[]) {\n\
             new Kit(); new Bare(); shown.show(); go(); (function own() {})();\n\
             (shown ? function one() {} : go)(); lost(); JSON.parse('');\n}\n",
        )],
        None,
        &[
            ("new Kit()", "new a.Kit a.Kit.constructor"),
            ("new Bare()", "new a.Bare"),
            ("shown.show()", "a.Shown.show a.Page.show"),
            ("go()", "a.go a.go@6"),
            ("(function own() {})()", "a.f.own"),
            ("(shown ? function one() {} : go)()", "&a.f.one"),
            ("lost()", ""),
            ("JSON.parse('')", ""),
        ],
    );
}

#[test]
fn this_runs_the_members_of_the_class_and_of_those_below_it() {
    assert_writes(
        "edges-this",
        &[(
            "a.ts",
            "class Top { run() {} }\n\
             abstract class Mid extends Top { abstract stop(): void; f() { this.run(); this.stop(); } }\n\
             class Low extends Mid { run() {} stop() {} }\n\
             class Other { run() {} stop() {} }\n",
        )],
        Some("Mid"),
        &[
            ("this.run()", "a.Low.run a.Top.run a.Top.run"),
            ("this.stop()", "a.Low.stop a.Mid.stop"),
        ],
    );
}

#[test]
fn a_member_an_interface_declares_never_runs_itself() {
    assert_writes(
        "edges-this-of-interface",
        &[(
            "a.ts",
            "interface Shape { area(): number; name(): string }\n\
             class Square extends Shape { f() { this.area(); this.name(); } }\n\
             class Round extends Square { name() {} }\n",
        )],
        Some("Square"),
        &[
            ("this.area()", "a.Shape.area"),
            ("this.name()", "a.Round.name a.Shape.name"),
        ],
    );
}

#[test]
fn a_member_an_interface_adds_to_a_class_of_its_name_never_runs_itself() {
    assert_writes(
        "edges-this-of-merged",
        &[(
            "a.ts",
            "class Shape { name() {} }\n\
             interface Shape { area(): number }\n\
             class Square extends Shape { f() { this.area(); this.name(); } }\n\
             class Round extends Square { area() {} name() {} }\n",
        )],
        Some("Square"),
        &[
            ("this.area()", "a.Round.area a.Shape.area"),
            ("this.name()", "a.Round.name a.Shape.name a.Shape.name"),
        ],
    );
}

#[test]
fn a_generic_an_element_a_factory_a_module_and_a_key_name_what_a_call_runs() {
    assert_writes(
        "edges-named",
        &[
            (
                "a.ts",
                "import { Box, Lid, run, kLid } from './kit';\n\
                 async function f(box: Box<Lid>, lids: Lid[], held) {\n\
                 box.get().seal(); lids[0].seal(); run(); held[kLid].seal();\n\
                 const kit = await import('./kit'); kit.go();\n}\n",
            ),
            (
                "kit.ts",
                "export class Lid { seal() {} }\nclass Tin { seal() {} }\n\
                 export class Box<T> { get(): T {} }\n\
                 function build() { function inner() {} return inner; }\n\
                 export const run = build();\nexport function go() {}\n\
                 export const kLid = Symbol('lid');\nconst held = { [kLid]: new Tin() };\n",
            ),
        ],
        None,
        &[
            ("box.get().seal()", "kit.Lid.seal"),
            ("box.get()", "kit.Box.get"),
            ("lids[0].seal()", "kit.Lid.seal"),
            ("run()", "kit.build.inner"),
            ("held[kLid].seal()", "kit.Tin.seal"),
            ("import('./kit')", ""),
            ("kit.go()", "kit.go"),
        ],
    );
}

#[test]
fn an_edge_says_where_its_call_stands_what_it_passes_and_how_sure_it_is() {
    let source = "class Kit { seal() {} }\nfunction f(kit) {\n  kit.seal(1,\n ...[]);\n}\n";
    let project = Project::new("edges-site", &[("a.js", source)]);

    let written = project.written("f", None);

    let text = |text: &str| Property::Text(text.to_owned());
    let [(_, found)] = written.as_slice() else {
        panic!("one call is written: {written:?}");
    };
    let [edge] = found.edges.as_slice() else {
        panic!("one edge is written: {found:?}");
    };
    assert_eq!(edge.label, "Method");
    assert_eq!(
        edge.properties,
        [
            ("line", Property::Number(3)),
            ("col", Property::Number(6)),
            ("end_line", Property::Number(4)),
            ("end_col", Property::Number(7)),
            ("arg_count", Property::Number(2)),
            ("kwarg_names", Property::List(Vec::new())),
            ("spread_args", Property::Bool(true)),
            ("resolution", text("heuristic")),
            ("candidates", Property::Number(1)),
            ("heuristic_kind", text("unique_name")),
        ]
    );
}

#[test]
fn a_type_is_a_generic_only_when_applied_to_plain_names() {
    let read = |written: &str| {
        applied(written).map(|found| format!("{} {}", found.name, found.arguments.join(" ")))
    };
    for (written, expected) in [
        (": Box<Lid>", Some("Box Lid")),
        ("kit.Pair< Lid , string >", Some("kit.Pair Lid string")),
        ("Map[K, V]", Some("Map K V")),
        ("&'a mut Box<Lid>", Some("Box Lid")),
        ("Box", None),
        ("Box<>", None),
        ("Box<Lid,>", None),
        ("Box<Box<Lid>>", None),
        ("Box<Lid]", None),
        ("Box<Lid | string>", None),
        ("Box<Lid>[]", None),
        ("(at: Box<Lid>) => void", None),
        ("<Lid>", None),
    ] {
        assert_eq!(read(written).as_deref(), expected, "{written}");
    }
    assert_eq!(type_text(": \"Lid\""), "Lid");
    assert_eq!(type_text("&mut Lid"), "Lid");
    assert_eq!(type_text("&mutable"), "mutable");
    let names = ["Lid", "_lid1", "1lid", "kit.Lid", ""].map(is_name);
    assert_eq!(names, [true, true, false, false, false]);
}

#[test]
fn a_class_is_ordered_before_those_above_it() {
    let order = |class: &str, bases: &[(&str, &[&str])]| {
        let bases_of = |class: &str| -> Vec<String> {
            let held = bases.iter().find(|(name, _)| *name == class);
            let above = held.map_or(&[][..], |(_, above)| above);
            above.iter().map(|name| (*name).to_owned()).collect()
        };
        linearized(class, bases_of).map(|order| order.join(" "))
    };
    let diamond: &[(&str, &[&str])] = &[
        ("E", &["D"]),
        ("D", &["B", "C"]),
        ("B", &["A"]),
        ("C", &["A"]),
    ];

    assert_eq!(order("A", diamond).as_deref(), Some("A"));
    assert_eq!(order("B", diamond).as_deref(), Some("B A"));
    assert_eq!(order("E", diamond).as_deref(), Some("E D B C A"));
    // Neither a class above itself nor bases in two orders have one.
    assert_eq!(order("A", &[("A", &["B"]), ("B", &["A"])]), None);
    assert_eq!(order("A", &[("A", &["B", "C"]), ("C", &["A"])]), None);
    assert_eq!(
        order(
            "Z",
            &[("Z", &["X", "Y"]), ("X", &["A", "B"]), ("Y", &["B", "A"]),]
        ),
        None
    );
}

#[test]
fn an_order_that_costs_more_than_any_real_one_is_given_up() {
    let rows = |width: usize| {
        linearized("top", |class: &str| match class {
            "top" => (0..width).map(|at| format!("c{at}")).collect(),
            _ => Vec::new(),
        })
    };

    assert_eq!(rows(300).map(|order| order.len()), Some(301));
    assert_eq!(rows(700), None);
}

#[test]
fn many_calls_of_names_written_again_and_again_write_their_edges_in_time() {
    const MANY: usize = 600;
    let again = |line: &str| line.repeat(MANY);
    let source = format!(
        "class Lid {{ seal() {{}} }}\nclass Box<T> {{ get(): T {{}} }}\n\
         async function f(box: Box<Lid>, lids: Lid[]) {{\n\
         let kit = await import('./kit'); let lid = box.get();\n{}{}{}}}\n",
        again("kit = await import('./kit'); kit.go();\n"),
        again("lid = box.get(); lid.seal();\n"),
        again("lids[0].seal(); lids = [];\n"),
    );
    let files = [
        ("a.ts", source.as_str()),
        ("kit.ts", "export function go() {}\n"),
    ];
    let project = Project::new("edges-in-time", &files);
    let started = Instant::now();

    let written = project.written("f", None);

    let elapsed = started.elapsed();
    let ended: Vec<&str> = written
        .iter()
        .filter(|(call, _)| call.ends_with("go()") || call.ends_with("seal()"))
        .flat_map(|(_, found)| found.edges.iter().map(|edge| edge.target.as_str()))
        .collect();
    assert_eq!(ended.len(), 3 * MANY);
    assert!(ended[..MANY].iter().all(|target| *target == "proj.kit.go"));
    assert!(ended[MANY..]
        .iter()
        .all(|target| *target == "proj.a.Lid.seal"));
    assert!(elapsed < BUDGET, "{elapsed:?}");
}

impl Project {
    /// What the walk of `proj.a` alone gives, and the rows after it.
    fn file_edges(&self, io: bool) -> (FileEdges, Vec<Row>) {
        let mut files = Vec::new();
        let (rows, _) = Engine::new(1)
            .unwrap()
            .js_ts_file_edges(
                &self.linked,
                &Facts::default(),
                &["proj.a".to_owned()],
                &Flows::default(),
                io,
                |_, file| {
                    files.push(file);
                    Ok::<(), Infallible>(())
                },
            )
            .unwrap();
        (files.remove(0), rows)
    }

    /// What the module `proj.a` writes: each caller with the ends of its
    /// edges, in the order the file writes them.
    fn file_rows(&self) -> Vec<String> {
        let (file, _) = self.file_edges(false);
        let short = |name: &str| name.trim_start_matches("proj.").to_owned();
        let mut callers: Vec<(String, Vec<String>)> = Vec::new();
        for row in file.rows {
            let start = short(&row.start.1);
            let end = format!("{}{}", mark(row.rel_type), short(&row.end.1));
            match callers.last_mut().filter(|(caller, _)| *caller == start) {
                Some((_, ends)) => ends.push(end),
                None => callers.push((start, vec![end])),
            }
        }
        let shown = callers
            .into_iter()
            .map(|(caller, ends)| format!("{caller}: {}", ends.join(" ")));
        shown.collect()
    }
}

impl Project {
    /// The callers of `proj.a` as the I/O group's walks take them, each with
    /// the text of the calls listed for it and what they reach.
    fn io_callers(&self, source: &str) -> Vec<String> {
        let (file, _) = self.file_edges(true);
        assert_eq!(file.digest, Some(md5_bytes(source.as_bytes())));
        let short = |name: &str| name.trim_start_matches("proj.").to_owned();
        let shown = file.io.iter().map(|caller| {
            let calls = caller.callees.iter().map(|((start, end), callee)| {
                let reached = callee.as_ref().map_or_else(
                    || "nothing".to_owned(),
                    |(label, name)| format!("{} {}", label.name(), short(name)),
                );
                format!("{} = {reached}", &source[*start..*end])
            });
            let calls: Vec<String> = calls.collect();
            format!(
                "{} {} {}: {}",
                caller.label,
                short(&caller.qualified_name),
                caller.kind,
                calls.join("; ")
            )
        });
        shown.collect()
    }
}

#[test]
fn each_caller_lists_what_the_calls_under_it_reach() {
    let source = "import { keep as store } from './b';\n\
         function run(v) { [v].map((x) => store(x)); function inner() { run(1); } inner(); }\n\
         class A {\n\
         held = this.m(1);\n\
         m(p = run(2)) { const a = new A(); return a.m(gone(p)); }\n\
         }\n\
         store(run(3));\n";
    let project = Project::new(
        "io-callers",
        &[("a.ts", source), ("b.ts", "export function keep(v) {}\n")],
    );

    assert_eq!(
        project.io_callers(source),
        [
            "Function a.run function_declaration: [v].map((x) => store(x)) = nothing; \
             store(x) = Function b.keep; inner() = Function a.run.inner",
            "Function a.run.inner function_declaration: run(1) = Function a.run",
            "Method a.A.m method_definition: run(2) = Function a.run; \
             a.m(gone(p)) = Method a.A.m; gone(p) = nothing",
            "Class a.A public_field_definition: this.m(1) = Method a.A.m",
            // What a parameter defaults to is listed for the file too: its
            // walks read the decorators there.
            "Module a program: this.m(1) = Method a.A.m; run(2) = Function a.run; \
             store(run(3)) = Function b.keep; run(3) = Function a.run",
        ]
    );
}

#[test]
fn many_functions_in_functions_list_their_calls_in_time() {
    const MANY: usize = 400;
    let source = format!(
        "{}{}{}",
        "function f() { f(); ".repeat(MANY),
        "f();",
        "}".repeat(MANY)
    );
    let project = Project::new("io-in-time", &[("a.js", &source)]);
    let started = Instant::now();

    let callers = project.io_callers(&source);

    let elapsed = started.elapsed();
    assert_eq!(callers.len(), MANY + 1);
    assert!(elapsed < BUDGET, "{elapsed:?}");
}

fn assert_file_writes(name: &str, files: &[(&str, &str)], rows: &[&str]) {
    assert_eq!(
        Project::new(name, files).file_rows(),
        rows,
        "{}",
        files[0].1
    );
}

#[test]
fn a_file_s_functions_then_its_classes_then_the_file_write_their_edges() {
    assert_file_writes(
        "file-callers",
        &[(
            "a.ts",
            "function run() {}\n\
             run();\n\
             class A { held = run(); static own = run(); m() { run(); } }\n\
             class B { held = run(); constructor() { run(); } }\n\
             function f() { run(); const own = () => { run(); }; later(() => run()); }\n",
        )],
        &[
            "a.f: a.run &a.f.anonymous_4_58 &a.f.anonymous_4_58 a.run",
            "a.f.own: a.run",
            "a.A.m: a.run",
            "a.A: a.run",
            "a.B.constructor: a.run a.run",
            "a: a.run a.run",
        ],
    );
}

#[test]
fn a_function_used_as_a_value_is_referred_to() {
    let written = |name: &str, body: &str, ends: &str| {
        let source =
            format!("function run() {{}}\nfunction go() {{}}\nfunction f(x) {{ {body} }}\n");
        let rows = format!("a.f: {ends}");
        let rows: &[&str] = if ends.is_empty() { &[] } else { &[&rows] };
        assert_file_writes(name, &[("a.ts", &source)], rows);
    };
    written(
        "value-stored",
        "x.a = run; x.b = (go as any);",
        "&a.go &a.run",
    );
    written("value-or", "x.a = run || go;", "&a.go &a.run");
    written("value-and", "x.a = run && go;", "&a.go");
    written("value-picked", "x.a = x ? run : go;", "&a.run &a.go");
    written("value-sum", "x.a = run + go;", "");
    written("value-bound", "x.a = run.bind(x);", "&a.run");
    written("value-returned", "return x ? run : go;", "&a.run &a.go");
    written("value-held", "x({ run, on: go, x });", "&a.run &a.go");
    written("value-shadowed", "const run = 1; return { run };", "");
    written("value-listed", "x([run, [go]]);", "&a.run &a.go");
    written("value-passed", "x(run, x || go);", "&a.run &a.go");
}

#[test]
fn an_element_refers_to_the_component_it_renders() {
    assert_file_writes(
        "file-elements",
        &[
            (
                "a.js",
                "import Card, { Row } from './ui';\n\
                 function open() {}\n\
                 function f(rows) {\n\
                 return <Card on={open}>{rows.map(() => <Row />)}<div /><Gone /></Card>; }\n",
            ),
            (
                "ui.js",
                "export function Row() {}\nexport default function Card() {}\n",
            ),
        ],
        &["a.f: &ui.Row &ui.Card &a.open &a.f.anonymous_3_33 &a.f.anonymous_3_33"],
    );
}

#[test]
fn a_file_of_deep_and_of_wide_values_is_walked_in_time() {
    const DEEP: usize = 200;
    const WIDE: usize = 1500;
    let nested = |open: &str, close: &str| {
        format!(
            "const t = {}run{};\n",
            open.repeat(DEEP),
            close.repeat(DEEP)
        )
    };
    let parameters: Vec<String> = (0..WIDE).map(|at| format!("p{at} = run")).collect();
    let source = [
        "function run() {}\n".to_owned(),
        nested("{ x: () => run(), a: ", " }"),
        nested("[run, ", "]"),
        nested("later(() => ", ")"),
        nested("x ? run : ", ""),
        format!("const o = {}run;\n", "run || ".repeat(WIDE)),
        format!("function f({}) {{}}\n", parameters.join(", ")),
        format!("const c = [{}];\n", "() => run(), ".repeat(WIDE)),
    ]
    .concat();
    let project = Project::new("files-in-time", &[("a.ts", &source)]);
    let started = Instant::now();

    let rows = project.file_rows();

    let elapsed = started.elapsed();
    let defaults = format!("a.f:{}", " &a.run".repeat(WIDE));
    assert!(rows.contains(&defaults));
    assert!(elapsed < BUDGET, "{elapsed:?}");
}

impl Project {
    /// What the functions of the files run through a parameter or a factory,
    /// sorted, after a run that walks `modules` alone and holds `before` of
    /// the others: `caller@line target`, the line left out where it is not
    /// known. And what the next run starts from.
    fn followed(&self, modules: &[&str], before: &Flows) -> (Vec<String>, Flows) {
        let modules: Vec<String> = (modules.iter().map(|name| format!("proj.{name}"))).collect();
        let (rows, flows) = Engine::new(1)
            .unwrap()
            .js_ts_file_edges(
                &self.linked,
                &Facts::default(),
                &modules,
                before,
                false,
                |_, _| Ok::<(), Infallible>(()),
            )
            .unwrap();
        let short = |name: &str| name.trim_start_matches("proj.").to_owned();
        let shown = rows.into_iter().map(|row| {
            let line = row.properties.iter().find_map(|(key, value)| match value {
                Property::Number(line) if *key == "line" => Some(format!("@{line}")),
                _ => None,
            });
            let target = format!("{}{}", mark(row.rel_type), short(&row.end.1));
            format!(
                "{}{} {target}",
                short(&row.start.1),
                line.unwrap_or_default()
            )
        });
        let mut shown: Vec<String> = shown.collect();
        shown.sort();
        shown.dedup();
        (shown, flows)
    }
}

/// What `Project::followed` finds in a run that walks every file.
fn followed(name: &str, files: &[(&str, &str)]) -> Vec<String> {
    let stems = files
        .iter()
        .map(|(path, _)| path.split('.').next().unwrap());
    let modules: Vec<&str> = stems.collect();
    let project = Project::new(name, files);
    project.followed(&modules, &Flows::default()).0
}

#[test]
fn a_function_is_followed_to_the_call_of_the_parameter_that_holds_it() {
    let kit = "export function apply(fn) { fn(); }\nexport function show() {}\n\
               export class Panel {}\n";
    let followed = |name: &str, code: &str| {
        let code = format!("import {{ apply, show, Panel }} from './kit';\n{code}\n");
        followed(name, &[("a.ts", &code), ("kit.ts", kit)])
    };
    let applied = ["kit.apply@1 kit.show"];
    assert_eq!(followed("flow-straight", "apply(show);"), applied);
    assert_eq!(
        followed(
            "flow-through",
            "function f(x, cb) { go(() => apply(cb as any)); }\nf(1, show!);"
        ),
        applied
    );
    assert_eq!(
        followed("flow-class", "apply(Panel);"),
        ["kit.apply@1 new kit.Panel"]
    );
    assert_eq!(
        followed(
            "flow-within",
            "function f(cb) { const g = () => cb(); }\nf(show);"
        ),
        ["a.f.g@2 kit.show"]
    );
    assert_eq!(
        followed(
            "flow-factory",
            "function make() { return show; }\nfunction f() { const run = make(); run(); }"
        ),
        ["a.f kit.show"]
    );
    // The name no longer is the parameter, or no longer what was given.
    for (name, body) in [
        ("flow-hidden", "{ let cb = 1; apply(cb); }"),
        ("flow-loop", "for (const cb of []) { apply(cb); }"),
        ("flow-caught", "try {} catch (cb) { apply(cb); }"),
        ("flow-own", "go((cb) => apply(cb));"),
        ("flow-written", "cb = 1; apply(cb);"),
        ("flow-written-within", "go(() => { cb++; }); apply(cb);"),
    ] {
        let code = format!("function f(cb) {{ {body} }}\nf(show);");
        assert!(followed(name, &code).is_empty(), "{body}");
    }
}

#[test]
fn a_symbols_member_is_found_with_no_walk_of_the_file_that_sets_it() {
    // A sync walks the files it re-parses alone. Python then loses the call,
    // as it learns what a symbol names from the files it walks.
    let files = [
        (
            "a.js",
            "import { kRun } from './keys';\nexport function go(held) { held[kRun].drain(); }\n",
        ),
        ("keys.js", "export const kRun = Symbol('run');\n"),
        (
            "tin.js",
            "import { kRun } from './keys';\nclass Tin { drain() {} }\n\
             export class Held { constructor() { this[kRun] = new Tin(); } }\n",
        ),
    ];
    assert_file_writes("symbol-elsewhere", &files, &["a.go: tin.Tin.drain"]);
}

/// `a.ts` calls what a function of `make.ts` returns, and hands a function
/// to one of `each.ts`.
const HANDED: [(&str, &str); 3] = [
    (
        "a.ts",
        "import { pick } from './make';\nimport { each } from './each';\nfunction note() {}\n\
         function use() { const run = pick(); run(); }\nfunction list() { each(note); }\n",
    ),
    ("each.ts", "export function each(fn) { fn(); }\n"),
    (
        "make.ts",
        "function show() {}\nexport function pick() { return show; }\n",
    ),
];

#[test]
fn a_run_follows_what_an_earlier_one_read_of_the_files_it_leaves_alone() {
    let project = Project::new("flow-held", &HANDED);
    let every = ["a.use make.show", "each.each@1 a.note"];
    let (rows, held) = project.followed(&["a", "each", "make"], &Flows::default());
    assert_eq!(rows, every);

    for walked in [vec!["a"], vec!["make"], vec!["each"], vec![]] {
        assert_eq!(project.followed(&walked, &held).0, every, "{walked:?}");
    }
    // What a run leaves holds the files it did not walk too.
    let (_, held) = project.followed(&["a"], &held);
    assert_eq!(project.followed(&["make"], &held).0, every);
}

#[test]
fn a_run_follows_no_text_a_file_no_longer_has() {
    let (_, held) =
        Project::new("flow-old", &HANDED).followed(&["a", "each", "make"], &Flows::default());
    let [a, each, (path, make)] = HANDED;

    let edited = make.replace("return show", "return 1");
    let project = Project::new("flow-edited", &[a, each, (path, &edited)]);
    assert_eq!(project.followed(&["make"], &held).0, ["each.each@1 a.note"]);

    let project = Project::new("flow-gone", &[each, (path, make)]);
    let (rows, left) = project.followed(&[], &held);
    assert!(rows.is_empty(), "{rows:?}");
    // Neither does one that finds the file again, unread.
    let project = Project::new("flow-back", &HANDED);
    assert!(project.followed(&["make"], &left).0.is_empty());
}

#[test]
fn a_callback_of_a_function_no_walk_read_is_left_to_the_edges_it_has() {
    // `each.ts` wrote its call of `note`, at its place, when it was walked;
    // this updater did not walk it.
    let project = Project::new("flow-unwalked", &HANDED);
    assert!(project.followed(&["a"], &Flows::default()).0.is_empty());
    let (rows, _) = project.followed(&["a", "each"], &Flows::default());
    assert_eq!(rows, ["each.each@1 a.note"]);

    // The walk of the function's own file reads no call of a parameter where
    // it is called on the spot: that one has no other edge.
    let source = "(function (make) {\n  make();\n})(function () {});\n";
    let project = Project::new("flow-on-the-spot", &[("a.js", source)]);
    let (rows, held) = project.followed(&["a"], &Flows::default());
    assert_eq!(rows, ["a.iife_func_0_1 a.anonymous_2_3"]);
    assert_eq!(project.followed(&[], &held).0, rows);
}

#[test]
fn a_file_that_hands_much_on_is_followed_in_time() {
    const DEEP: usize = 150;
    const WIDE: usize = 1500;
    let names = |prefix: &str| {
        let names: Vec<String> = (0..WIDE).map(|at| format!("{prefix}{at}")).collect();
        names.join(", ")
    };
    let each = |line: &dyn Fn(usize) -> String| (0..WIDE).map(line).collect::<String>();
    let source = [
        "function apply(fn) { fn(); }\nfunction show() {}\n".to_owned(),
        // As many parameters as arguments that may be one of them.
        format!("function a({0}) {{ apply({0}); }}\n", names("p")),
        // Many uses under a loop that binds many names.
        format!(
            "function b(cb) {{ for (const [{}] of x) {{ {} }} }}\nb(show);\n",
            names("q"),
            "apply(cb); ".repeat(WIDE)
        ),
        // Functions in functions, each of which writes.
        format!(
            "{}{}\n",
            (0..DEEP)
                .map(|at| format!("function c{at}(cb) {{ w{at} = 1; apply(cb); "))
                .collect::<String>(),
            "}".repeat(DEEP)
        ),
        // One function through many hands.
        each(&|at| format!("function d{at}(cb) {{ d{}(cb); }}\n", at + 1)),
        format!("function d{WIDE}(cb) {{ cb(); }}\nd0(show);\n"),
        // Many results of factories.
        "function make() { return show; }\n".to_owned(),
        format!(
            "function e() {{ {} }}\n",
            each(&|at| format!("const r{at} = make(); r{at}(show); "))
        ),
    ]
    .concat();
    let started = Instant::now();

    let rows = followed("flow-in-time", &[("a.ts", &source)]);

    let elapsed = started.elapsed();
    let last = format!("a.d{WIDE}@");
    assert_eq!(rows.len(), 3, "{rows:?}");
    assert_eq!(rows[0], "a.apply@1 a.show");
    assert!(rows[1].starts_with(&last), "{rows:?}");
    assert_eq!(rows[2], "a.e a.show");
    assert!(elapsed < BUDGET, "{elapsed:?}");
}

/// How many functions share what a file of them declares: reading it again for
/// each takes the square of their number, minutes on a debug build.
const SHARING: usize = 5_000;

/// The callers' edges in a file of `SHARING` functions, each as `each` writes
/// it after `shared`, which come in time only if what the functions share is
/// read once for them all.
fn shared_by_many(name: &str, shared: &str, each: impl Fn(usize) -> String) -> Vec<String> {
    let functions: String = (0..SHARING).map(each).collect();
    let source = format!("{ACCESSORS}{shared}{functions}");
    let project = Project::new(name, &[("a.ts", &source)]);
    let started = Instant::now();

    let rows = project.file_rows();

    let elapsed = started.elapsed();
    assert!(elapsed < BUDGET, "{name}: {elapsed:?}");
    rows
}

#[test]
fn a_construction_is_a_receiver_of_its_class_and_a_call_or_a_choice_is_not() {
    let calls = [
        ("new Box().bump();", "new a.Box a.Box.bump"),
        (
            "new Held<Map<string, number>>().bump();",
            "new a.Held a.Held.bump",
        ),
        ("(new Box).bump();", "a.Box.bump new a.Box"),
        ("(new Box() || k).bump();", "new a.Box"),
        ("newBox().bump();", "a.newBox"),
        ("new Box()().bump();", "new a.Box"),
    ];
    for (call, edges) in calls {
        // Two bytes to one character before the call.
        let source = format!(
            "class Box {{ bump() {{}} }}\nclass Held<T> {{ bump() {{}} }}\n\
             function newBox() {{}}\nfunction f(k) {{ const s = 'é'; {call} }}\n"
        );
        let project = Project::new("receivers-constructed", &[("a.ts", &source)]);

        assert_eq!(project.file_rows(), [format!("a.f: {edges}")], "{call}");
    }
}

#[test]
fn a_module_s_top_level_is_replayed_once_for_all_its_functions() {
    let bindings: String = (0..SHARING)
        .map(|at| format!("const box{at} = new Box();\n"))
        .collect();

    let rows = shared_by_many("top-level-once", &bindings, |at| {
        format!("function f{at}() {{ return box{at}.last; }}\n")
    });

    for at in [0, SHARING - 1] {
        assert!(rows.contains(&format!("a.f{at}: &a.Box.last")), "{at}");
    }
}

#[test]
fn what_a_block_writes_is_read_once_for_all_the_functions_in_it() {
    // A test file's one `describe`, whose functions share a variable each of
    // them is followed by a write of, and one nothing writes again.
    let rows = shared_by_many(
        "block-once",
        "describe('all', () => { let shared = new Box(); const kept = new Box();\n",
        |at| {
            let end = if at + 1 == SHARING { "});\n" } else { "" };
            format!(
                "function f{at}() {{ shared.last; return kept.last; }}\nshared = make({at});\n{end}"
            )
        },
    );

    for at in [0, SHARING - 1] {
        assert!(rows.contains(&format!("a.f{at}: &a.Box.last")), "{at}");
    }
}

/// The first and the last caller's edges in a file whose functions all call
/// one function with a long body, written as `head`, that body and `tail`.
fn callers_of_one(name: &str, [head, tail]: [&str; 2], caller: &str) -> [String; 2] {
    let long: String = "if (k) { return new Box(); }\n".repeat(SHARING);
    let shared = format!("class Lib {{ run() {{}} }}\n{head}{long}{tail}");

    let rows = shared_by_many(name, &shared, |at| {
        format!("function f{at}() {{ {caller} }}\n")
    });

    [0, SHARING - 1].map(|at| {
        let caller = format!("a.f{at}: ");
        let row = rows.iter().find_map(|row| row.strip_prefix(&caller));
        row.unwrap_or_default().to_string()
    })
}

#[test]
fn what_a_function_returns_is_read_once_for_all_its_callers() {
    let made = callers_of_one(
        "returns-once",
        ["function make(k) {\n", "return new Lib(); }\n"],
        "const lib = make(); lib.run();",
    );

    assert_eq!(made, ["a.make a.Lib.run"; 2]);
}

#[test]
fn a_function_s_return_annotation_is_read_once_for_all_its_callers() {
    let annotated = callers_of_one(
        "annotation-once",
        ["function make(k): Lib {\n", "}\n"],
        "make().run();",
    );

    assert_eq!(annotated, ["a.make a.Lib.run"; 2]);
}

#[test]
fn what_a_function_s_elements_are_is_read_once_for_all_the_loops_over_it() {
    let looped = callers_of_one(
        "elements-once",
        ["function items(k): Lid[] {\n", "return []; }\n"],
        "for (const lid of items()) { lid.size; }",
    );

    assert_eq!(looped, ["&a.Lid.size a.items"; 2]);
}

#[test]
fn aliases_that_name_each_other_type_nothing_in_time() {
    // Followed as they are written, four names each at two steps in turn, the
    // walk would double twice at every step.
    let project = Project::new(
        "alias-cycles",
        &[(
            "a.ts",
            "class Box { size() {} }\n\
             type W = V | V | V | V;\ntype V = W | W | W | W;\ntype Own = Own;\n\
             export function f(w: W, own: Own, box: Box) { w.size(); own.size(); box.size(); }\n",
        )],
    );
    let started = Instant::now();

    let rows = project.file_rows();

    let elapsed = started.elapsed();
    assert_eq!(rows, ["a.f: a.Box.size a.Box.size a.Box.size"]);
    assert!(elapsed < BUDGET, "{elapsed:?}");
}

#[test]
fn a_member_many_classes_have_is_looked_up_in_all_imports_at_once() {
    // Compared with every import one by one, each of the file's calls would
    // go through the classes as often as the file imports a name.
    const MANY: usize = 1_000;
    let classes: String = (0..MANY)
        .map(|at| format!("export class C{at} {{ render() {{}} }}\n"))
        .collect();
    let helpers: String = (0..MANY)
        .map(|at| format!("export const h{at} = {at};\n"))
        .collect();
    let imports: String = (0..MANY)
        .map(|at| format!("import {{ h{at} }} from './helpers';\n"))
        .collect();
    let calls: String = (0..MANY)
        .map(|at| format!("function f{at}(x) {{ x.render(); }}\n"))
        .collect();
    let one = "export class One { render() {} }\n";
    let source = format!("import {{ One }} from './one';\n{imports}{calls}");
    let project = Project::new(
        "members-in-sight",
        &[
            ("a.ts", &source),
            ("classes.ts", &classes),
            ("helpers.ts", &helpers),
            ("one.ts", one),
        ],
    );
    let started = Instant::now();

    let rows = project.file_rows();

    let elapsed = started.elapsed();
    assert_eq!(rows.len(), MANY);
    assert_eq!(rows[0], "a.f0: one.One.render");
    assert!(elapsed < BUDGET, "{elapsed:?}");
}
