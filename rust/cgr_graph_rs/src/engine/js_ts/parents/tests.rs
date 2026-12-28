//! A class's parents read off a mixin call nested deeper than a worker's
//! stack holds a call per level.

use std::time::{Duration, Instant};

use super::*;
use crate::engine::js_ts::{Grammar, Parsers};

/// How deep a generated `extends m(m(...m(Base)...))` nests: a call per
/// level overflows a test thread's stack long before.
const DEPTH: usize = 100_000;
/// What reading it may take on a debug build, far past what it takes.
const BUDGET: Duration = Duration::from_secs(10);

/// The names a class's heritage gives, in order.
fn parents_of(grammar: Grammar, source: &str) -> Vec<String> {
    let tree = Parsers::default()
        .of(grammar)
        .unwrap()
        .parse(source.as_bytes(), None)
        .unwrap();
    let mut pending = vec![tree.root_node()];
    while let Some(node) = pending.pop() {
        if node.kind() == sx::CLASS_HERITAGE {
            let mut out = Vec::new();
            heritage_parents(node, source.as_bytes(), &mut out);
            return out.into_iter().map(|parent| parent.written).collect();
        }
        pending.extend(named_children(node));
    }
    panic!("no heritage in the source")
}

#[test]
fn a_mixin_calls_arguments_are_its_parents_depth_first() {
    assert_eq!(
        parents_of(Grammar::JavaScript, "class C extends A(B(D, E), F) {}\n"),
        ["D", "E", "F"]
    );
}

#[test]
fn a_mixin_call_nested_deeper_than_a_stack_holds_is_read_without_a_call_per_level() {
    let source = format!(
        "class C extends {}Base, X{} {{}}\n",
        "m(".repeat(DEPTH),
        ")".repeat(DEPTH)
    );

    let started = Instant::now();
    let found = parents_of(Grammar::JavaScript, &source);
    let elapsed = started.elapsed();

    assert!(elapsed < BUDGET, "{elapsed:?}");
    assert_eq!(found, ["Base", "X"]);
}
