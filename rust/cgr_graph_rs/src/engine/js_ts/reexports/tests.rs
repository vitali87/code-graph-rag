//! The re-export walk on barrel graphs too large or too tangled for a
//! recursion that, like Python's, walks each path again: a long chain, and
//! converging `export *` paths above a cycle; and on many small random
//! graphs, against Python's walk as it is written.

use std::collections::{BTreeMap, HashMap, HashSet};
use std::time::{Duration, Instant};

use super::{split_last, Step, Tables, Walk, DEFAULT, DOT, WILDCARD};
use crate::engine::js_ts::tables::{Export, ExportKind, Exports};
use crate::engine::merge::{Label, Module, Registry};

/// How many barrels a generated chain holds: far deeper than a test
/// thread's stack holds a call per barrel.
const CHAIN: usize = 100_000;
/// How many layers of two converging paths a lookup crosses: walking each
/// path again doubles the work per layer, ten minutes for these on a debug
/// build.
const LAYERS: usize = 24;
/// What a lookup may take on a debug build, far past what it takes.
const BUDGET: Duration = Duration::from_secs(10);
/// How many names a generated barrel re-exports by name, each the base of a
/// class of its own: reading the barrel's exports whole for each takes the
/// square of their number, minutes on a debug build.
const ALIASES: usize = 50_000;

/// A barrel graph: each module's `export *` sources, the definitions
/// registered with each module's exports of its own, by module name.
#[derive(Default)]
struct Graph {
    imports: BTreeMap<String, Vec<(String, String)>>,
    exports: HashMap<String, Exports>,
    modules: BTreeMap<String, Module>,
    registry: Registry,
}

impl Graph {
    fn module(&mut self, module_qn: &str) {
        let module = Module {
            path: format!("{}.ts", module_qn.replace('.', "/")),
            language: "typescript".to_owned(),
        };
        self.modules.insert(module_qn.to_owned(), module);
    }

    /// `export * from "<source>"` in `barrel`.
    fn star(&mut self, barrel: &str, source: &str) {
        self.module(barrel);
        self.imports
            .entry(barrel.to_owned())
            .or_default()
            .push((format!("*{source}"), source.to_owned()));
    }

    /// `export class <name> {}` in `module_qn`.
    fn class(&mut self, module_qn: &str, name: &str) {
        self.module(module_qn);
        let qualified_name = format!("{module_qn}.{name}");
        self.registry.register(
            qualified_name.clone(),
            name.to_owned(),
            Label::Class,
            (1, 0),
            None,
        );
        let export = Export {
            target: qualified_name,
            kind: ExportKind::Local,
        };
        self.exports
            .entry(module_qn.to_owned())
            .or_default()
            .push((name.to_owned(), export));
    }

    /// `export { <original> as <name> } from ...` in `barrel`, leading to
    /// `target`.
    fn reexport(&mut self, barrel: &str, name: &str, target: &str) {
        self.module(barrel);
        let export = Export {
            target: target.to_owned(),
            kind: ExportKind::Reexport,
        };
        self.exports
            .entry(barrel.to_owned())
            .or_default()
            .push((name.to_owned(), export));
    }

    /// Where the import of `qualified_name` leads, within `BUDGET`.
    fn follow(&self, qualified_name: &str) -> String {
        let private = HashSet::new();
        let tables = Tables::new(
            &self.imports,
            &self.exports,
            &self.modules,
            &self.registry,
            &private,
        );
        let started = Instant::now();
        let reached = Walk::new(&tables).follow(qualified_name);
        let elapsed = started.elapsed();
        assert!(elapsed < BUDGET, "{elapsed:?}");
        reached
    }
}

#[test]
fn a_chain_of_many_barrels_is_walked_without_a_call_per_barrel() {
    let mut graph = Graph::default();
    for k in 0..CHAIN {
        graph.star(&format!("proj.b{k}"), &format!("proj.b{}", k + 1));
    }
    graph.class(&format!("proj.b{CHAIN}"), "Base");

    assert_eq!(graph.follow("proj.b0.Base"), format!("proj.b{CHAIN}.Base"));
    // A name the chain's end does not export is the name asked for.
    assert_eq!(graph.follow("proj.b0.Other"), "proj.b0.Other");
}

#[test]
fn each_of_many_names_a_barrel_re_exports_is_found_without_reading_its_exports_whole() {
    // As the fold names each class's base: one walk per base, over the same
    // tables, each to a name the barrel re-exports for a definition of its
    // own module that module exports too.
    let mut graph = Graph::default();
    for k in 0..ALIASES {
        graph.class("proj.lib", &format!("C{k}"));
        graph.reexport("proj.barrel", &format!("A{k}"), &format!("proj.lib.C{k}"));
    }
    let private = HashSet::new();
    let tables = Tables::new(
        &graph.imports,
        &graph.exports,
        &graph.modules,
        &graph.registry,
        &private,
    );

    let started = Instant::now();
    for k in 0..ALIASES {
        let reached = Walk::new(&tables).follow(&format!("proj.barrel.A{k}"));
        assert_eq!(reached, format!("proj.lib.C{k}"));
    }
    let elapsed = started.elapsed();

    assert!(elapsed < BUDGET, "{elapsed:?}");
}

#[test]
fn converging_paths_above_a_cycle_are_walked_once_each() {
    // Each layer's barrel re-exports two barrels that both re-export the
    // next layer's; the last re-exports itself and the definition.
    let mut graph = Graph::default();
    for k in 0..LAYERS {
        let next = format!("proj.l{}", k + 1);
        for side in ["a", "b"] {
            let through = format!("proj.{side}{k}");
            graph.star(&format!("proj.l{k}"), &through);
            graph.star(&through, &next);
        }
    }
    let last = format!("proj.l{LAYERS}");
    graph.star(&last, &last);
    graph.star(&last, "proj.def");
    graph.class("proj.def", "Base");

    assert_eq!(graph.follow("proj.l0.Base"), "proj.def.Base");
    assert_eq!(graph.follow("proj.a0.Base"), "proj.def.Base");
    assert_eq!(graph.follow("proj.l0.Other"), "proj.l0.Other");
}

#[test]
fn a_step_a_cycle_leads_back_to_is_walked_again_on_each_path() {
    // `a` re-exports `b` and `d`, `b` re-exports `a` and `c`. From `a`, the
    // walk of `b` meets `a` on the path and passes on `c`'s `X` alone, so
    // `a` finds `c`'s and `d`'s: ambiguous, `a.X`. From `b`, `a` meets `b`
    // and passes on `d`'s alone, and `b` finds two as well. `e` re-exports
    // `a`, then `b`: `b` is walked again with `b` on the path, as Python
    // walks it; `a`'s first answer, remembered, would have let `b` pass on
    // `c`'s `X` and `e` reach it.
    let mut graph = Graph::default();
    graph.star("proj.a", "proj.b");
    graph.star("proj.a", "proj.d");
    graph.star("proj.b", "proj.a");
    graph.star("proj.b", "proj.c");
    graph.star("proj.e", "proj.a");
    graph.star("proj.e", "proj.b");
    graph.class("proj.c", "X");
    graph.class("proj.d", "X");

    assert_eq!(graph.follow("proj.a.X"), "proj.a.X");
    assert_eq!(graph.follow("proj.b.X"), "proj.b.X");
    assert_eq!(graph.follow("proj.e.X"), "proj.e.X");
}

// ------------------------------------------------------------ Python's walk

/// Python's `_ReexportWalk` as it is written: a call per star source and
/// namespace, and no walk a cycle cut remembered.
struct Recursive<'a> {
    tables: &'a Tables<'a>,
    path: HashSet<Step>,
    settled: HashMap<Step, String>,
}

impl Recursive<'_> {
    fn follow(&mut self, qualified_name: &str) -> (String, bool) {
        let mut step = Step::export(qualified_name.to_owned());
        let mut entered = Vec::new();
        let mut cut = false;
        while !self.tables.registry.contains(&step.qn)
            || (!step.local && self.exported_as_another(&step.qn))
        {
            if let Some(settled) = self.settled.get(&step) {
                step = Step::export(settled.clone());
                break;
            }
            if self.path.contains(&step) {
                cut = true;
                break;
            }
            self.path.insert(step.clone());
            entered.push(step.clone());
            let (following, star_cut) = self.next(&step);
            cut = cut || star_cut;
            let Some(following) = following else {
                break;
            };
            step = following;
            if step.module {
                break;
            }
        }
        for left in &entered {
            self.path.remove(left);
        }
        if !cut {
            for left in entered {
                self.settled.insert(left, step.qn.clone());
            }
        }
        (step.qn, cut)
    }

    fn exported_as_another(&self, qualified_name: &str) -> bool {
        split_last(qualified_name)
            .and_then(|(module_qn, name)| {
                let barrel = self.tables.js_ts_module(module_qn)?;
                Some(self.tables.export(&barrel, name)?.target != qualified_name)
            })
            .unwrap_or(false)
    }

    fn next(&mut self, step: &Step) -> (Option<Step>, bool) {
        if step.local {
            let (module_qn, name) = split_last(&step.qn).unwrap_or(("", &step.qn));
            let imported = self.tables.imported(module_qn, name);
            return (imported.map(|target| Step::export(target.clone())), false);
        }
        let Some((module_qn, name)) = split_last(&step.qn) else {
            return (None, false);
        };
        let Some(barrel) = self.tables.js_ts_module(module_qn) else {
            let (namespace, cut) = self.follow(module_qn);
            if namespace == module_qn || self.tables.js_ts_module(&namespace).is_none() {
                return (None, cut);
            }
            return (Some(Step::export(format!("{namespace}{DOT}{name}"))), cut);
        };
        if let Some(export) = self.tables.export(&barrel, name) {
            let step = Step {
                qn: export.target.clone(),
                local: export.kind == ExportKind::Local,
                module: export.kind == ExportKind::Namespace,
            };
            return (Some(step), false);
        }
        if name == DEFAULT {
            return (None, false);
        }
        let sources: Vec<String> = self
            .tables
            .imports
            .get(&barrel)
            .into_iter()
            .flatten()
            .filter(|(key, _)| key.starts_with(WILDCARD))
            .map(|(_, source)| source.clone())
            .collect();
        let mut reached = HashSet::new();
        let mut cut = false;
        for source in sources {
            let exported = format!("{source}{DOT}{name}");
            let (target, branch_cut) = self.follow(&exported);
            cut = cut || branch_cut;
            let registered =
                self.tables.registry.contains(&target) && !self.tables.private.contains(&target);
            let a_module = target != exported
                && self.tables.js_ts_module(&target).as_deref() == Some(target.as_str());
            if registered || a_module {
                reached.insert(target);
            }
        }
        let star = (reached.len() == 1)
            .then(|| reached.into_iter().next())
            .flatten();
        let following = star.map(|star| Step {
            module: self.tables.modules.contains_key(&star),
            qn: star,
            local: false,
        });
        (following, cut)
    }
}

/// A xorshift generator, so each graph is the same on every run.
struct Random(u64);

impl Random {
    fn below(&mut self, bound: usize) -> usize {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        (self.0 % bound as u64) as usize
    }

    fn one_in(&mut self, odds: usize) -> bool {
        self.below(odds) == 0
    }
}

/// How many random graphs the walk is held to Python's on.
const GRAPHS: usize = 4_000;
/// The names a random graph's modules define, export and import.
const NAMES: [&str; 4] = ["x", "y", "default", "ns"];

/// A random graph of up to ten modules: some names defined, some of those
/// private, exports of a module's own names, of other modules' and of whole
/// modules, `export *` sources and imports, cycles among them all.
fn random_graph(random: &mut Random) -> (Graph, HashSet<String>, Vec<String>) {
    let mut graph = Graph::default();
    let mut private = HashSet::new();
    let modules: Vec<String> = (0..2 + random.below(9))
        .map(|k| format!("proj.m{k}"))
        .collect();
    let defined = 2 + random.below(6);
    for module in &modules {
        graph.module(module);
        graph.imports.entry(module.clone()).or_default();
        for name in NAMES {
            if random.one_in(defined) {
                let natural = format!("{module}.{name}");
                let registered =
                    graph
                        .registry
                        .register(natural, name.to_owned(), Label::Class, (1, 0), None);
                if random.one_in(5) {
                    private.insert(registered);
                }
            }
        }
    }
    for module in &modules {
        for name in NAMES {
            let other = &modules[random.below(modules.len())];
            let export = match random.below(10) {
                0 => (
                    format!("{module}.{}", NAMES[random.below(4)]),
                    ExportKind::Local,
                ),
                1 | 2 => (
                    format!("{other}.{}", NAMES[random.below(4)]),
                    ExportKind::Reexport,
                ),
                3 => (other.clone(), ExportKind::Namespace),
                _ => continue,
            };
            let (target, kind) = export;
            graph
                .exports
                .entry(module.clone())
                .or_default()
                .push((name.to_owned(), Export { target, kind }));
        }
        for _ in 0..random.below(4) {
            let source = &modules[random.below(modules.len())];
            graph.star(module, source);
        }
        for name in NAMES {
            if random.one_in(4) {
                let other = &modules[random.below(modules.len())];
                let target = format!("{other}.{}", NAMES[random.below(4)]);
                graph
                    .imports
                    .entry(module.clone())
                    .or_default()
                    .push((name.to_owned(), target));
            }
        }
    }
    let asked = modules
        .iter()
        .flat_map(|module| {
            ["x", "y", "default", "z", "ns.x", "ns.y"].map(|name| format!("{module}.{name}"))
        })
        .collect();
    (graph, private, asked)
}

#[test]
fn the_walk_answers_as_pythons_on_random_barrel_graphs() {
    let mut random = Random(0x9E37_79B9_7F4A_7C15);
    let mut differences = Vec::new();
    for _ in 0..GRAPHS {
        let (graph, private, asked) = random_graph(&mut random);
        let tables = Tables::new(
            &graph.imports,
            &graph.exports,
            &graph.modules,
            &graph.registry,
            &private,
        );
        for qualified_name in asked {
            let mut python = Recursive {
                tables: &tables,
                path: HashSet::new(),
                settled: HashMap::new(),
            };
            let expected = python.follow(&qualified_name).0;
            let found = Walk::new(&tables).follow(&qualified_name);
            if found != expected {
                differences.push((qualified_name, expected, found));
            }
        }
    }
    assert!(
        differences.is_empty(),
        "{:?}",
        &differences[..differences.len().min(5)]
    );
}
