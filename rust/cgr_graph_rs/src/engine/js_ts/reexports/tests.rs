//! The re-export walk on barrel graphs too large or too tangled for a
//! recursion that walks each path again: a long chain, and converging
//! `export *` paths above a cycle or leading back to the root; and on many
//! small random graphs, against Python's walk as it was written before it
//! took cut walks again (#4017), which every answer must equal.

use std::collections::{BTreeMap, HashMap, HashSet};
use std::rc::Rc;
use std::time::{Duration, Instant};

use super::{split_last, Id, Members, Step, Tables, Walk, CUT_WALK_BUDGET, DEFAULT, DOT, WILDCARD};
use crate::engine::js_ts::tables::{Export, ExportKind, Exports, ASSIGNED};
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
/// registered with each module's exports of its own, by module name, the
/// locals destructured from a module's object, each `(module, local)`, and
/// the modules a missing file's import named.
#[derive(Default)]
struct Graph {
    imports: BTreeMap<String, Vec<(String, String)>>,
    exports: HashMap<String, Exports>,
    modules: BTreeMap<String, Module>,
    registry: Registry,
    members: Vec<(String, String)>,
    missing: HashSet<String>,
}

impl Graph {
    /// `f` over the walk's tables.
    fn read<T>(&self, private: &HashSet<String>, f: impl FnOnce(&Tables<'_>) -> T) -> T {
        let mut members = Members::new();
        for (module_qn, local) in &self.members {
            members.entry(module_qn).or_default().insert(local);
        }
        f(&Tables::new(
            &self.imports,
            &self.exports,
            &self.modules,
            &self.registry,
            private,
            &members,
            &self.missing,
        ))
    }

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
        self.export(barrel, name, target, ExportKind::Reexport);
    }

    /// `export` of `name` for `target` in `barrel`, as `kind`.
    fn export(&mut self, barrel: &str, name: &str, target: &str, kind: ExportKind) {
        self.module(barrel);
        let export = Export {
            target: target.to_owned(),
            kind,
        };
        self.exports
            .entry(barrel.to_owned())
            .or_default()
            .push((name.to_owned(), export));
    }

    /// `export { <name> }` in `module_qn`, of its own binding `binding`.
    fn local(&mut self, module_qn: &str, name: &str, binding: &str) {
        let target = format!("{module_qn}.{binding}");
        self.export(module_qn, name, &target, ExportKind::Local);
    }

    /// `import { <name> } from ...` in `module_qn`, bound to `target`.
    fn import(&mut self, module_qn: &str, name: &str, target: &str) {
        self.module(module_qn);
        self.imports
            .entry(module_qn.to_owned())
            .or_default()
            .push((name.to_owned(), target.to_owned()));
    }

    /// `name` registered without its module exporting it.
    fn define(&mut self, qualified_name: &str) {
        let (module_qn, name) = split_last(qualified_name).unwrap_or(("", qualified_name));
        self.module(module_qn);
        self.registry.register(
            qualified_name.to_owned(),
            name.to_owned(),
            Label::Class,
            (1, 0),
            None,
        );
    }

    /// Where the import of `qualified_name` leads, within `BUDGET`.
    fn follow(&self, qualified_name: &str) -> String {
        self.walked(qualified_name).0
    }

    /// Where the import of `qualified_name` leads, within `BUDGET`, and how
    /// many steps its walk entered.
    fn walked(&self, qualified_name: &str) -> (String, usize) {
        self.read(&HashSet::new(), |tables| {
            let started = Instant::now();
            let mut walk = Walk::new(tables);
            let reached = walk.follow(qualified_name);
            let elapsed = started.elapsed();
            assert!(elapsed < BUDGET, "{elapsed:?}");
            (reached, walk.entered)
        })
    }

    /// Where `qualified_name` leads read as a property of a module's object.
    fn property(&self, qualified_name: &str) -> String {
        self.read(&HashSet::new(), |tables| {
            Walk::new(tables).try_follow(qualified_name, true).unwrap()
        })
    }

    /// Where the import of `qualified_name` leads, within `BUDGET`; where
    /// the walk that never took a cut walk again leads; and how many steps
    /// the walk held: its trail at its longest, and what its cut walks
    /// keep, each shared trail once.
    fn held(&self, qualified_name: &str) -> (String, String, usize) {
        self.read(&HashSet::new(), |tables| {
            let started = Instant::now();
            let mut walk = Walk::new(tables);
            let reached = walk.follow(qualified_name);
            let elapsed = started.elapsed();
            assert!(elapsed < BUDGET, "{elapsed:?}");
            let mut trails = HashSet::new();
            let kept: usize = walk
                .cut
                .values()
                .map(|cut| {
                    let first = trails.insert(Rc::as_ptr(&cut.trail).cast::<Id>());
                    cut.met.len() + if first { cut.trail.len() } else { 0 }
                })
                .sum();
            let mut python = Recursive {
                tables,
                path: HashSet::new(),
                settled: HashMap::new(),
            };
            let expected = python.follow(qualified_name, false).0;
            (reached, expected, walk.longest + kept)
        })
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
    let elapsed = graph.read(&HashSet::new(), |tables| {
        let started = Instant::now();
        for k in 0..ALIASES {
            let reached = Walk::new(tables).follow(&format!("proj.barrel.A{k}"));
            assert_eq!(reached, format!("proj.lib.C{k}"));
        }
        started.elapsed()
    });

    assert!(elapsed < BUDGET, "{elapsed:?}");
}

#[test]
fn a_barrel_of_missing_files_is_walked_once() {
    // A starred file that is not checked in was looked up as a namespace of
    // the barrel, which asked every other star about it.
    let mut graph = Graph::default();
    for k in 0..LAYERS {
        graph.star("proj.src", &format!("proj.src.m{k}"));
    }
    graph.star("proj.src", "proj.src.real");
    graph.class("proj.src.real", "Found");
    assert_eq!(
        graph.walked("proj.src.Found"),
        ("proj.src.real.Found".to_owned(), 1)
    );
    assert_eq!(graph.follow("proj.src.Other"), "proj.src.Other");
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

    // Each barrel is entered once: `l{k}`, `a{k}` and `b{k}` per layer, and
    // the last; for a name no barrel exports, the definition's module too.
    let barrels = 3 * LAYERS + 1;
    assert_eq!(
        graph.walked("proj.l0.Base"),
        ("proj.def.Base".to_owned(), barrels)
    );
    assert_eq!(graph.follow("proj.a0.Base"), "proj.def.Base");
    let missing = ("proj.l0.Other".to_owned(), barrels + 1);
    assert_eq!(graph.walked("proj.l0.Other"), missing);
}

#[test]
fn converging_paths_that_lead_back_to_the_root_are_walked_once_each() {
    // The root re-exports two barrels, each layer's two barrels re-export
    // both of the next layer's, and the last layer's re-export the root and
    // the definition (review on #4012). Every walk below the root meets it
    // on the path, so none is settled; each is taken again on the second
    // path to it while the root is on the path and none of its own steps
    // is. Walked again instead, the lookup takes 2^30 walks.
    const DEPTH: usize = 30;
    let mut graph = Graph::default();
    let layer = |k: usize| -> [String; 2] { ["a", "b"].map(|side| format!("proj.{side}{k}")) };
    for barrel in layer(0) {
        graph.star("proj.root", &barrel);
    }
    for k in 0..DEPTH - 1 {
        for barrel in layer(k) {
            for next in layer(k + 1) {
                graph.star(&barrel, &next);
            }
        }
    }
    for barrel in layer(DEPTH - 1) {
        graph.star(&barrel, "proj.root");
        graph.star(&barrel, "proj.def");
    }
    graph.class("proj.def", "Base");

    // The root and each layer's two barrels, once each; for a name no
    // barrel exports, the definition's module too.
    let barrels = 2 * DEPTH + 1;
    assert_eq!(
        graph.walked("proj.root.Base"),
        ("proj.def.Base".to_owned(), barrels)
    );
    let missing = ("proj.root.Missing".to_owned(), barrels + 1);
    assert_eq!(graph.walked("proj.root.Missing"), missing);
}

#[test]
fn a_chain_of_diamonds_whose_last_layer_re_exports_the_first_is_walked_once_each() {
    // Each layer's barrel re-exports two barrels that both re-export the
    // next layer's, and the last re-exports the first and the definition
    // (review on #4003). The edge back to the first barrel cuts every walk
    // below it, so none is settled; each is taken again on the second path
    // to it. Walked again instead, each diamond doubles the walks of the
    // last barrel: 2^30 for these.
    const DIAMONDS: usize = 30;
    let mut graph = Graph::default();
    for k in 0..DIAMONDS {
        let next = format!("proj.l{}", k + 1);
        for side in ["a", "b"] {
            let through = format!("proj.{side}{k}");
            graph.star(&format!("proj.l{k}"), &through);
            graph.star(&through, &next);
        }
    }
    let last = format!("proj.l{DIAMONDS}");
    graph.star(&last, "proj.l0");
    graph.star(&last, "proj.def");
    graph.class("proj.def", "Base");

    // `l{k}`, `a{k}` and `b{k}` per layer and the last, once each; for a
    // name no barrel exports, the definition's module too.
    let barrels = 3 * DIAMONDS + 1;
    assert_eq!(
        graph.walked("proj.l0.Base"),
        ("proj.def.Base".to_owned(), barrels)
    );
    let missing = ("proj.l0.Other".to_owned(), barrels + 1);
    assert_eq!(graph.walked("proj.l0.Other"), missing);
}

#[test]
fn a_long_cycle_keeps_one_copy_of_its_steps() {
    // `m0` re-exports `m1.X`, and so on round to `m0`: every step is cut by
    // the cycle. Each keeping a copy of the steps after it, one lookup held
    // the square of the ring's length (review on #4017); the cut walks of
    // one walk share one.
    const RING: usize = 3_000;
    let mut graph = Graph::default();
    for k in 0..RING {
        let next = format!("p.m{}.X", (k + 1) % RING);
        graph.reexport(&format!("p.m{k}"), "X", &next);
    }

    let (reached, expected, held) = graph.held("p.m0.X");

    assert_eq!((reached.as_str(), expected.as_str()), ("p.m0.X", "p.m0.X"));
    assert!(held <= 4 * RING, "{held}");
}

#[test]
fn a_chain_meeting_another_step_at_each_step_stays_in_budget() {
    // `a0` re-exports `a1.X`, and so on to the last, which re-exports
    // `b.X`, and `b` has `export *` from every `a`: each step of the chain
    // meets another, so each cut walk would keep a set of its own of what
    // it met, two million steps for one lookup (review on #4017). Past the
    // budget the walk keeps no cut walk, and answers as the walk before
    // did.
    const CHAIN_LENGTH: usize = 2_000;
    let mut graph = Graph::default();
    for k in 0..CHAIN_LENGTH {
        let next = if k + 1 < CHAIN_LENGTH {
            format!("p.a{}.X", k + 1)
        } else {
            "p.b.X".to_owned()
        };
        graph.reexport(&format!("p.a{k}"), "X", &next);
        graph.star("p.b", &format!("p.a{k}"));
    }

    let (reached, expected, held) = graph.held("p.a0.X");

    assert_eq!(reached, expected);
    assert!(held <= CUT_WALK_BUDGET + 3 * CHAIN_LENGTH, "{held}");
}

#[test]
fn many_wrappers_of_one_cut_chain_stay_in_budget() {
    // The root has `export *` from each wrapper, each wrapper from the
    // chain's first barrel, and the chain re-exports `X` barrel to barrel
    // back to the root. The chain's walk is cut and taken again under each
    // wrapper, which copies its steps onto the trail and keeps a shared
    // trail of its own: some 640,000 steps for these (review on #4017).
    // Past the budget the walk keeps none, and walks the chain under each
    // wrapper again, as the walk before did.
    const WRAPPERS: usize = 400;
    const CHAIN_LENGTH: usize = 800;
    let mut graph = Graph::default();
    for k in 0..WRAPPERS {
        let wrapper = format!("p.w{k}");
        graph.star("p.root", &wrapper);
        graph.star(&wrapper, "p.c0");
    }
    for k in 0..CHAIN_LENGTH {
        let next = if k + 1 < CHAIN_LENGTH {
            format!("p.c{}.X", k + 1)
        } else {
            "p.root.X".to_owned()
        };
        graph.reexport(&format!("p.c{k}"), "X", &next);
    }

    let (reached, expected, held) = graph.held("p.root.X");

    assert_eq!(
        (reached.as_str(), expected.as_str()),
        ("p.root.X", "p.root.X")
    );
    assert!(
        held <= CUT_WALK_BUDGET + 3 * (WRAPPERS + CHAIN_LENGTH),
        "{held}"
    );
}

// Each case answers otherwise when a cut walk is taken again without the
// check it names (`TestCutWalkReuse` in test_js_ts_reexport_walk_reuse.py).

#[test]
fn a_cut_walk_is_not_taken_again_from_a_step_it_entered() {
    // From `index`, `a` meets itself through `b` and ends ambiguous between
    // `c.X` and `d.X`. Reached from `b`, `a` meets `b` instead and ends at
    // `d.X`, so `b` is ambiguous too and `index` exports nothing. Taken
    // again there, `a` would leave `b` with `c.X` alone to export.
    let mut graph = Graph::default();
    for (barrel, source) in [
        ("p.index", "p.a"),
        ("p.index", "p.b"),
        ("p.a", "p.b"),
        ("p.a", "p.d"),
        ("p.b", "p.a"),
        ("p.b", "p.c"),
    ] {
        graph.star(barrel, source);
    }
    graph.define("p.c.X");
    graph.define("p.d.X");

    assert_eq!(graph.follow("p.index.X"), "p.index.X");
}

#[test]
fn a_cut_walk_is_not_taken_again_once_a_step_it_met_left_the_path() {
    // Under `a`, `s` meets `a` and ends at `d.X`. Reached from `index`, `s`
    // walks `a`, which ends at `e.X`, so `s` is ambiguous and `index`
    // exports nothing. Taken again there, `s` would end at `d.X`.
    let mut graph = Graph::default();
    for (barrel, source) in [
        ("p.index", "p.a"),
        ("p.index", "p.s"),
        ("p.a", "p.s"),
        ("p.a", "p.e"),
        ("p.s", "p.a"),
        ("p.s", "p.d"),
    ] {
        graph.star(barrel, source);
    }
    graph.define("p.d.X");
    graph.define("p.e.X");

    assert_eq!(graph.follow("p.index.X"), "p.index.X");
}

#[test]
fn a_walk_that_took_a_cut_walk_again_entered_its_steps_too() {
    // Under `lib`, `s` meets `lib` and ends at `z.Y`, and `b` takes that
    // walk again. Reached from `entry`, `a` walks `s`, which walks `lib`,
    // where `b` meets `s` on the path and ends nowhere: `lib` ends at
    // `d.Y`, so `s`, `a` and `entry` are ambiguous. Kept as if it had not
    // entered `s`, `b` would end at `z.Y` again, and so would `entry`.
    let mut graph = Graph::default();
    for (barrel, source) in [
        ("p.entry", "p.lib"),
        ("p.entry", "p.a"),
        ("p.lib", "p.a"),
        ("p.lib", "p.b"),
        ("p.lib", "p.d"),
        ("p.a", "p.s"),
        ("p.b", "p.s"),
        ("p.s", "p.z"),
        ("p.s", "p.lib"),
    ] {
        graph.star(barrel, source);
    }
    graph.define("p.z.Y");
    graph.define("p.d.Y");

    assert_eq!(graph.follow("p.entry.Y"), "p.entry.Y");
}

#[test]
fn each_step_of_a_chain_keeps_the_earlier_steps_it_met() {
    // `impl` exports `default` as its binding `X`, which it imports from
    // `mid.Y`, so the chain from `mid.Y` through `impl.default` and
    // `impl.X` leads back to its own first step, which the later two met.
    // Reached from `side` with `mid.Y` off the path, they walk it again and
    // end at `impl.default`. Kept with only what the whole chain met, they
    // would end at `mid.Y`, and `mid.X` would export nothing.
    let mut graph = Graph::default();
    graph.star("p.mid", "p.impl");
    graph.import("p.impl", "X", "p.mid.Y");
    graph.star("p.side", "p.mid");
    graph.star("p.side", "p.impl");
    graph.reexport("p.impl", "X", "p.side.Y");
    graph.local("p.impl", "Y", "default");
    graph.local("p.impl", DEFAULT, "X");
    graph.define("p.impl.default");

    assert_eq!(graph.follow("p.mid.X"), "p.impl.default");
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

// `export = ...` and the property named `default` (review on #4093).

/// `obj` with `export = { default: named, add }` and a default import of it
/// passed on by `barrel`.
fn assigned_object() -> Graph {
    let mut graph = Graph::default();
    graph.define("p.obj.named");
    graph.define("p.obj.add");
    graph.export("p.obj", ASSIGNED, "p.obj", ExportKind::Namespace);
    graph.local("p.obj", DEFAULT, "named");
    graph.local("p.obj", "add", "add");
    graph
}

#[test]
fn a_default_import_reads_the_whole_export_assignment() {
    let graph = assigned_object();

    assert_eq!(graph.follow("p.obj.default"), "p.obj");
    assert_eq!(graph.follow("p.obj.="), "p.obj");
    // Read as a property, `default` is the object's own.
    assert_eq!(graph.property("p.obj.default"), "p.obj.named");
    // Neither reading changes any other name.
    assert_eq!(graph.follow("p.obj.add"), "p.obj.add");
    assert_eq!(graph.property("p.obj.add"), "p.obj.add");
}

#[test]
fn a_barrel_passes_on_whether_it_destructured_the_default() {
    // `import whole from "./obj"; export { whole }` beside
    // `const { default: picked } = require("./obj"); export { picked }`, and
    // `module.exports = { passed }` of a destructured one.
    let mut graph = assigned_object();
    graph.import("p.barrel", "whole", "p.obj.default");
    graph.local("p.barrel", "whole", "whole");
    graph.import("p.barrel", "picked", "p.obj.default");
    graph
        .members
        .push(("p.barrel".to_owned(), "picked".to_owned()));
    graph.local("p.barrel", "picked", "picked");
    graph.export("p.barrel", "passed", "p.obj.default", ExportKind::Member);
    graph.reexport("p.barrel", "again", "p.obj.default");

    assert_eq!(graph.follow("p.barrel.whole"), "p.obj");
    assert_eq!(graph.follow("p.barrel.again"), "p.obj");
    assert_eq!(graph.follow("p.barrel.picked"), "p.obj.named");
    assert_eq!(graph.follow("p.barrel.passed"), "p.obj.named");
}

#[test]
fn a_star_passes_on_neither_the_default_nor_the_whole_module() {
    let mut graph = assigned_object();
    graph.star("p.barrel", "p.obj");

    for name in ["p.barrel.default", "p.barrel.="] {
        assert_eq!(graph.follow(name), name);
    }
    assert_eq!(graph.follow("p.barrel.add"), "p.obj.add");
}

#[test]
fn a_definition_a_star_reached_is_not_looked_up_as_an_export_again() {
    // `src` exports its `Impl` as `Pub`, and another module's `Other` as
    // `Impl`: `Pub` through a barrel is `Impl`, not what `src.Impl` exports.
    let mut graph = Graph::default();
    graph.star("p.barrel", "p.src");
    graph.define("p.src.Impl");
    graph.local("p.src", "Pub", "Impl");
    graph.reexport("p.src", "Impl", "p.other.Other");
    graph.class("p.other", "Other");

    assert_eq!(graph.follow("p.barrel.Pub"), "p.src.Impl");
}

#[test]
fn a_barrel_that_names_a_missing_file_does_not_reach_a_folders_index() {
    // `export { X } from "./lib.js"` with no such file, beside
    // `lib/index.ts`: the specifier names a file, not the folder (#3661).
    let mut graph = Graph::default();
    graph.reexport("p.barrel", "X", "p.lib.X");
    graph.class("p.lib.index", "X");
    assert_eq!(graph.follow("p.barrel.X"), "p.lib.index.X");

    graph.missing.insert("p.lib".to_owned());

    assert_eq!(graph.follow("p.barrel.X"), "p.lib.X");
}

// ------------------------------------------------------------ Python's walk

/// Python's `_ReexportWalk` before #4017: a call per star source and
/// namespace, and no walk a cycle cut remembered.
struct Recursive<'a> {
    tables: &'a Tables<'a>,
    path: HashSet<Step>,
    settled: HashMap<Step, String>,
}

impl Recursive<'_> {
    fn reached(&self, qualified_name: String, member: bool) -> Step {
        Step {
            member: self.effective_member(&qualified_name, member),
            ..Step::export(qualified_name)
        }
    }

    fn effective_member(&self, qualified_name: &str, member: bool) -> bool {
        let Some((module_qn, name)) = split_last(qualified_name).filter(|_| member) else {
            return false;
        };
        match self.tables.js_ts_module(module_qn) {
            Some(barrel) => name == DEFAULT && self.tables.export(&barrel, ASSIGNED).is_some(),
            None => self.effective_member(module_qn, member),
        }
    }

    fn follow(&mut self, qualified_name: &str, member: bool) -> (String, bool) {
        let mut step = self.reached(qualified_name.to_owned(), member);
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
            let member = self.tables.is_member_import(module_qn, name);
            let imported = self.tables.imported(module_qn, name);
            let following = imported.map(|target| self.reached(target.clone(), member));
            return (following, false);
        }
        let Some((module_qn, name)) = split_last(&step.qn) else {
            return (None, false);
        };
        if self.tables.missing.contains(module_qn) && !self.tables.modules.contains_key(module_qn) {
            return (None, false);
        }
        let Some(barrel) = self.tables.js_ts_module(module_qn) else {
            let (namespace, cut) = self.follow(module_qn, step.member);
            if namespace == module_qn || self.tables.js_ts_module(&namespace).is_none() {
                return (None, cut);
            }
            let following = self.reached(format!("{namespace}{DOT}{name}"), true);
            return (Some(following), cut);
        };
        let whole =
            !step.member && name == DEFAULT && self.tables.export(&barrel, ASSIGNED).is_some();
        let lookup = if whole { ASSIGNED } else { name };
        if let Some(export) = self.tables.export(&barrel, lookup) {
            let reached = self.reached(export.target.clone(), export.kind == ExportKind::Member);
            let step = Step {
                local: export.kind == ExportKind::Local,
                module: export.kind == ExportKind::Namespace,
                ..reached
            };
            return (Some(step), false);
        }
        if name == DEFAULT || name == ASSIGNED {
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
            let (target, branch_cut) = self.follow(&exported, false);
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
        let following = star.map(|star| {
            let module = self.tables.modules.contains_key(&star);
            Step {
                local: !module,
                module,
                ..Step::export(star)
            }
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
/// The names a random graph's modules define, export and import; each also
/// exports `=` at times, as `export = ...` does.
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
        for name in NAMES.into_iter().chain([ASSIGNED]) {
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
                4 => (
                    format!("{other}.{}", NAMES[random.below(4)]),
                    ExportKind::Member,
                ),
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
                let target = match random.below(6) {
                    0 => format!("{other}.{ASSIGNED}"),
                    _ => format!("{other}.{}", NAMES[random.below(4)]),
                };
                if random.one_in(3) {
                    graph.members.push((module.clone(), name.to_owned()));
                }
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
            ["x", "y", "default", "=", "z", "ns.x", "ns.y", "ns.default"]
                .map(|name| format!("{module}.{name}"))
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
        graph.read(&private, |tables| {
            let asked = asked.iter().flat_map(|name| [(name, false), (name, true)]);
            for (qualified_name, member) in asked {
                let mut python = Recursive {
                    tables,
                    path: HashSet::new(),
                    settled: HashMap::new(),
                };
                let expected = python.follow(qualified_name, member).0;
                let found = Walk::new(tables)
                    .try_follow(qualified_name, member)
                    .unwrap();
                if found != expected {
                    differences.push((qualified_name.clone(), member, expected, found));
                }
            }
        });
    }
    assert!(
        differences.is_empty(),
        "{:?}",
        &differences[..differences.len().min(5)]
    );
}

#[test]
fn a_diamond_chain_past_the_cut_walk_budget_stops_at_the_work_limit() {
    // 30 converging diamonds whose back edge traverses a shared chain longer
    // than CUT_WALK_BUDGET (review on #4003): once the cut-walk cache fills,
    // the separate work limit stops the lookup cleanly as incomplete instead
    // of re-walking the chain 2^30 times.
    const DIAMONDS: usize = 30;
    const TAIL: usize = CUT_WALK_BUDGET + 1;
    let mut graph = Graph::default();
    for k in 0..DIAMONDS {
        let next = format!("proj.l{}", k + 1);
        for side in ["a", "b"] {
            let through = format!("proj.{side}{k}");
            graph.star(&format!("proj.l{k}"), &through);
            graph.star(&through, &next);
        }
    }
    let last = format!("proj.l{DIAMONDS}");
    graph.star(&last, "proj.c0");
    for k in 0..TAIL {
        let next = if k + 1 < TAIL {
            format!("proj.c{}.Base", k + 1)
        } else {
            "proj.l0.Base".to_owned()
        };
        graph.reexport(&format!("proj.c{k}"), "Base", &next);
    }
    graph.star(&last, "proj.def");
    graph.class("proj.def", "Base");

    let started = Instant::now();
    let outcome = graph.read(&HashSet::new(), |tables| {
        Walk::new(tables).try_follow("proj.l0.Base", false)
    });
    let elapsed = started.elapsed();

    assert_eq!(outcome, Err(super::WalkBudgetExceeded));
    assert!(elapsed < BUDGET, "{elapsed:?}");
}

#[test]
fn a_module_passes_on_what_it_exports_and_no_import_it_keeps() {
    let mut graph = Graph::default();
    graph.class("p.impl", "Base");
    graph.class("p.impl", "Other");
    graph.import("p.index", "Impl", "p.impl.Base");
    graph.import("p.index", "Other", "p.impl.Other");
    graph.local("p.index", "Base", "Impl");

    assert_eq!(graph.follow("p.index.Base"), "p.impl.Base");
    assert_eq!(graph.follow("p.index.Other"), "p.index.Other");
}
