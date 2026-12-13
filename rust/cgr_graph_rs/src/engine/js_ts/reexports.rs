//! Where an import of a JS/TS module's name leads through the barrels
//! re-exporting it (`follow_js_reexports` in
//! `codebase_rag/parsers/js_ts/reexports.py`): the registered definition the
//! chain reaches, or the last name it reached when it ends anywhere else (a
//! name no barrel exports, two star sources exporting it, a cycle, a default
//! export known by no name). The fold's deferred bases read it
//! (`bases`); the call pass will too.
//!
//! A module two `export *` paths reach is walked on each; only a step on the
//! current path stops a walk, and a step settled without meeting a cycle is
//! remembered, as Python's `_ReexportWalk` does. Two things differ from
//! Python's recursion, neither in what a walk answers:
//!
//! - **The walk keeps its own stack.** Each star source and namespace is a
//!   frame on a stack the walk holds, not a call, so a chain of barrels as
//!   long as a generated project makes does not grow the thread's stack.
//! - **A walk a cycle cut is remembered when the cycle stayed inside it.**
//!   Python never remembers a cut walk, since what it answers can depend on
//!   the path that reached it, so converging `export *` paths above a cycle
//!   are each walked again, the work doubling per layer. A step whose walk
//!   led back to no step on the path at or below its own place met only
//!   cycles of steps it entered itself, which no path reaching it changes:
//!   it answers the same from any path, and is answered from memory. A step
//!   a cycle leads back to is walked again each time, as in Python.

use std::collections::{BTreeMap, HashMap, HashSet};

use super::tables::{Export, ExportKind, Exports};
use super::Grammar;
use crate::engine::merge::{Module, Registry};

#[cfg(test)]
mod tests;

const DOT: char = '.';
/// A directory's entry module (`cs.JS_INDEX_STEM`).
const INDEX: &str = "index";
/// What a module's `export *` sources are held under in its map.
const WILDCARD: char = '*';
/// A default export's name (`cs.TS_EXPORT_DEFAULT`).
const DEFAULT: &str = "default";

/// What the walk reads: the import maps and export tables by module, the
/// modules by name, the registry, and the definitions their modules do not
/// export (`is_module_private`); and each module's exports, bindings and
/// `export *` sources by name, made once for every walk over the tables, as
/// Python's dicts answer them: a barrel of many names read whole for each
/// of many bases costs the square of their number.
pub struct Tables<'a> {
    pub imports: &'a BTreeMap<String, Vec<(String, String)>>,
    pub exports: &'a HashMap<String, Exports>,
    pub modules: &'a BTreeMap<String, Module>,
    pub registry: &'a Registry,
    pub private: &'a HashSet<String>,
    lookup: Lookup<'a>,
}

/// The tables' entries by module and name. A name is in a module's table
/// once (a later export or binding of it replaces its target in place), so
/// the first entry of a name is its only one.
#[derive(Default)]
struct Lookup<'a> {
    exports: HashMap<&'a str, HashMap<&'a str, &'a Export>>,
    imports: HashMap<&'a str, HashMap<&'a str, &'a String>>,
    stars: HashMap<&'a str, Vec<&'a String>>,
}

impl<'a> Lookup<'a> {
    fn new(
        imports: &'a BTreeMap<String, Vec<(String, String)>>,
        exports: &'a HashMap<String, Exports>,
    ) -> Lookup<'a> {
        let mut lookup = Lookup::default();
        for (module_qn, table) in exports {
            let named = lookup.exports.entry(module_qn.as_str()).or_default();
            for (name, export) in table {
                named.entry(name.as_str()).or_insert(export);
            }
        }
        for (module_qn, bindings) in imports {
            let named = lookup.imports.entry(module_qn.as_str()).or_default();
            for (local, target) in bindings {
                named.entry(local.as_str()).or_insert(target);
                if local.starts_with(WILDCARD) {
                    lookup
                        .stars
                        .entry(module_qn.as_str())
                        .or_default()
                        .push(target);
                }
            }
        }
        lookup
    }
}

impl<'a> Tables<'a> {
    pub fn new(
        imports: &'a BTreeMap<String, Vec<(String, String)>>,
        exports: &'a HashMap<String, Exports>,
        modules: &'a BTreeMap<String, Module>,
        registry: &'a Registry,
        private: &'a HashSet<String>,
    ) -> Tables<'a> {
        Tables {
            imports,
            exports,
            modules,
            registry,
            private,
            lookup: Lookup::new(imports, exports),
        }
    }

    /// `js_ts_module_qn`: the JS/TS module a specifier's name names, itself
    /// or its directory's index.
    pub fn js_ts_module(&self, module_qn: &str) -> Option<String> {
        [module_qn.to_owned(), format!("{module_qn}{DOT}{INDEX}")]
            .into_iter()
            .find(|candidate| {
                self.modules
                    .get(candidate)
                    .is_some_and(|module| Grammar::of(&module.language).is_some())
            })
    }

    fn export(&self, barrel: &str, name: &str) -> Option<&'a Export> {
        self.lookup.exports.get(barrel)?.get(name).copied()
    }

    /// What `module_qn`'s import map binds `name` to.
    pub fn imported(&self, module_qn: &str, name: &str) -> Option<&'a String> {
        self.lookup.imports.get(module_qn)?.get(name).copied()
    }

    /// `module_qn`'s `export *` sources, in the order its map holds them.
    fn stars(&self, module_qn: &str) -> &[&'a String] {
        self.lookup
            .stars
            .get(module_qn)
            .map_or(&[][..], Vec::as_slice)
    }
}

/// `qn.rpartition(".")`: the part before the last dot and the part after,
/// None without a dot.
fn split_last(qualified_name: &str) -> Option<(&str, &str)> {
    let at = qualified_name.rfind(DOT)?;
    Some((&qualified_name[..at], &qualified_name[at + 1..]))
}

/// A name the walk reached: a module's export, one of its own bindings
/// (`local`), or a whole module a namespace export names (`module`).
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
struct Step {
    qn: String,
    local: bool,
    module: bool,
}

impl Step {
    fn export(qn: String) -> Step {
        Step {
            qn,
            local: false,
            module: false,
        }
    }
}

/// What a frame's walk does next.
#[derive(Debug)]
enum Wait {
    /// It goes on from its step.
    Running,
    /// It ends at its step.
    Done,
    /// It waits for the walk of a namespace's name, whose member `name` it
    /// goes on to (`math.add` through `export * as math`).
    Namespace { module_qn: String, name: String },
    /// It waits for the walk of each `export *` source's `name` in turn,
    /// `next` the one walked now, with the definitions those before reached.
    Star {
        name: String,
        sources: Vec<String>,
        next: usize,
        reached: HashSet<String>,
    },
}

/// One walk on the stack: the step it stands at, the steps it entered, in
/// order, and whether a cycle cut it short.
struct Frame {
    step: Step,
    entered: Vec<Step>,
    cut: bool,
    wait: Wait,
}

impl Frame {
    fn new(qualified_name: String) -> Frame {
        Frame {
            step: Step::export(qualified_name),
            entered: Vec::new(),
            cut: false,
            wait: Wait::Running,
        }
    }

    /// Move on to `following`, if any; whether the walk goes on from it. A
    /// namespace has reached its module: walked on, `src.lib.ops` would
    /// read as the `ops` export of `src/lib/index.ts`.
    fn take(&mut self, following: Option<Step>) -> bool {
        let goes_on = following.as_ref().is_some_and(|step| !step.module);
        if let Some(step) = following {
            self.step = step;
        }
        if !goes_on {
            self.wait = Wait::Done;
        }
        goes_on
    }
}

/// What a step leads to: the next step at once (None where the walk ends),
/// or another walk to wait for first.
enum Next {
    Step(Option<Step>),
    Walk(Wait, String),
}

/// One lookup's walk.
pub struct Walk<'a> {
    tables: &'a Tables<'a>,
    /// Each step on the current path, by its place on it.
    path: HashMap<Step, usize>,
    /// By place on the path, the lowest place a cycle met while the step
    /// there was walked led back to (`usize::MAX` for none yet).
    lows: Vec<usize>,
    settled: HashMap<Step, String>,
    /// Each step whose walk only cycles it entered itself cut short, with
    /// what it reached.
    known: HashMap<Step, String>,
}

impl<'a> Walk<'a> {
    pub fn new(tables: &'a Tables<'a>) -> Walk<'a> {
        Walk {
            tables,
            path: HashMap::new(),
            lows: Vec::new(),
            settled: HashMap::new(),
            known: HashMap::new(),
        }
    }

    /// Where the import of `qualified_name` leads.
    pub fn follow(&mut self, qualified_name: &str) -> String {
        let mut frames = vec![Frame::new(qualified_name.to_owned())];
        while let Some(frame) = frames.last_mut() {
            if let Some(nested) = self.run(frame) {
                frames.push(Frame::new(nested));
                continue;
            }
            let Some(done) = frames.pop() else {
                break;
            };
            let (reached, cut) = self.finish(done);
            let Some(waiting) = frames.last_mut() else {
                return reached;
            };
            if let Some(nested) = self.deliver(waiting, reached, cut) {
                frames.push(Frame::new(nested));
            }
        }
        qualified_name.to_owned()
    }

    /// The frame's walk carried on until it ends (None) or must wait for
    /// the walk of the name given.
    fn run(&mut self, frame: &mut Frame) -> Option<String> {
        if !matches!(frame.wait, Wait::Running) {
            return None;
        }
        loop {
            let step = &frame.step;
            if self.tables.registry.contains(&step.qn)
                && (step.local || !self.exported_as_another(&step.qn))
            {
                return None;
            }
            if let Some(settled) = self.settled.get(step) {
                frame.step = Step::export(settled.clone());
                return None;
            }
            if let Some(known) = self.known.get(step) {
                frame.step = Step::export(known.clone());
                frame.cut = true;
                return None;
            }
            if let Some(&at) = self.path.get(step) {
                self.met(at);
                frame.cut = true;
                return None;
            }
            self.path.insert(step.clone(), self.lows.len());
            self.lows.push(usize::MAX);
            frame.entered.push(step.clone());
            match self.next(step) {
                Next::Step(following) => {
                    if !frame.take(following) {
                        return None;
                    }
                }
                Next::Walk(wait, nested) => {
                    frame.wait = wait;
                    return Some(nested);
                }
            }
        }
    }

    /// A cycle met the step at place `at`: the step walked now, at the top
    /// of the path, leads back to it.
    fn met(&mut self, at: usize) {
        if let Some(top) = self.lows.last_mut() {
            *top = (*top).min(at);
        }
    }

    /// The walk ended: its steps leave the path, each passing what it met
    /// to the step below it, and are settled when no cycle cut the walk, or
    /// known when every cycle that cut it was one the step entered itself.
    fn finish(&mut self, frame: Frame) -> (String, bool) {
        let Frame {
            step, entered, cut, ..
        } = frame;
        for left in entered.iter().rev() {
            let at = self.path.remove(left).unwrap_or(usize::MAX);
            let low = self.lows.pop().unwrap_or(usize::MAX);
            if let Some(below) = self.lows.last_mut() {
                *below = (*below).min(low);
            }
            if cut && low > at {
                self.known.insert(left.clone(), step.qn.clone());
            }
        }
        if !cut {
            for left in entered {
                self.settled.insert(left, step.qn.clone());
            }
        }
        (step.qn, cut)
    }

    /// What a walk the frame waited for reached, `target`: the frame takes
    /// it in and goes on, or waits for the next star source's walk, named.
    fn deliver(&mut self, frame: &mut Frame, target: String, cut: bool) -> Option<String> {
        frame.cut = frame.cut || cut;
        match std::mem::replace(&mut frame.wait, Wait::Running) {
            Wait::Namespace { module_qn, name } => {
                let following = (target != module_qn
                    && self.tables.js_ts_module(&target).is_some())
                .then(|| Step::export(format!("{target}{DOT}{name}")));
                frame.take(following);
                None
            }
            Wait::Star {
                name,
                sources,
                next,
                mut reached,
            } => {
                let source = sources.get(next).map_or("", String::as_str);
                if self.passes_on(&target, source, &name) {
                    reached.insert(target);
                }
                let next = next + 1;
                if let Some(source) = sources.get(next) {
                    let nested = format!("{source}{DOT}{name}");
                    frame.wait = Wait::Star {
                        name,
                        sources,
                        next,
                        reached,
                    };
                    return Some(nested);
                }
                frame.take(self.star_step(reached));
                None
            }
            // A frame that is not waiting is handed no walk.
            other => {
                frame.wait = other;
                None
            }
        }
    }

    /// `_exported_as_another`: the module publishes the name for another
    /// binding.
    fn exported_as_another(&self, qualified_name: &str) -> bool {
        let Some((module_qn, name)) = split_last(qualified_name) else {
            return false;
        };
        let Some(barrel) = self.tables.js_ts_module(module_qn) else {
            return false;
        };
        self.tables
            .export(&barrel, name)
            .is_some_and(|export| export.target != qualified_name)
    }

    fn next(&self, step: &Step) -> Next {
        if step.local {
            return Next::Step(self.binding(&step.qn));
        }
        self.export(&step.qn)
    }

    fn export(&self, qualified_name: &str) -> Next {
        let Some((module_qn, name)) = split_last(qualified_name) else {
            return Next::Step(None);
        };
        let Some(barrel) = self.tables.js_ts_module(module_qn) else {
            // A member of a namespace a barrel re-exports, looked up in the
            // module the namespace names.
            let wait = Wait::Namespace {
                module_qn: module_qn.to_owned(),
                name: name.to_owned(),
            };
            return Next::Walk(wait, module_qn.to_owned());
        };
        if let Some(export) = self.tables.export(&barrel, name) {
            return Next::Step(Some(Step {
                qn: export.target.clone(),
                local: export.kind == ExportKind::Local,
                module: export.kind == ExportKind::Namespace,
            }));
        }
        if name == DEFAULT {
            return Next::Step(None);
        }
        // `_star_source`: each `export *` source's `name`, walked in turn.
        let sources: Vec<String> = self
            .tables
            .stars(&barrel)
            .iter()
            .map(|source| (*source).clone())
            .collect();
        let Some(first) = sources.first() else {
            return Next::Step(None);
        };
        let nested = format!("{first}{DOT}{name}");
        let wait = Wait::Star {
            name: name.to_owned(),
            sources,
            next: 0,
            reached: HashSet::new(),
        };
        Next::Walk(wait, nested)
    }

    /// `_binding`: a binding the module exports but does not define is its
    /// import of it.
    fn binding(&self, qualified_name: &str) -> Option<Step> {
        let (module_qn, name) = split_last(qualified_name).unwrap_or(("", qualified_name));
        self.tables
            .imported(module_qn, name)
            .map(|imported| Step::export(imported.clone()))
    }

    /// Whether `export * from source` passes on what the walk of its `name`
    /// reached: a definition its module exports, or a module a namespace
    /// export moved it to.
    fn passes_on(&self, target: &str, source: &str, name: &str) -> bool {
        let registered =
            self.tables.registry.contains(target) && !self.tables.private.contains(target);
        registered
            || (target != format!("{source}{DOT}{name}")
                && self.tables.js_ts_module(target).as_deref() == Some(target))
    }

    /// The one definition the module's `export *` sources export the name
    /// as, when exactly one does: two reaching different ones make it
    /// ambiguous, and nothing is guessed.
    fn star_step(&self, reached: HashSet<String>) -> Option<Step> {
        if reached.len() != 1 {
            return None;
        }
        let star = reached.into_iter().next()?;
        let module = self.tables.modules.contains_key(&star);
        Some(Step {
            qn: star,
            local: false,
            module,
        })
    }
}
