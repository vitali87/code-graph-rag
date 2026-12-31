//! Where an import of a JS/TS module's name leads through the barrels
//! re-exporting it (`follow_js_reexports` in
//! `codebase_rag/parsers/js_ts/reexports.py`): the registered definition the
//! chain reaches, or the last name it reached when it ends anywhere else (a
//! name no barrel exports, two star sources exporting it, a cycle, a default
//! export known by no name). The fold's deferred bases read it
//! (`bases`); the call pass will too.
//!
//! A module two `export *` paths reach is walked on each; only a step on the
//! current path stops a walk. A walk that met no step on the path is
//! settled for the lookup; a walk a cycle cut is kept with the steps it met
//! and those it entered, and taken again while the path holds every step it
//! met and none it entered: a walk reads the path only by asking whether a
//! step is on it, so each answer is then the same. Barrels that converge on
//! one barrel and lead back to an ancestor are so walked once each, not once
//! per path to them, which doubled the work per layer (review on #4012).
//! The cut walks of one walk share one copy of the steps it entered, and a
//! lookup keeps and takes again cut walks only up to `CUT_WALK_BUDGET`
//! steps, past which it walks each again: some graphs would otherwise keep
//! the square of their size. This is Python's `_ReexportWalk` (#4017) step
//! for step, budget included, so the two answer alike on every graph; one
//! thing differs, in no answer:
//!
//! - **The walk keeps its own stack.** Each star source and namespace is a
//!   frame on a stack the walk holds, not a call, so a chain of barrels as
//!   long as a generated project makes does not grow the thread's stack.

use std::collections::{BTreeMap, HashMap, HashSet};
use std::rc::Rc;

use super::tables::{Export, ExportKind, Exports, ASSIGNED};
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

/// The locals each module destructured from a module's object
/// (`js_member_imports`), by module.
pub type Members<'a> = HashMap<&'a str, HashSet<&'a str>>;

/// What the walk reads: the import maps and export tables by module, the
/// locals bound to a property of a module's object, the modules by name, the
/// registry, the definitions their modules do not export
/// (`is_module_private`), and the modules a missing file's import named
/// (`_js_missing_file_modules`); and each module's exports, bindings and
/// `export *` sources by name, made once for every walk over the tables, as
/// Python's dicts answer them: a barrel of many names read whole for each
/// of many bases costs the square of their number.
pub struct Tables<'a> {
    pub imports: &'a BTreeMap<String, Vec<(String, String)>>,
    pub exports: &'a HashMap<String, Exports>,
    pub modules: &'a BTreeMap<String, Module>,
    pub registry: &'a Registry,
    pub private: &'a HashSet<String>,
    pub members: &'a Members<'a>,
    pub missing: &'a HashSet<String>,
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
        members: &'a Members<'a>,
        missing: &'a HashSet<String>,
    ) -> Tables<'a> {
        Tables {
            imports,
            exports,
            modules,
            registry,
            private,
            members,
            missing,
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

    /// What `barrel` exports as `name`.
    pub fn export(&self, barrel: &str, name: &str) -> Option<&'a Export> {
        self.lookup.exports.get(barrel)?.get(name).copied()
    }

    /// Whether one value is the whole of a module's exports
    /// (`module.exports = Base`), as the export table holds it.
    pub fn assigns_exports(&self, module_qn: &str) -> bool {
        self.export(module_qn, ASSIGNED).is_some()
    }

    /// `module_qn_for_entity`: the module a definition is declared in, the
    /// longest prefix of its name that is one.
    pub fn declaring_module<'q>(&self, qualified_name: &'q str) -> Option<&'q str> {
        let mut current = qualified_name;
        while let Some((module_qn, _)) = split_last(current) {
            if self.modules.contains_key(module_qn) {
                return Some(module_qn);
            }
            current = module_qn;
        }
        None
    }

    /// `is_js_member_import`: whether `name` in `module_qn` was destructured
    /// from a module's object.
    pub fn is_member_import(&self, module_qn: &str, name: &str) -> bool {
        self.members
            .get(module_qn)
            .is_some_and(|names| names.contains(name))
    }

    /// Whether an import named `module_qn` by a file that is not there, and
    /// no module took the name: a specifier with an extension names no
    /// directory's index (#3661).
    fn names_missing_file(&self, module_qn: &str) -> bool {
        self.missing.contains(module_qn) && !self.modules.contains_key(module_qn)
    }

    /// `_effective_member`: whether reading the name as a property rather
    /// than an import changes where it leads, which only a `.default` of a
    /// module with an `export =` does. Every other step keeps `member`
    /// unset, so that a walk meets it as the one step it is.
    fn effective_member(&self, qualified_name: &str, member: bool) -> bool {
        if !member {
            return false;
        }
        let mut current = qualified_name;
        while let Some((module_qn, name)) = split_last(current) {
            if let Some(barrel) = self.js_ts_module(module_qn) {
                return name == DEFAULT && self.export(&barrel, ASSIGNED).is_some();
            }
            current = module_qn;
        }
        false
    }

    /// What `module_qn`'s import map binds `name` to.
    pub fn imported(&self, module_qn: &str, name: &str) -> Option<&'a String> {
        self.lookup.imports.get(module_qn)?.get(name).copied()
    }

    /// `module_qn`'s `export *` sources, in the order its map holds them.
    pub fn stars(&self, module_qn: &str) -> &[&'a String] {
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
/// `member` reads a module's `default` as the property of that name, where an
/// import of it reads what `export = ...` assigns.
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
struct Step {
    qn: String,
    local: bool,
    module: bool,
    member: bool,
}

impl Step {
    fn export(qn: String) -> Step {
        Step {
            qn,
            local: false,
            module: false,
            member: false,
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

/// A step the walk entered, by the order it was first entered in.
type Id = usize;

/// What one lookup may keep of the walks cycles cut, counted in steps
/// (`_CUT_WALK_BUDGET`): the steps they met, the shared trails, and the
/// steps a reuse copies onto the trail. Past it the lookup keeps and takes
/// again no cut walk, and walks each again, which changes no answer: a long
/// chain whose steps each meet another ancestor, or many barrels
/// re-exporting one long cut chain, would otherwise keep the square of
/// their size. Converging barrels keep a few hundred steps.
const CUT_WALK_BUDGET: usize = 100_000;

/// Maximum step entries and cut-walk reuse checks one lookup may perform
/// before stopping as incomplete, so adversarial graphs cannot stall a
/// lookup after `CUT_WALK_BUDGET` fills.
pub const WALK_STEP_BUDGET: usize = 1_000_000;

/// Error returned when a re-export lookup reaches `WALK_STEP_BUDGET`, letting
/// callers fall back rather than treating the lookup as a missing export.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct WalkBudgetExceeded;

impl std::fmt::Display for WalkBudgetExceeded {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("JS/TS re-export lookup exceeded its work limit")
    }
}

impl std::error::Error for WalkBudgetExceeded {}

/// What a walk read of the path: whether it met a step on it, which cuts
/// the walk there (`cut`), and which of the steps it met were on the path
/// before the walk began (`met`), not entered by the walk itself.
#[derive(Default)]
struct Walked {
    cut: bool,
    met: HashSet<Id>,
}

impl Walked {
    fn join(&mut self, other: Walked) {
        self.cut = self.cut || other.cut;
        if self.met.len() < other.met.len() {
            let smaller = std::mem::replace(&mut self.met, other.met);
            self.met.extend(smaller);
        } else {
            self.met.extend(other.met);
        }
    }
}

/// A walk a cycle cut: where it ended, the steps on the path before it that
/// it met, and the steps it entered, with those of the cut walks it took
/// again in place of walking them, each once: `trail` from `start` on. The
/// cut walks of one frame share its trail, so a long cycle keeps one copy
/// of its steps, not one per step it entered.
struct CutWalk {
    qn: String,
    exported: bool,
    met: Box<[Id]>,
    trail: Rc<[Id]>,
    start: usize,
}

impl CutWalk {
    fn size(&self) -> usize {
        self.trail.len() - self.start
    }

    fn entered(&self) -> &[Id] {
        &self.trail[self.start..]
    }
}

/// The steps one frame entered, from its first step on, each once and in
/// the order it last stands on the trail: what the walk from any of its
/// steps entered is then a run of them to the end, so all its cut walks
/// share one copy.
struct SharedTrail {
    steps: Rc<[Id]>,
    start: usize,
    /// Where each of `steps` last stands, from `start`.
    lasts: Vec<usize>,
    last: HashMap<Id, usize>,
}

impl SharedTrail {
    fn new(trail: &[Id], start: usize) -> SharedTrail {
        // Read from the end, each step is first seen where it last stands.
        let mut last = HashMap::new();
        let mut steps = Vec::new();
        let mut lasts = Vec::new();
        for (offset, &id) in trail[start..].iter().enumerate().rev() {
            if let std::collections::hash_map::Entry::Vacant(entry) = last.entry(id) {
                entry.insert(offset);
                steps.push(id);
                lasts.push(offset);
            }
        }
        steps.reverse();
        lasts.reverse();
        SharedTrail {
            steps: steps.into(),
            start,
            lasts,
            last,
        }
    }

    /// Where the steps the walk from `place` entered begin: those standing
    /// on the trail at `place` or after it.
    fn first(&self, place: usize) -> usize {
        let offset = place - self.start;
        self.lasts.partition_point(|&last| last < offset)
    }

    /// The steps of `met` the walk from `place` on did not enter itself:
    /// those that stand nowhere on the trail from there.
    fn not_entered(&self, met: HashSet<Id>, place: usize) -> HashSet<Id> {
        let offset = place - self.start;
        met.into_iter()
            .filter(|id| self.last.get(id).is_none_or(|&last| last < offset))
            .collect()
    }
}

/// One walk on the stack: the step it stands at, the trail places of the
/// steps it entered, in order, what each of those steps' own lookups read
/// of the path, and what the walk read where it ended.
struct Frame {
    step: Step,
    places: Vec<usize>,
    walks: Vec<Walked>,
    /// What the walks the step waits for read, joined so far.
    waited: Walked,
    end: Walked,
    wait: Wait,
    /// Whether the walk ended at a definition an export names, not where a
    /// name led nowhere.
    exported: bool,
}

impl Frame {
    fn new(step: Step) -> Frame {
        Frame {
            step,
            places: Vec::new(),
            walks: Vec::new(),
            waited: Walked::default(),
            end: Walked::default(),
            wait: Wait::Running,
            exported: true,
        }
    }

    /// Move on to `following`, if any; whether the walk goes on from it. A
    /// namespace has reached its module: walked on, `src.lib.ops` would
    /// read as the `ops` export of `src/lib/index.ts`.
    fn take(&mut self, following: Option<Step>) -> bool {
        let goes_on = following.as_ref().is_some_and(|step| !step.module);
        self.exported = following.is_some();
        if let Some(step) = following {
            self.step = step;
        }
        if !goes_on {
            self.wait = Wait::Done;
        }
        goes_on
    }

    /// The walks the step waited for are done: what they read is its own.
    fn waited(&mut self) {
        self.walks.push(std::mem::take(&mut self.waited));
    }
}

/// What a step leads to: the next step at once (None where the walk ends),
/// or another walk to wait for first.
enum Next {
    Step(Option<Step>),
    Walk(Wait, Step),
}

/// Where a walk ended: the name, and whether an export names it
/// (`Frame::exported`).
type Ended = (String, bool);

/// One lookup's walk.
pub struct Walk<'a> {
    tables: &'a Tables<'a>,
    /// Whether only what a module exports is passed on: a declaration it
    /// keeps to itself is looked past, not reached (`_require_exported`).
    require_exported: bool,
    /// Each step entered, by id.
    ids: HashMap<Step, Id>,
    /// By id, whether the step is on the current path.
    path: Vec<bool>,
    /// The steps entered, in order, and in place of a cut walk taken again
    /// the steps it entered: what a walk entered is the trail from its
    /// first step on.
    trail: Vec<Id>,
    settled: HashMap<Id, Ended>,
    cut: HashMap<Id, CutWalk>,
    /// How many steps the cut walks kept and taken again hold, against
    /// `CUT_WALK_BUDGET`.
    kept: usize,
    /// Total step entries and cut-walk reuse checks charged against
    /// `WALK_STEP_BUDGET`.
    work: usize,
    /// How many steps the lookup entered, which reuse keeps to one per
    /// step where a cycle leaves every path's answer the same.
    #[cfg(test)]
    entered: usize,
    /// The longest the trail grew.
    #[cfg(test)]
    longest: usize,
}

impl<'a> Walk<'a> {
    pub fn new(tables: &'a Tables<'a>) -> Walk<'a> {
        Walk {
            tables,
            require_exported: false,
            ids: HashMap::new(),
            path: Vec::new(),
            trail: Vec::new(),
            settled: HashMap::new(),
            cut: HashMap::new(),
            kept: 0,
            work: 0,
            #[cfg(test)]
            entered: 0,
            #[cfg(test)]
            longest: 0,
        }
    }

    /// A walk that passes on only what modules export.
    pub fn exported(tables: &'a Tables<'a>) -> Walk<'a> {
        Walk {
            require_exported: true,
            ..Walk::new(tables)
        }
    }

    /// Where the import of `qualified_name` leads, or `Err(WalkBudgetExceeded)`
    /// if the lookup reaches `WALK_STEP_BUDGET`. `member` says that the name
    /// was read as a property of a module's object.
    pub fn try_follow(
        &mut self,
        qualified_name: &str,
        member: bool,
    ) -> Result<String, WalkBudgetExceeded> {
        self.walk(qualified_name, member)
            .map(|(reached, _)| reached)
    }

    /// The definition the import of `qualified_name` leads to; None where it
    /// leads to nothing a module exports.
    pub fn try_follow_exported(
        &mut self,
        qualified_name: &str,
    ) -> Result<Option<String>, WalkBudgetExceeded> {
        self.walk(qualified_name, false)
            .map(|(reached, exported)| exported.then_some(reached))
    }

    fn walk(&mut self, qualified_name: &str, member: bool) -> Result<Ended, WalkBudgetExceeded> {
        let mut frames = vec![Frame::new(self.reached(qualified_name.to_owned(), member))];
        while let Some(frame) = frames.last_mut() {
            match self.run(frame) {
                Ok(Some(nested)) => {
                    frames.push(Frame::new(nested));
                    continue;
                }
                Ok(None) => {}
                Err(exceeded) => {
                    for active in &frames {
                        for &place in &active.places {
                            self.path[self.trail[place]] = false;
                        }
                    }
                    return Err(exceeded);
                }
            }
            let Some(done) = frames.pop() else {
                break;
            };
            let (reached, walked) = self.finish(done);
            let Some(waiting) = frames.last_mut() else {
                return Ok(reached);
            };
            if let Some(nested) = self.deliver(waiting, reached, walked) {
                frames.push(Frame::new(nested));
            }
        }
        Ok((qualified_name.to_owned(), false))
    }

    /// Where the import of `qualified_name` leads (test helper expecting the
    /// lookup to finish within `WALK_STEP_BUDGET`).
    #[cfg(test)]
    pub fn follow(&mut self, qualified_name: &str) -> String {
        self.try_follow(qualified_name, false)
            .expect("re-export walk exceeded WALK_STEP_BUDGET")
    }

    /// The step at a module's export of `qualified_name`, read as `member`
    /// where that makes a difference.
    fn reached(&self, qualified_name: String, member: bool) -> Step {
        let member = self.tables.effective_member(&qualified_name, member);
        Step {
            member,
            ..Step::export(qualified_name)
        }
    }

    /// The frame's walk carried on until it ends (None) or must wait for
    /// the walk of the name given.
    fn run(&mut self, frame: &mut Frame) -> Result<Option<Step>, WalkBudgetExceeded> {
        if !matches!(frame.wait, Wait::Running) {
            return Ok(None);
        }
        loop {
            let step = &frame.step;
            if self.tables.registry.contains(&step.qn)
                && (step.local || !self.not_own_export(&step.qn))
            {
                return Ok(None);
            }
            if let Some((reached, end)) = self.recall(step)? {
                frame.exported = reached.as_ref().is_some_and(|(_, exported)| *exported);
                if let Some((reached, _)) = reached {
                    frame.step = Step::export(reached);
                }
                frame.end = end;
                return Ok(None);
            }
            if self.work >= WALK_STEP_BUDGET {
                return Err(WalkBudgetExceeded);
            }
            self.work += 1;
            let id = self.enter(step);
            frame.places.push(self.trail.len());
            self.trail.push(id);
            self.grew();
            match self.next(&frame.step) {
                Next::Step(following) => {
                    frame.walks.push(Walked::default());
                    if !frame.take(following) {
                        return Ok(None);
                    }
                }
                Next::Walk(wait, nested) => {
                    frame.wait = wait;
                    return Ok(Some(nested));
                }
            }
        }
    }

    /// The step put on the path, by its id.
    fn enter(&mut self, step: &Step) -> Id {
        #[cfg(test)]
        {
            self.entered += 1;
        }
        let id = match self.ids.get(step) {
            Some(&id) => id,
            None => {
                let id = self.path.len();
                self.ids.insert(step.clone(), id);
                self.path.push(false);
                id
            }
        };
        self.path[id] = true;
        id
    }

    /// Notes how long the trail grew, for the tests that bound it.
    fn grew(&mut self) {
        #[cfg(test)]
        {
            self.longest = self.longest.max(self.trail.len());
        }
    }

    /// Where the walk from `step` ends without walking it, if known, and
    /// what it read of the path: a settled walk, a cut walk whose every
    /// answer from the path would be the same, or `step` itself (None)
    /// when the path holds it.
    fn recall(
        &mut self,
        step: &Step,
    ) -> Result<Option<(Option<Ended>, Walked)>, WalkBudgetExceeded> {
        let Some(&id) = self.ids.get(step) else {
            return Ok(None);
        };
        if let Some(settled) = self.settled.get(&id) {
            return Ok(Some((Some(settled.clone()), Walked::default())));
        }
        if let Some(cut) = self.cut.get(&id) {
            if is_reusable(&self.path, self.kept, &mut self.work, cut)? {
                self.kept += cut.size();
                self.trail.extend_from_slice(cut.entered());
                let walked = Walked {
                    cut: true,
                    met: cut.met.iter().copied().collect(),
                };
                let reached = (cut.qn.clone(), cut.exported);
                self.grew();
                return Ok(Some((Some(reached), walked)));
            }
        }
        Ok(self.path[id].then(|| {
            let walked = Walked {
                cut: true,
                met: HashSet::from([id]),
            };
            (None, walked)
        }))
    }

    /// The walk ended: each step it entered ends where it does and leaves
    /// the path. A step read what its own lookup read and what the steps
    /// after it read, and the steps it met that it entered itself were not
    /// on the path before it. Settled when that met no step on the path,
    /// else kept as a cut walk while the budget lasts.
    fn finish(&mut self, frame: Frame) -> (Ended, Walked) {
        let Frame {
            step,
            places,
            walks,
            end,
            exported,
            ..
        } = frame;
        for &place in &places {
            self.path[self.trail[place]] = false;
        }
        let mut walked = end;
        let mut shared: Option<SharedTrail> = None;
        for (&place, own) in places.iter().zip(walks).rev() {
            walked.join(own);
            let id = self.trail[place];
            if !walked.cut {
                self.settled.insert(id, (step.qn.clone(), exported));
                continue;
            }
            if self.kept >= CUT_WALK_BUDGET {
                // No cut walk is kept or taken again past the budget, so
                // what this one met is never read.
                walked = Walked {
                    cut: true,
                    met: HashSet::new(),
                };
                continue;
            }
            let shared = match &mut shared {
                Some(shared) => shared,
                None => {
                    // Made at the last step a cycle cut, once: every step
                    // before it was cut too, as a cut walk's steps all are.
                    let made = SharedTrail::new(&self.trail, places[0]);
                    self.kept += made.steps.len();
                    shared.insert(made)
                }
            };
            walked.met = shared.not_entered(std::mem::take(&mut walked.met), place);
            self.kept += walked.met.len();
            let cut = CutWalk {
                qn: step.qn.clone(),
                exported,
                met: walked.met.iter().copied().collect(),
                trail: Rc::clone(&shared.steps),
                start: shared.first(place),
            };
            self.cut.insert(id, cut);
        }
        if let Some(&first) = places.first() {
            if !walked.cut || self.kept >= CUT_WALK_BUDGET {
                // A walk that met no step on the path ends the same
                // wherever it is reached, which is why it is settled, so
                // the cut walks around it need not stay off the steps it
                // entered. Past the budget no cut walk is kept, so nothing
                // reads the trail again.
                self.trail.truncate(first);
            }
        }
        ((step.qn, exported), walked)
    }

    /// What a walk the frame waited for reached, `target`: the frame takes
    /// it in and goes on, or waits for the next star source's walk, named.
    fn deliver(
        &mut self,
        frame: &mut Frame,
        (target, exported): Ended,
        walked: Walked,
    ) -> Option<Step> {
        frame.waited.join(walked);
        let published = exported || !self.require_exported;
        match std::mem::replace(&mut frame.wait, Wait::Running) {
            Wait::Namespace { module_qn, name } => {
                let following = (published
                    && target != module_qn
                    && self.tables.js_ts_module(&target).is_some())
                .then(|| self.reached(format!("{target}{DOT}{name}"), true));
                frame.waited();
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
                if published && self.passes_on(&target, source, &name) {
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
                    return Some(Step::export(nested));
                }
                frame.waited();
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

    /// `_not_own_export`: the module publishes the name for another binding,
    /// or, where only what it exports counts, for none.
    fn not_own_export(&self, qualified_name: &str) -> bool {
        if self.require_exported && self.tables.private.contains(qualified_name) {
            return true;
        }
        let export = split_last(qualified_name).and_then(|(module_qn, name)| {
            let barrel = self.tables.js_ts_module(module_qn)?;
            self.tables.export(&barrel, name)
        });
        export.map_or(self.require_exported, |export| {
            export.target != qualified_name
        })
    }

    fn next(&self, step: &Step) -> Next {
        if step.local {
            return Next::Step(self.binding(&step.qn));
        }
        self.export(&step.qn, step.member)
    }

    fn export(&self, qualified_name: &str, member: bool) -> Next {
        let Some((module_qn, name)) = split_last(qualified_name) else {
            return Next::Step(None);
        };
        if self.tables.names_missing_file(module_qn) {
            return Next::Step(None);
        }
        let Some(barrel) = self.tables.js_ts_module(module_qn) else {
            // A member of a namespace a barrel re-exports, looked up in the
            // module the namespace names.
            let wait = Wait::Namespace {
                module_qn: module_qn.to_owned(),
                name: name.to_owned(),
            };
            return Next::Walk(wait, self.reached(module_qn.to_owned(), member));
        };
        // Under `esModuleInterop` an import of a module's default reads the
        // whole value of its `export =`, where a property lookup
        // (`ops.default()`, `const { default: fn } = require("./obj")`)
        // reads the property named `default`.
        let assigned = (name == DEFAULT && !member)
            .then(|| self.tables.export(&barrel, ASSIGNED))
            .flatten();
        if let Some(export) = assigned.or_else(|| self.tables.export(&barrel, name)) {
            let (local, module) = (
                export.kind == ExportKind::Local,
                export.kind == ExportKind::Namespace,
            );
            let member = self
                .tables
                .effective_member(&export.target, export.kind == ExportKind::Member);
            return Next::Step(Some(Step {
                qn: export.target.clone(),
                local,
                module,
                member,
            }));
        }
        // `export *` passes on neither the default nor the whole module an
        // `export =` publishes.
        if name == DEFAULT || name == ASSIGNED {
            return Next::Step(None);
        }
        // `_star_source`: each `export *` source's `name`, walked in turn. A
        // file the project does not hold exports nothing, and its name is no
        // namespace this barrel exports.
        let sources: Vec<String> = self
            .tables
            .stars(&barrel)
            .iter()
            .filter(|source| {
                self.tables.js_ts_module(source).is_some()
                    || self
                        .tables
                        .registry
                        .contains(&format!("{source}{DOT}{name}"))
            })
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
        Next::Walk(wait, Step::export(nested))
    }

    /// `_binding`: a binding the module exports but does not define is its
    /// import of it.
    fn binding(&self, qualified_name: &str) -> Option<Step> {
        let (module_qn, name) = split_last(qualified_name).unwrap_or(("", qualified_name));
        self.tables.imported(module_qn, name).map(|imported| {
            let member = self.tables.is_member_import(module_qn, name);
            self.reached(imported.clone(), member)
        })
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
    /// ambiguous, and nothing is guessed. The walk that reached a definition
    /// is done, so the definition is a binding of its own module, not looked
    /// up again as an export of its declared name.
    fn star_step(&self, reached: HashSet<String>) -> Option<Step> {
        if reached.len() != 1 {
            return None;
        }
        let star = reached.into_iter().next()?;
        let module = self.tables.modules.contains_key(&star);
        Some(Step {
            qn: star,
            local: !module,
            module,
            member: false,
        })
    }
}

/// Within the cache budget, and every answer the path gives the cut walk the
/// same: it holds every step the walk met and none it entered, charging each
/// path check against `WALK_STEP_BUDGET`.
fn is_reusable(
    path: &[bool],
    kept: usize,
    work: &mut usize,
    cut: &CutWalk,
) -> Result<bool, WalkBudgetExceeded> {
    if kept + cut.size() > CUT_WALK_BUDGET {
        return Ok(false);
    }
    for &met in &cut.met {
        if *work >= WALK_STEP_BUDGET {
            return Err(WalkBudgetExceeded);
        }
        *work += 1;
        if !path[met] {
            return Ok(false);
        }
    }
    for &entered in cut.entered() {
        if *work >= WALK_STEP_BUDGET {
            return Err(WalkBudgetExceeded);
        }
        *work += 1;
        if path[entered] {
            return Ok(false);
        }
    }
    Ok(true)
}
