//! Where a name imported from a Python module leads through the modules that
//! re-export it (`follow_reexports` in `codebase_rag/parsers/utils.py`, asked
//! with `PythonStarRules`): the registered definition the chain reaches, or
//! the last name it reached when it ends anywhere else (a name outside the
//! project, one no module binds, one a later statement took).
//!
//! `from .pkg import run` records the name against `pkg`, which may only
//! import it, so each name is read in the module before its last dot: what
//! that module binds it to is where it goes on. A module's bindings are read
//! the last bound first, a `from mod import *` among them. By which, the
//! caller says (`Rules`):
//!
//! - **The import map** (`python_star_rules`): the module's imports in the
//!   order each name was bound last. A definition is never walked past.
//! - **What its names hold once it has run** (`python_runtime_star_rules`,
//!   `runtime`), on each way through it that is told apart: a definition a
//!   later import took the name from is walked past, a name one way leaves
//!   unbound or two ways bind apart leads nowhere. A module without that is
//!   read by its import map, in the map's own order.
//!
//! A star source binds the name when its `__all__` lists it, or, without
//! one, when it is public and the walk of it got anywhere. Only a name on the
//! current path stops a walk, as the first path to a module can end where the
//! second does not. A walk that met none is settled for the lookup.
//!
//! Python's walk takes each path anew where modules star-import one another
//! in a cycle, which doubles with every layer of them, and calls itself for
//! each star import, which ends at its recursion limit. This one gives up
//! instead, `MOST_ENTERED` names in or `DEEPEST` walks deep, and the name
//! stays as it was asked.

use std::collections::{BTreeSet, HashMap, HashSet};

use super::bindings::ImportTables;
use super::runtime::{RuntimeExports, Value};
use super::PythonFile;
use crate::engine::merge::Registry;

const DOT: char = '.';
/// What every star import's key starts with (`cs.GLOB_ALL`).
const STAR: char = '*';
/// The key of a star import under a condition nothing decides, which may have
/// taken any name (`OPAQUE_STAR`).
const ANY_STAR: &str = "*?";
/// What a name no star import takes starts with (`cs.PY_PRIVATE_PREFIX`).
const PRIVATE: char = '_';
/// How many names a lookup enters before it gives up. Python's walk needs
/// two seconds for as many.
const MOST_ENTERED: usize = 200_000;
/// How many walks may wait for one another. Python's walk takes 3 calls for
/// each at least, of the 1,000 it may make.
const DEEPEST: usize = 330;

/// Which of a module's bindings a name is read in.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Rules {
    /// `python_star_rules`.
    Imports,
    /// `python_runtime_star_rules`.
    Runtime,
}

/// A module's bindings in the order they were made, read from the last back:
/// a name's own, or the star imports after it.
#[derive(Debug, Default)]
struct Scan<V> {
    bound: Vec<(String, V)>,
    places: HashMap<String, usize>,
    stars: Vec<usize>,
}

impl<V> Scan<V> {
    fn new(bound: Vec<(String, V)>) -> Scan<V> {
        let keys = || bound.iter().map(|(key, _)| key).enumerate();
        Scan {
            places: keys().map(|(at, key)| (key.clone(), at)).collect(),
            stars: keys()
                .filter(|(_, key)| key.starts_with(STAR))
                .map(|(at, _)| at)
                .collect(),
            bound,
        }
    }

    /// The bindings that may decide `name`, the last first: the star imports
    /// after the name's own, then that.
    fn of<'s>(&'s self, name: &str) -> impl Iterator<Item = &'s (String, V)> {
        let own = self.places.get(name).copied();
        let after = self.stars.iter().rev().copied();
        after
            .take_while(move |star| own.is_none_or(|own| *star > own))
            .chain(own)
            .map(|at| &self.bound[at])
    }

    fn has(&self, name: &str) -> bool {
        self.places.contains_key(name)
    }
}

/// A name read where a star import may have bound it (`runtime::Late`).
#[derive(Debug)]
struct Late {
    among: Scan<Value>,
    name: String,
    attribute: Option<String>,
}

/// What a module's names hold once it has run (`RuntimeExports`).
#[derive(Debug)]
struct Runtime {
    paths: Vec<Scan<Value>>,
    late: Vec<Late>,
}

impl Runtime {
    fn new(exports: &RuntimeExports) -> Runtime {
        Runtime {
            paths: exports.paths.iter().cloned().map(Scan::new).collect(),
            late: exports
                .late
                .iter()
                .map(|late| Late {
                    among: Scan::new(late.among.clone()),
                    name: late.name.clone(),
                    attribute: late.attribute.clone(),
                })
                .collect(),
        }
    }

    /// `may_bind_name`: whether any way through the module binds `name` or
    /// may.
    fn may_bind(&self, name: &str) -> bool {
        self.paths
            .iter()
            .any(|path| path.has(name) || path.has(ANY_STAR))
    }
}

/// What a walk reads of one module.
#[derive(Debug)]
struct Bindings {
    /// What its `__all__` lists, where it spells one out.
    exported: Option<HashSet<String>>,
    /// Its import map by where each name was bound last.
    imports: Scan<String>,
    /// The line of the statement that bound each of them last, and whether it
    /// does not run with the module (`_import_sites`).
    sites: HashMap<String, (usize, bool)>,
    /// Every target of a name two imports bind apart
    /// (`python_import_rebinds`).
    rebinds: HashMap<String, BTreeSet<String>>,
    /// The names first bound under an `if` or a `try`
    /// (`conditional_imports`).
    conditional: BTreeSet<String>,
    /// What its names hold once it has run, or its import map in its own
    /// order where that is not known.
    runtime: Result<Runtime, Scan<String>>,
    /// The modules it star-imports, in its map's own order.
    stars: Vec<String>,
    /// Whether its star imports count: a notebook's or a script's do not
    /// (`_is_python_module`).
    is_module: bool,
}

impl Bindings {
    fn new(file: &PythonFile, is_module: bool) -> Bindings {
        let ImportTables {
            mapping,
            order,
            sites,
            rebinds,
            conditional,
            ..
        } = &file.bindings;
        let in_order = match order {
            None => mapping.clone(),
            Some(order) => {
                let targets: HashMap<&String, &String> = mapping
                    .iter()
                    .map(|(name, target)| (name, target))
                    .collect();
                let target = |name: &String| {
                    let target = targets.get(name)?;
                    Some((name.clone(), (*target).clone()))
                };
                order.iter().filter_map(target).collect()
            }
        };
        let runtime = file.runtime.as_ref().map(Runtime::new);
        Bindings {
            exported: file
                .exported
                .as_ref()
                .map(|exported| exported.iter().cloned().collect()),
            imports: Scan::new(in_order),
            sites: mapping
                .iter()
                .zip(sites)
                .map(|((name, _), site)| (name.clone(), (site.at.0, site.scope.is_some())))
                .collect(),
            rebinds: rebinds.iter().cloned().collect(),
            conditional: conditional.clone(),
            runtime: runtime.ok_or_else(|| Scan::new(mapping.clone())),
            stars: mapping
                .iter()
                .filter(|(name, _)| name.starts_with(STAR))
                .map(|(_, source)| source.clone())
                .collect(),
            is_module,
        }
    }

    /// Whether the module's `__all__` lists `name`; None without one.
    fn lists(&self, name: &str) -> Option<bool> {
        self.exported
            .as_ref()
            .map(|exported| exported.contains(name))
    }
}

/// What the walks over a project's Python modules read of each.
#[derive(Debug, Default)]
pub struct Tables {
    modules: HashMap<String, Bindings>,
}

impl Tables {
    /// The tables of `files`, whose imports are pointed at Python's own
    /// modules already (`fold`); `is_module` says by a file's path whether its
    /// suffix is a Python module's.
    pub fn new(files: &[PythonFile], is_module: impl Fn(&str) -> bool) -> Tables {
        let bindings = |file: &PythonFile| {
            let bindings = Bindings::new(file, is_module(&file.path));
            (file.module_qn.clone(), bindings)
        };
        Tables {
            modules: files.iter().map(bindings).collect(),
        }
    }

    /// What `module_qn` imports: each name and its target.
    pub fn imports(&self, module_qn: &str) -> &[(String, String)] {
        let bindings = self.modules.get(module_qn);
        bindings.map_or(&[], |bindings| &bindings.imports.bound)
    }

    /// Whether an import that binds `name` in `module_qn` may not have run.
    pub fn is_conditional(&self, module_qn: &str, name: &str) -> bool {
        let bindings = self.modules.get(module_qn);
        bindings.is_some_and(|bindings| bindings.conditional.contains(name))
    }

    /// What `module_qn` imports as `name`.
    pub fn target(&self, module_qn: &str, name: &str) -> Option<&str> {
        let imports = &self.modules.get(module_qn)?.imports;
        let at = *imports.places.get(name)?;
        Some(&imports.bound[at].1)
    }

    /// Where the statement that binds `name` in `module_qn` last stands, its
    /// line, and whether it does not run with the module.
    pub fn import_site(&self, module_qn: &str, name: &str) -> Option<(usize, bool)> {
        self.modules.get(module_qn)?.sites.get(name).copied()
    }

    /// The names two imports of `module_qn` bind apart, each with its targets.
    pub fn rebound(&self, module_qn: &str) -> Option<&HashMap<String, BTreeSet<String>>> {
        self.modules
            .get(module_qn)
            .map(|bindings| &bindings.rebinds)
    }

    /// Whether the `__all__` of `module_qn` lists `name`; None where it does
    /// not spell one out.
    pub fn lists(&self, module_qn: &str, name: &str) -> Option<bool> {
        self.modules.get(module_qn)?.lists(name)
    }

    /// `python_star_sources`: the modules `module_qn` star-imports, the last
    /// bound first, and after them those it imports on no way through it.
    pub fn stars(&self, module_qn: &str) -> Vec<&str> {
        let Some(bindings) = self.modules.get(module_qn).filter(|held| held.is_module) else {
            return Vec::new();
        };
        let imports = &bindings.imports;
        let latest = imports.stars.iter().rev();
        let mut stars: Vec<&(String, String)> = latest.map(|at| &imports.bound[*at]).collect();
        if let Ok(runtime) = &bindings.runtime {
            stars.sort_by_key(|(key, _)| !runtime.paths.iter().any(|path| path.has(key)));
        }
        stars
            .into_iter()
            .map(|(_, source)| source.as_str())
            .collect()
    }

    /// `_rebound_by_module`: whether `module_qn` binds `name` itself on each
    /// way through it, below every star import.
    pub fn rebinds(&self, module_qn: &str, name: &str) -> bool {
        let runtime = self
            .modules
            .get(module_qn)
            .and_then(|held| held.runtime.as_ref().ok());
        let below = |path: &Scan<Value>| {
            let own = path.places.get(name);
            own.is_some_and(|own| path.stars.last().is_none_or(|star| own > star))
        };
        runtime.is_some_and(|ran| !ran.paths.is_empty() && ran.paths.iter().all(below))
    }

    /// `_star_binds`: whether a star import of `source` binds `name`: None
    /// where the source lists nothing, which binds a public name if it has
    /// it.
    pub fn lends(&self, source: &str, name: &str) -> Option<bool> {
        let bindings = self.modules.get(source);
        let listed = bindings.and_then(|bindings| bindings.lists(name));
        listed.or_else(|| name.starts_with(PRIVATE).then_some(false))
    }

    /// `may_bind_name`: whether any way through `module_qn` binds `name` or
    /// may; not for a module nothing says that of.
    pub fn may_bind(&self, module_qn: &str, name: &str) -> bool {
        let bindings = self.modules.get(module_qn);
        let runtime = bindings.and_then(|bindings| bindings.runtime.as_ref().ok());
        runtime.is_some_and(|runtime| runtime.may_bind(name))
    }

    /// Whether what the names of `module_qn` hold once it has run is known
    /// (`python_runtime_exports`).
    pub fn has_run(&self, module_qn: &str) -> bool {
        let bindings = self.modules.get(module_qn);
        bindings.is_some_and(|bindings| bindings.runtime.is_ok())
    }

    /// The modules `module_qn` star-imports, in the order its import map
    /// holds them: each where it was star-imported first.
    pub fn stars_as_mapped(&self, module_qn: &str) -> &[String] {
        let bindings = self.modules.get(module_qn);
        bindings.map_or(&[], |bindings| &bindings.stars)
    }

    /// `follow_reexports`: where `qualified_name` leads by `rules` among the
    /// definitions of `registry`.
    pub fn follow(&self, qualified_name: &str, registry: &Registry, rules: Rules) -> String {
        if rules == Rules::Imports && registry.contains(qualified_name) {
            return qualified_name.to_owned();
        }
        let mut walk = Walk {
            tables: self,
            registry,
            rules,
            path: HashSet::new(),
            settled: HashMap::new(),
            shadowed: HashSet::new(),
            waiting: 0,
            entered: 0,
        };
        let (reached, _) = walk.follow(qualified_name.to_owned());
        if walk.gave_up() {
            return qualified_name.to_owned();
        }
        reached
    }
}

/// What a module's bindings say of a name.
#[derive(Debug, Clone, PartialEq, Eq)]
enum Found {
    /// None of them binds it.
    Nothing,
    /// One may have taken it, to what nothing says (`_STAR_SHADOWED`).
    Shadowed,
    Name(String),
}

impl Found {
    fn name(self) -> Option<String> {
        match self {
            Found::Name(name) => Some(name),
            Found::Nothing | Found::Shadowed => None,
        }
    }
}

/// What a star import says of a name.
enum Star {
    /// Its source keeps the name to itself: it lists others, or the name is
    /// private.
    Kept,
    /// The source may have it, but the walk of it got nowhere.
    Unreached,
    Name(String),
}

/// One lookup (`_ImportMapWalk`). What its steps answer stands beside
/// whether a name on the path cut the walk short: such an answer depends on
/// the path that reached it.
struct Walk<'t> {
    tables: &'t Tables,
    registry: &'t Registry,
    rules: Rules,
    path: HashSet<String>,
    settled: HashMap<String, String>,
    /// The names something took to what nothing says.
    shadowed: HashSet<String>,
    /// How many walks wait for the one under way.
    waiting: usize,
    /// How many names the lookup entered, past `MOST_ENTERED` once it gave
    /// up.
    entered: usize,
}

impl<'t> Walk<'t> {
    fn gave_up(&self) -> bool {
        self.entered > MOST_ENTERED
    }

    /// Whether as many walks wait as may, which gives the lookup up.
    fn is_too_deep(&mut self) -> bool {
        let is_deep = self.waiting >= DEEPEST;
        if is_deep {
            self.entered = MOST_ENTERED + 1;
        }
        is_deep
    }

    fn runtime(&self, module_qn: &str) -> Option<&'t Runtime> {
        let bindings = self.tables.modules.get(module_qn)?;
        bindings
            .runtime
            .as_ref()
            .ok()
            .filter(|_| self.rules == Rules::Runtime)
    }

    /// Where `current` leads, and whether the path cut the walk short.
    fn follow(&mut self, mut current: String) -> (String, bool) {
        self.is_too_deep();
        let mut entered = Vec::new();
        let mut cut = false;
        while !self.gave_up() {
            let Some((module_qn, name)) = current.rsplit_once(DOT) else {
                break;
            };
            if let Some(settled) = self.settled.get(&current) {
                current = settled.clone();
                break;
            }
            let registered = self.registry.contains(&current);
            // A later import may have taken the name from the definition.
            if registered && self.runtime(module_qn).is_none() {
                break;
            }
            if self.path.contains(&current) {
                cut = true;
                break;
            }
            self.path.insert(current.clone());
            self.entered += 1;
            let (following, step_cut) = self.step(module_qn, name);
            cut |= step_cut;
            entered.push(current.clone());
            match following.filter(|following| *following != current) {
                Some(following) => current = following,
                None => {
                    if registered {
                        self.shadowed.remove(&current);
                    }
                    break;
                }
            }
        }
        for name in &entered {
            self.path.remove(name);
        }
        if self.shadowed.contains(&current) {
            self.shadowed.extend(entered.iter().cloned());
        }
        if !cut {
            let settled = entered.into_iter().map(|name| (name, current.clone()));
            self.settled.extend(settled);
        }
        (current, cut)
    }

    /// The same of a name another walk waits for.
    fn wait_for(&mut self, name: String) -> (String, bool) {
        self.waiting += 1;
        let reached = self.follow(name);
        self.waiting -= 1;
        reached
    }

    /// `_python_latest_binding`: what `module_qn` binds `name` to.
    fn step(&mut self, module_qn: &str, name: &str) -> (Option<String>, bool) {
        let tables = self.tables;
        let Some(bindings) = tables.modules.get(module_qn) else {
            return (None, false);
        };
        let imports = match (self.rules, &bindings.runtime) {
            (Rules::Imports, _) => &bindings.imports,
            (Rules::Runtime, Ok(runtime)) => return self.ran(module_qn, runtime, name),
            (Rules::Runtime, Err(imports)) => imports,
        };
        let mut cut = false;
        for (key, target) in imports.of(name) {
            if key == name {
                return (Some(target.clone()).filter(|name| !name.is_empty()), cut);
            }
            let (found, star_cut) = self.star(target, name);
            cut |= star_cut;
            if let Star::Name(found) = found {
                return (Some(found), cut);
            }
        }
        (None, cut)
    }

    /// Where a star import of `source` leads `name`.
    fn star(&mut self, source: &str, name: &str) -> (Star, bool) {
        let lent = self.tables.lends(source, name);
        if lent == Some(false) {
            return (Star::Kept, false);
        }
        let asked = format!("{source}{DOT}{name}");
        let (found, cut) = self.wait_for(asked.clone());
        // A name the source lists, or one it binds (the walk left it), is
        // this star's even when it leads outside the project.
        let binds = lent.is_some() || self.registry.contains(&found) || (found != asked && !cut);
        let found = if binds {
            Star::Name(found)
        } else {
            Star::Unreached
        };
        (found, cut)
    }

    /// `_python_runtime_binding`: what `name` holds once the module has run,
    /// on every way through it.
    fn ran(&mut self, module_qn: &str, runtime: &'t Runtime, name: &str) -> (Option<String>, bool) {
        let mut cut = false;
        let mut steps: Vec<String> = Vec::new();
        let mut missing = false;
        let mut shadowed = false;
        for path in &runtime.paths {
            let (found, path_cut) = self.held(runtime, path, name);
            cut |= path_cut;
            match found {
                Found::Shadowed => shadowed = true,
                Found::Nothing => missing = true,
                Found::Name(step) if steps.contains(&step) => {}
                Found::Name(step) => steps.push(step),
            }
            // Bound on one way and not on another.
            shadowed |= missing && !steps.is_empty();
            if shadowed {
                break;
            }
        }
        if steps.len() > 1 && !shadowed {
            let mut reached: Option<String> = None;
            for step in &steps {
                let (target, step_cut) = self.wait_for(step.clone());
                cut |= step_cut;
                shadowed = reached.as_ref().is_some_and(|reached| *reached != target);
                if shadowed {
                    break;
                }
                reached = Some(target);
            }
            steps = reached.into_iter().collect();
        }
        if shadowed {
            self.shadowed.insert(format!("{module_qn}{DOT}{name}"));
            return (None, cut);
        }
        (steps.pop(), cut)
    }

    /// `_resolve_runtime_entries`: what `name` holds among `bound`, the
    /// bindings of one way through the module or those around a late read.
    fn held(&mut self, runtime: &'t Runtime, bound: &'t Scan<Value>, name: &str) -> (Found, bool) {
        let mut cut = false;
        for (key, value) in bound.of(name) {
            if key == ANY_STAR {
                return (Found::Shadowed, cut);
            }
            match value {
                Value::Target(source) if key != name => {
                    let (found, star_cut) = self.ran_star(source, name);
                    cut |= star_cut;
                    if found != Found::Nothing {
                        return (found, cut);
                    }
                }
                _ if key != name => {}
                Value::Target(target) => return (Found::Name(target.clone()), cut),
                Value::Unknown => return (Found::Shadowed, cut),
                Value::Late(at) => {
                    let (found, late_cut) = self.late(runtime, *at);
                    return (found, cut | late_cut);
                }
            }
        }
        (Found::Nothing, cut)
    }

    /// `_resolve_deferred_binding`: what a late read came to.
    fn late(&mut self, runtime: &'t Runtime, at: usize) -> (Found, bool) {
        let Some(late) = runtime.late.get(at) else {
            return (Found::Shadowed, false);
        };
        // What it saw may be a late read in turn, as in a module that writes
        // `x = x` after one star import and the next: each waits for the one
        // before it.
        if self.is_too_deep() {
            return (Found::Shadowed, true);
        }
        self.waiting += 1;
        let (base, cut) = self.held(runtime, &late.among, &late.name);
        self.waiting -= 1;
        let Some(base) = base.name() else {
            return (Found::Shadowed, cut);
        };
        let Some(attribute) = &late.attribute else {
            return (Found::Name(base), cut);
        };
        let (base, base_cut) = self.wait_for(base);
        (
            Found::Name(format!("{base}{DOT}{attribute}")),
            cut | base_cut,
        )
    }

    /// `_resolve_runtime_star`: what a star import of `source` binds `name`
    /// to in a module that has run. A source that binds the name to what
    /// nothing says takes it too.
    fn ran_star(&mut self, source: &str, name: &str) -> (Found, bool) {
        let (found, cut) = self.star(source, name);
        let found = match found {
            Star::Kept => Found::Nothing,
            Star::Name(found) => Found::Name(found),
            Star::Unreached => {
                let may_bind = self.runtime(source).is_some_and(|ran| ran.may_bind(name));
                let asked = format!("{source}{DOT}{name}");
                if may_bind || self.shadowed.contains(&asked) {
                    Found::Shadowed
                } else {
                    Found::Nothing
                }
            }
        };
        (found, cut)
    }
}

#[cfg(test)]
mod tests;
