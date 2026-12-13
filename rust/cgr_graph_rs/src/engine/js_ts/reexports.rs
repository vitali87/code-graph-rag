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
//! remembered, as Python's `_ReexportWalk` does.

use std::collections::{BTreeMap, HashMap, HashSet};

use super::tables::{ExportKind, Exports};
use super::Grammar;
use crate::engine::merge::{Module, Registry};

const DOT: char = '.';
/// A directory's entry module (`cs.JS_INDEX_STEM`).
const INDEX: &str = "index";
/// What a module's `export *` sources are held under in its map.
const WILDCARD: char = '*';
/// A default export's name (`cs.TS_EXPORT_DEFAULT`).
const DEFAULT: &str = "default";

/// What the walk reads: the import maps and export tables by module, the
/// modules by name, the registry, and the definitions their modules do not
/// export (`is_module_private`).
pub struct Tables<'a> {
    pub imports: &'a BTreeMap<String, Vec<(String, String)>>,
    pub exports: &'a HashMap<String, Exports>,
    pub modules: &'a BTreeMap<String, Module>,
    pub registry: &'a Registry,
    pub private: &'a HashSet<String>,
}

impl Tables<'_> {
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

    fn export(&self, barrel: &str, name: &str) -> Option<&super::tables::Export> {
        self.exports
            .get(barrel)?
            .iter()
            .find(|(held, _)| held == name)
            .map(|(_, export)| export)
    }

    fn imported(&self, module_qn: &str, name: &str) -> Option<&String> {
        self.imports
            .get(module_qn)?
            .iter()
            .find(|(local, _)| local == name)
            .map(|(_, target)| target)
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

/// One lookup's walk.
pub struct Walk<'a> {
    tables: &'a Tables<'a>,
    path: HashSet<Step>,
    settled: HashMap<Step, String>,
}

impl<'a> Walk<'a> {
    pub fn new(tables: &'a Tables<'a>) -> Walk<'a> {
        Walk {
            tables,
            path: HashSet::new(),
            settled: HashMap::new(),
        }
    }

    /// Where the import of `qualified_name` leads.
    pub fn follow(&mut self, qualified_name: &str) -> String {
        self.walk(qualified_name).0
    }

    /// The name reached, and whether a cycle cut the walk short.
    fn walk(&mut self, qualified_name: &str) -> (String, bool) {
        let mut step = Step::export(qualified_name.to_owned());
        let mut entered: Vec<Step> = Vec::new();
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

    fn next(&mut self, step: &Step) -> (Option<Step>, bool) {
        if step.local {
            return (self.binding(&step.qn), false);
        }
        self.export(&step.qn)
    }

    fn export(&mut self, qualified_name: &str) -> (Option<Step>, bool) {
        let Some((module_qn, name)) = split_last(qualified_name) else {
            return (None, false);
        };
        let Some(barrel) = self.tables.js_ts_module(module_qn) else {
            // A member of a namespace a barrel re-exports, looked up in the
            // module the namespace names.
            let (namespace, cut) = self.walk(module_qn);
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
        let (star, cut) = self.star_source(&barrel, name);
        let Some(star) = star else {
            return (None, cut);
        };
        let module = self.tables.modules.contains_key(&star);
        let step = Step {
            qn: star,
            local: false,
            module,
        };
        (Some(step), cut)
    }

    /// `_binding`: a binding the module exports but does not define is its
    /// import of it.
    fn binding(&self, qualified_name: &str) -> Option<Step> {
        let (module_qn, name) = split_last(qualified_name).unwrap_or(("", qualified_name));
        self.tables
            .imported(module_qn, name)
            .map(|imported| Step::export(imported.clone()))
    }

    /// `_star_source`: the one definition the module's `export *` sources
    /// export `name` as, when exactly one does.
    fn star_source(&mut self, barrel: &str, name: &str) -> (Option<String>, bool) {
        let sources: Vec<String> = self
            .tables
            .imports
            .get(barrel)
            .into_iter()
            .flatten()
            .filter(|(key, _)| key.starts_with(WILDCARD))
            .map(|(_, source)| source.clone())
            .collect();
        let mut reached: HashSet<String> = HashSet::new();
        let mut cut = false;
        for source in sources {
            let exported = format!("{source}{DOT}{name}");
            let (target, branch_cut) = self.walk(&exported);
            cut = cut || branch_cut;
            let registered =
                self.tables.registry.contains(&target) && !self.tables.private.contains(&target);
            let a_module = target != exported
                && self.tables.js_ts_module(&target).as_deref() == Some(target.as_str());
            if registered || a_module {
                reached.insert(target);
            }
        }
        if reached.len() == 1 {
            (reached.into_iter().next(), cut)
        } else {
            (None, cut)
        }
    }
}
