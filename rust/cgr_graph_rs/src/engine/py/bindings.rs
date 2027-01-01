//! What a Python module's imports bind: each name's target, in the order the
//! names were first bound, where each was bound last, the names two imports
//! bind to different targets, those bound only where an `if` or a `try` lets
//! them, and the IMPORTS edges with their sites (`_parse_python_imports` and
//! `_defer_module_import_edges` in
//! `codebase_rag/parsers/import_processor.py`).
//!
//! A target is the name the import means (`resolve`), whether or not a file of
//! the project has it: that is settled once every file is read.

use std::collections::{BTreeSet, HashMap, HashSet};

use super::imports::{ImportStatement, Scope, Site, Written};
use super::resolve::{split_first, Project};
use crate::engine::go::interfaces::Ordered;

/// The key a star import is kept under, before the module's name, and the
/// name its site says it takes (`cs.IMPORTED_NAME_WILDCARD`).
const STAR: &str = "*";
/// Keys that bind no name, so their sites give no alias.
const NO_NAME: [char; 2] = ['*', '.'];
const DOT: char = '.';

/// Where and how an import is written, as its IMPORTS edge says it.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct EdgeSite {
    pub at: Site,
    pub alias: Option<String>,
    /// The name it takes from a module; None for a whole module.
    pub imported: Option<String>,
    /// Why it does not run when its module is imported.
    pub scope: Option<Scope>,
}

impl EdgeSite {
    /// `_import_site_props`.
    fn new(statement: &ImportStatement, key: &str, imported: Option<&str>) -> Self {
        EdgeSite {
            at: statement.site,
            alias: (!key.starts_with(NO_NAME)).then(|| key.to_owned()),
            imported: imported.filter(|name| !name.is_empty()).map(str::to_owned),
            scope: statement.scope,
        }
    }

    /// `_imported_module`: the module an import of `target` loads: the one it
    /// takes its name from, or the target itself.
    fn module_of<'n>(&self, target: &'n str) -> &'n str {
        let member = self.imported.as_deref();
        member
            .and_then(|member| target.strip_suffix(member)?.strip_suffix(DOT))
            .unwrap_or(target)
    }
}

/// What a module's imports come to.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct ImportTables {
    /// Each name and its target, a star import as `*module`
    /// (`import_mapping`).
    pub mapping: Vec<(String, String)>,
    /// The names by the statement that bound each last, where that is not
    /// their order in `mapping` (`python_binding_order`).
    pub order: Option<Vec<String>>,
    /// The names whose last import does not run with the module.
    pub scopes: Vec<(String, Scope)>,
    /// Every target of a name that two imports bind apart
    /// (`python_import_rebinds`).
    pub rebinds: Vec<(String, BTreeSet<String>)>,
    /// The names first bound under an `if` or a `try`
    /// (`conditional_imports`).
    pub conditional: BTreeSet<String>,
    /// The IMPORTS edges: what each leads to and its site, in the order pass
    /// 2 queues them.
    pub edges: Vec<(String, EdgeSite)>,
}

/// A name a statement binds and its target, as `ImportTables::mapping` has
/// them.
pub type Bound = (String, String);

/// What the statements that bind something bind, each by where it starts:
/// its line from 1 and its column (`imports_by_start`).
pub type BoundByStart = HashMap<(usize, usize), Vec<Bound>>;

/// A name's target and its site's place among the module's.
#[derive(Debug, Clone)]
struct Binding {
    target: String,
    site: usize,
}

/// One module's bindings as its statements are read, one after the other.
#[derive(Default)]
struct Bindings {
    names: Ordered<String, Binding>,
    sites: Vec<EdgeSite>,
    /// What each `import a.b` loads: its own path, where it binds only `a`.
    plain: Vec<Binding>,
    /// Import-time imports whose name a later one took that does not run with
    /// the module (`_python_displaced_eager_imports`).
    displaced: Vec<Binding>,
    conditional: BTreeSet<String>,
    rebinds: Ordered<String, BTreeSet<String>>,
    by_start: BoundByStart,
}

impl Bindings {
    fn bind(&mut self, key: &str, target: String, site: EdgeSite, taken: &mut Taken) -> usize {
        let key = key.to_owned();
        if !taken.names.contains(&key) {
            taken.names.insert(key.clone());
            taken
                .before
                .push((key.clone(), self.names.get(&key).cloned()));
        }
        let (line, column, ..) = site.at;
        let bound = self.by_start.entry((line, column)).or_default();
        bound.push((key.clone(), target.clone()));
        self.sites.push(site);
        let site = self.sites.len() - 1;
        self.names.set(key, Binding { target, site });
        site
    }

    /// Bind what `statement`, in the module `module_qn`, imports.
    fn read(&mut self, statement: &ImportStatement, module_qn: &str, project: &Project<'_>) {
        let mut taken = Taken::default();
        match &statement.written {
            Written::Modules(modules) => {
                for (module, alias) in modules {
                    let target = project.absolute(module);
                    if let Some(alias) = alias {
                        let site = EdgeSite::new(statement, alias, None);
                        self.bind(alias, target, site, &mut taken);
                        continue;
                    }
                    // `import pkg.a` loads the submodule and binds the
                    // package.
                    let local = split_first(module).0;
                    let below = &module[local.len()..];
                    let package = target.strip_suffix(below).unwrap_or(&target).to_owned();
                    let site = EdgeSite::new(statement, local, None);
                    let site = self.bind(local, package, site, &mut taken);
                    self.plain.push(Binding { target, site });
                }
            }
            Written::From {
                dots,
                module,
                items,
                star,
            } => {
                let base = if *dots == 0 {
                    project.absolute(module)
                } else {
                    project.relative(module_qn, *dots, module)
                };
                if *star {
                    let key = format!("{STAR}{base}");
                    let site = EdgeSite::new(statement, &key, Some(STAR));
                    self.bind(&key, base, site, &mut taken);
                } else {
                    for item in items {
                        let target = format!("{base}{DOT}{}", item.name);
                        let site = EdgeSite::new(statement, &item.local, Some(&item.name));
                        self.bind(&item.local, target, site, &mut taken);
                    }
                }
            }
        }
        self.settle(statement, taken);
    }

    /// What a statement changes of the names bound before it.
    fn settle(&mut self, statement: &ImportStatement, taken: Taken) {
        let mut retaken: Vec<(String, Binding)> = Vec::new();
        for (name, before) in taken.before {
            match before {
                Some(before) => retaken.push((name, before)),
                None if statement.conditional => {
                    self.conditional.insert(name);
                }
                None => {}
            }
        }
        retaken.sort_by_key(|(name, _)| self.names.place(name));
        for (name, before) in retaken {
            let Some(now) = self.names.get(&name).cloned() else {
                continue;
            };
            self.keep_displaced(&before, &now);
            if now.target != before.target {
                let first = before.target;
                let targets = self.rebinds.entry(name, || BTreeSet::from([first]));
                targets.insert(now.target);
            }
        }
    }

    /// `_keep_displaced_eager_import`: an import that does not run with the
    /// module took the name of one that does.
    fn keep_displaced(&mut self, before: &Binding, now: &Binding) {
        let (previous, site) = (&self.sites[before.site], &self.sites[now.site]);
        if previous.scope.is_some() || site.scope.is_none() {
            return;
        }
        if now.target == before.target {
            self.displaced.push(before.clone());
        } else if site.module_of(&now.target) == previous.module_of(&before.target) {
            // One edge stands for both, and the one that runs loads the
            // module.
            self.sites[now.site].scope = None;
        }
    }

    fn finish(self) -> (ImportTables, BoundByStart) {
        let Bindings {
            names,
            sites,
            plain,
            displaced,
            conditional,
            rebinds,
            by_start,
        } = self;
        let start = |binding: &Binding| {
            let (line, column, ..) = sites[binding.site].at;
            (line, column)
        };
        let mut order: Vec<(&String, &Binding)> = names.iter().collect();
        order.sort_by_key(|(_, binding)| start(binding));
        let moved = order
            .iter()
            .zip(names.keys())
            .any(|((name, _), held)| *name != held);
        let order = moved.then(|| order.into_iter().map(|(name, _)| name.clone()).collect());
        let scope =
            |(name, binding): (&String, &Binding)| Some((name.clone(), sites[binding.site].scope?));
        // A plain import's site has its edge already, whoever holds the name.
        let plain_sites: HashSet<usize> = plain.iter().map(|edge| edge.site).collect();
        let bound = names.iter().map(|(_, binding)| binding);
        let others = bound
            .chain(&displaced)
            .filter(|binding| !plain_sites.contains(&binding.site));
        let edges = plain
            .iter()
            .chain(others)
            .map(|edge| (edge.target.clone(), sites[edge.site].clone()))
            .collect();
        let tables = ImportTables {
            order,
            scopes: names.iter().filter_map(scope).collect(),
            rebinds: rebinds
                .iter()
                .map(|(name, targets)| (name.clone(), targets.clone()))
                .collect(),
            conditional,
            edges,
            mapping: names
                .iter()
                .map(|(name, binding)| (name.clone(), binding.target.clone()))
                .collect(),
        };
        (tables, by_start)
    }
}

/// The names a statement binds, each with what it was bound to before.
#[derive(Default)]
struct Taken {
    names: HashSet<String>,
    before: Vec<(String, Option<Binding>)>,
}

/// What the import statements `statements` of the module `module_qn` bind, in
/// all and each.
pub fn bind(
    statements: &[ImportStatement],
    module_qn: &str,
    project: &Project<'_>,
) -> (ImportTables, BoundByStart) {
    let mut bindings = Bindings::default();
    for statement in statements {
        bindings.read(statement, module_qn, project);
    }
    bindings.finish()
}

#[cfg(test)]
mod tests;
