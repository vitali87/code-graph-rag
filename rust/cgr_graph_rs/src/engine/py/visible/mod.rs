//! Which import a name means where a call stands
//! (docs/reports/PHASE4_PYTHON.md, section 3; step 7): the `_py_*` and
//! `_python_*` methods of `codebase_rag/parsers/call_resolver.py`, rule for
//! rule.
//!
//! The import map has one target for a name and a whole file. But a function
//! may import the name for itself, the module may bind it again further down,
//! only one branch may import it, and a star import may or may not bring it.
//! So the statements around the call are read (`statements`): what the name is
//! bound to when the call runs (`scopes`, `reaching`), through the modules
//! that re-export it (`reexports`), and, where that is not one import for
//! sure, every definition it may be (`targets`).

use std::collections::{HashMap, HashSet, VecDeque};
use std::sync::{Arc, Mutex, OnceLock, PoisonError};

mod reaching;
mod reexports;
mod scopes;
mod targets;

use super::resolve::Project;
use super::statements::{Import, Statements};
use super::types::view::View;
use crate::engine::js_ts::resolve::files::Files;
use crate::engine::Engine;

pub use scopes::Meaning;
use scopes::Query;

const DOT: char = '.';
/// What every star import's key starts with (`cs.GLOB_ALL`).
const STAR: char = '*';

/// A map every worker adds answers to, which are the same whoever does.
pub type Kept<K, V> = Mutex<HashMap<K, V>>;

pub fn kept<K: std::hash::Hash + Eq, V: Clone>(map: &Kept<K, V>, key: &K) -> Option<V> {
    let map = map.lock().unwrap_or_else(PoisonError::into_inner);
    map.get(key).cloned()
}

pub fn keep<K: std::hash::Hash + Eq, V>(map: &Kept<K, V>, key: K, value: V) {
    let mut map = map.lock().unwrap_or_else(PoisonError::into_inner);
    map.insert(key, value);
}

/// A module's name and a name of it, split at the last dot.
fn split_last(qualified_name: &str) -> Option<(&str, &str)> {
    qualified_name.rsplit_once(DOT)
}

fn joined(module: &str, name: &str) -> String {
    format!("{module}{DOT}{name}")
}

/// The definitions a name may be, and whether it may be something else too.
type Possible = (Arc<HashSet<String>>, bool);

/// The imports of a project as its calls see them.
pub struct Imports<'a> {
    view: &'a View<'a>,
    files: Files,
    /// The statements of each Python module, read when they are first asked
    /// for; None for a file that cannot be read.
    statements: HashMap<&'a str, OnceLock<Option<Statements>>>,
    /// Where a name leads, and whether a module may bind one, as far as no
    /// circle of imports had a say in it.
    followed: Kept<String, Option<String>>,
    may_bind: Kept<(String, String), bool>,
    possible: Kept<String, Possible>,
    /// The modules each module imports, and whether it imports itself through
    /// them.
    imported: Kept<String, Arc<HashSet<String>>>,
    circular: Kept<String, bool>,
}

impl<'a> Imports<'a> {
    pub fn new(view: &'a View<'a>) -> Self {
        let claims = view.linked.claims.iter();
        Imports {
            view,
            files: Files::new(&view.linked.root),
            statements: claims
                .map(|claim| (claim.module_qn.as_str(), OnceLock::new()))
                .collect(),
            followed: Kept::default(),
            may_bind: Kept::default(),
            possible: Kept::default(),
            imported: Kept::default(),
            circular: Kept::default(),
        }
    }

    pub fn project(&self) -> Project<'_> {
        Project {
            name: &self.view.linked.project_name,
            layout: &self.view.linked.layout,
            files: &self.files,
        }
    }

    /// `_python_module_ast`: the statements of the module `module_qn`; None
    /// for one of another language or that cannot be read.
    pub fn statements(&self, module_qn: &str) -> Option<&Statements> {
        let read = self.statements.get(module_qn)?.get_or_init(|| {
            let source = self.view.store.read(self.view.claim(module_qn)?)?;
            Some(Statements::of(source.tree.root_node(), &source.bytes))
        });
        read.as_ref()
    }

    /// What `module_qn` imports, in the order each name was bound last
    /// (`_latest_first` reads it from the end).
    fn imports_of(&self, module_qn: &str) -> &[(String, String)] {
        self.view.linked.tables.imports(module_qn)
    }

    /// The modules `module_qn` star-imports.
    fn star_sources(&self, module_qn: &str) -> impl Iterator<Item = &str> {
        let imports = self.imports_of(module_qn).iter();
        let stars = imports.filter(|(key, _)| key.starts_with(STAR));
        stars.map(|(_, source)| source.as_str())
    }

    fn target_of(&self, module_qn: &str, name: &str) -> Option<&str> {
        self.view.linked.tables.target(module_qn, name)
    }

    /// `_python_has_conflicting_import`: whether an import may have taken the
    /// name from the definition `qualified_name`.
    fn has_conflict(&self, module_qn: &str, name: &str) -> bool {
        self.target_of(module_qn, name).is_some() || self.star_sources(module_qn).next().is_some()
    }

    /// `_py_resolve_ast_from_module`: the module a `from` import in
    /// `module_qn` takes its names from.
    fn source_of(&self, import: &Import, module_qn: &str) -> Option<String> {
        let from = import.from.as_ref()?;
        let written = from.module.as_deref().unwrap_or_default();
        if from.dots > 0 {
            return Some(self.project().relative(module_qn, from.dots, written));
        }
        (!written.is_empty()).then(|| self.project().absolute(written))
    }

    /// `_py_resolve_ast_import_target`: what `import` in `module_qn` binds
    /// `name` to, a star import left out.
    fn target(&self, import: &Import, name: &str, module_qn: &str) -> Option<String> {
        let alias = import.alias(name)?;
        if import.from.is_none() {
            return Some(self.project().absolute(&alias.name));
        }
        let source = self.source_of(import, module_qn)?;
        (!source.is_empty()).then(|| joined(&source, &alias.name))
    }

    // Circles of imports.

    /// `_python_module_import_targets`: what the imports that run with
    /// `module_qn` load.
    fn loaded(&self, module_qn: &str) -> Vec<String> {
        let Some(statements) = self.statements(module_qn) else {
            let mapped = self.imports_of(module_qn).iter().map(|(_, target)| target);
            let rebound = self.view.linked.tables.rebound(module_qn).into_iter();
            let rebound = rebound.flat_map(HashMap::values).flatten();
            return mapped.chain(rebound).cloned().collect();
        };
        let imports = statements.initial_imports.iter();
        let imports = imports.filter_map(|id| statements.import(*id));
        imports
            .flat_map(|import| self.loaded_by(import, module_qn))
            .collect()
    }

    /// `_py_ast_import_dep_targets`.
    fn loaded_by(&self, import: &Import, module_qn: &str) -> Vec<String> {
        let names = import.names.iter().map(|alias| &alias.name);
        if import.from.is_none() {
            return names.map(|name| self.project().absolute(name)).collect();
        }
        let Some(source) = self.source_of(import, module_qn) else {
            return Vec::new();
        };
        let names = names.map(|name| joined(&source, name)).collect::<Vec<_>>();
        std::iter::once(source).chain(names).collect()
    }

    /// `_python_module_direct_deps`: the modules of the project that loading
    /// `module_qn` loads.
    fn modules_loaded(&self, module_qn: &str) -> Arc<HashSet<String>> {
        let key = module_qn.to_owned();
        if let Some(known) = kept(&self.imported, &key) {
            return known;
        }
        let mut found = HashSet::new();
        for target in self.loaded(module_qn) {
            self.add_modules_of(module_qn, &target, &mut found);
        }
        let found = Arc::new(found);
        keep(&self.imported, key, Arc::clone(&found));
        found
    }

    /// `_add_python_import_deps`: the module `target` is or is in, and the
    /// packages around it that `module_qn` is not in itself.
    fn add_modules_of(&self, module_qn: &str, target: &str, found: &mut HashSet<String>) {
        let mut is_found = false;
        let mut around = Some(target).filter(|target| !target.is_empty());
        while let Some(module) = around {
            if self.view.has_module(module) {
                let holds = || {
                    let inside = module_qn.strip_prefix(module);
                    inside.is_some_and(|inside| inside.starts_with(DOT))
                };
                if module != module_qn && !(is_found && holds()) {
                    found.insert(module.to_owned());
                }
                is_found = true;
            }
            around = split_last(module).map(|(outer, _)| outer);
        }
    }

    /// `_python_module_in_import_cycle`: whether loading `module_qn` comes
    /// back to it, so what its names are depends on who loads it first.
    fn is_in_circle(&self, module_qn: &str) -> bool {
        let key = module_qn.to_owned();
        if let Some(known) = kept(&self.circular, &key) {
            return known;
        }
        let first = self.modules_loaded(module_qn);
        let mut pending: VecDeque<String> = first.iter().cloned().collect();
        let mut seen = HashSet::new();
        let mut is_found = false;
        while let Some(module) = pending.pop_front() {
            if module == module_qn {
                is_found = true;
                break;
            }
            if seen.contains(&module) {
                continue;
            }
            pending.extend(self.modules_loaded(&module).iter().cloned());
            seen.insert(module);
        }
        keep(&self.circular, key, is_found);
        is_found
    }

    // What is asked from outside.

    /// `_python_has_scoped_import`: whether `name` may mean different things
    /// in different places of `module_qn`.
    pub fn is_scoped(&self, module_qn: &str, name: &str) -> bool {
        if !name.contains(DOT) {
            let statements = self.statements(module_qn);
            if statements.is_some_and(|made| made.is_local_name(made.asked(name))) {
                return true;
            }
        }
        let tables = &self.view.linked.tables;
        let site = tables.import_site(module_qn, name);
        let rebound = tables.rebound(module_qn);
        site.is_some_and(|(_, is_scoped)| is_scoped)
            || rebound.is_some_and(|rebound| rebound.contains_key(name))
    }

    /// `_python_call_is_position_dependent`: whether what a call of `name` in
    /// `caller` leads to depends on where it stands there.
    pub fn depends_on_place(&self, module_qn: &str, caller: Option<&str>, name: &str) -> bool {
        if self.is_scoped(module_qn, name) {
            return true;
        }
        if name.contains(DOT) {
            return false;
        }
        let is_inside = caller.filter(|caller| *caller != module_qn);
        if is_inside.is_none_or(|caller| self.view.is_class(caller)) {
            return true;
        }
        let bound = self.query(module_qn, name).map(|query| query.bound());
        bound.is_some_and(|bound| bound.is_open())
    }

    /// `python_import_at`: what an import binds `name` to where a call stands.
    pub fn import_at(&self, asked: &Asked) -> Option<String> {
        if !self.is_scoped(&asked.module_qn, &asked.name) {
            let target = self.target_of(&asked.module_qn, &asked.name);
            return target.map(str::to_owned);
        }
        match self.meaning(asked) {
            Meaning::Local(target) | Meaning::Module(target) => Some(target),
            _ => None,
        }
    }

    /// `python_class_at`: the class of the project `written`, `Store` or
    /// `pkg.Store`, names where a call stands.
    pub fn class_at(&self, asked: &Asked) -> Option<String> {
        let written = asked.name.as_str();
        let (head, rest) = match written.split_once(DOT) {
            Some((head, _)) => (head, &written[head.len()..]),
            None => (written, ""),
        };
        let of_head = Asked {
            name: head.to_owned(),
            ..asked.clone()
        };
        let imported = self.import_at(&of_head).filter(|name| !name.is_empty());
        let own = joined(&asked.module_qn, head);
        imported.into_iter().chain([own]).find_map(|base| {
            let class = self.view.follow(&format!("{base}{rest}"));
            self.view.is_class(&class).then_some(class)
        })
    }

    fn query<'q>(&'q self, module_qn: &'q str, name: &'q str) -> Option<Query<'q>> {
        let statements = self.statements(module_qn)?;
        Some(Query {
            imports: self,
            statements,
            module_qn,
            name: statements.asked(name),
            is_local: false,
        })
    }

    /// The label of a definition, by which a class is told from the rest.
    fn is_registered(&self, qualified_name: &str) -> bool {
        self.view.contains(qualified_name)
    }
}

/// A name, and where it is asked about: in which definition of which module,
/// if in one, and at which byte of the source.
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub struct Asked {
    pub module_qn: String,
    pub name: String,
    pub caller: Option<String>,
    pub point: Option<usize>,
    /// Whether the caller binds the name, or what it begins with, itself
    /// (`locally_bound_names`). Only a caller the module has no definition of
    /// by its name is judged by it: one in a function that is defined twice.
    pub is_local: bool,
}

/// What `Engine::python_imports` answers of a name.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Answer {
    /// `_py_scope_visible_import`.
    pub meaning: Meaning,
    /// `_py_possible_import_targets`.
    pub possible: Option<Vec<String>>,
    /// `python_import_at`, `python_class_at`.
    pub import: Option<String>,
    pub class: Option<String>,
    /// `_python_call_is_position_dependent`.
    pub depends_on_place: bool,
}

impl Engine {
    /// What each of `asked` means where it stands, in order.
    pub fn python_imports(&self, imports: &Imports<'_>, asked: &[Asked]) -> Vec<Answer> {
        self.map_ordered(asked, |asked| Answer {
            meaning: imports.meaning(asked),
            possible: imports.possible(asked),
            import: imports.import_at(asked),
            class: imports.class_at(asked),
            depends_on_place: imports.depends_on_place(
                &asked.module_qn,
                asked.caller.as_deref(),
                &asked.name,
            ),
        })
    }

    /// The definition each of `names`, which imports have, leads to.
    pub fn python_direct_targets(
        &self,
        imports: &Imports<'_>,
        names: &[String],
    ) -> Vec<Option<String>> {
        self.map_ordered(names, |name| imports.definition(name))
    }
}
