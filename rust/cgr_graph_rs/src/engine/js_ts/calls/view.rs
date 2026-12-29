//! The registries the call pass reads for JS/TS, as Python's resolver holds
//! them once stage 6 has run: the fold's index with the tables stage 6
//! read (`Linked`), read-only, the type checker's facts, and the lookups
//! `import_processor.py`, `type_inference.py` and the registry answer.

use std::collections::{HashMap, HashSet};
use std::path::PathBuf;
use std::sync::{Mutex, PoisonError};

use super::file::Store;
use super::nodes::DOT;
use crate::engine::go::props::{NodeRow, Value, MODIFIERS};
use crate::engine::js_ts::extract::{Location, Span};
use crate::engine::js_ts::extras::{natural_qn, Site};
use crate::engine::js_ts::fold::Folded;
use crate::engine::js_ts::imports::ImportSite;
use crate::engine::js_ts::props::IS_PROPERTY;
use crate::engine::js_ts::reexports::{Members, Tables, Walk};
use crate::engine::js_ts::syntax as sx;
use crate::engine::js_ts::tables::Exports;
use crate::engine::js_ts::Grammar;
use crate::engine::merge::registry::last_part;
use crate::engine::merge::{Label, ProjectIndex};

/// Where an expression starts: the file's path from the root, the line from
/// 1 and the byte column.
pub type Place = (String, usize, usize);

/// The import processor's tables a run's files fill, by module.
#[derive(Default)]
pub struct ModuleTables {
    /// `js_export_bindings`.
    pub exports: HashMap<String, Exports>,
    /// `_import_sites`.
    pub sites: HashMap<String, Vec<(String, ImportSite)>>,
    /// `js_member_imports`.
    pub members: HashMap<String, Vec<String>>,
    /// Where each function and method of a module landed, by its start
    /// (`function_locations`).
    pub locations: HashMap<String, HashMap<Span, Location>>,
    /// The marks of the methods that have one.
    pub marks: HashMap<String, Marks>,
}

/// What the registry marks a method as (`_mark_registered_method`).
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct Marks {
    pub is_getter: bool,
    pub is_setter: bool,
    pub is_static: bool,
}

impl Marks {
    /// The marks of a definition's row.
    fn of(row: &NodeRow) -> Marks {
        let mut marks = Marks::default();
        if row.label != Label::Method.name() {
            return marks;
        }
        for (key, value) in &row.properties {
            match value {
                Value::Bool(true) if *key == IS_PROPERTY => marks.is_getter = true,
                Value::List(modifiers) if *key == MODIFIERS => {
                    let has = |keyword: &str| modifiers.iter().any(|held| held == keyword);
                    marks.is_setter = has(sx::SET);
                    marks.is_static = has(sx::STATIC);
                }
                _ => {}
            }
        }
        marks
    }
}

impl ModuleTables {
    pub fn of(files: &[Folded]) -> ModuleTables {
        let mut tables = ModuleTables::default();
        for file in files {
            let module_qn = &file.module_qn;
            tables
                .exports
                .insert(module_qn.clone(), file.exports.clone());
            tables
                .sites
                .insert(module_qn.clone(), file.imports.sites.clone());
            tables
                .members
                .insert(module_qn.clone(), file.imports.members.clone());
            tables
                .locations
                .insert(module_qn.clone(), file.extracted.locations.clone());
            for row in &file.extracted.rows {
                let marks = Marks::of(row);
                if marks == Marks::default() {
                    continue;
                }
                let held = tables.marks.entry(row.qualified_name.clone()).or_default();
                held.is_getter |= marks.is_getter;
                held.is_setter |= marks.is_setter;
                held.is_static |= marks.is_static;
            }
        }
        tables
    }
}

/// What a run's fold leaves for its call pass: the project index as stage 6
/// left it and the tables of the import processor beside it.
pub struct Linked {
    pub root: PathBuf,
    pub index: ProjectIndex,
    pub modules: ModuleTables,
    /// The definitions their modules do not export (`is_module_private`).
    pub private: HashSet<String>,
    /// The modules a missing file's import named
    /// (`_js_missing_file_modules`).
    pub missing: HashSet<String>,
}

impl Linked {
    /// The import maps, export tables and registry as the re-export walk
    /// reads them.
    fn tables<'a>(&'a self, members: &'a Members<'a>) -> Tables<'a> {
        Tables::new(
            &self.index.imports,
            &self.modules.exports,
            &self.index.modules,
            &self.index.registry,
            &self.private,
            members,
            &self.missing,
        )
    }

    /// `js_member_imports` as the walk reads it.
    pub fn member_names(&self) -> Members<'_> {
        self.modules
            .members
            .iter()
            .map(|(module_qn, names)| {
                let names = names.iter().map(String::as_str).collect();
                (module_qn.as_str(), names)
            })
            .collect()
    }
}

/// The TypeScript compiler's answers, joined to the definitions the graph
/// holds (`TsBindings`).
#[derive(Debug, Clone, Default)]
pub struct Facts {
    /// The class each expression evaluates to (`expression_type`).
    pub expression_types: HashMap<Place, String>,
}

/// A question about a callable of another file, by its qualified name: what
/// a call to it evaluates to, of its class's static member or not, awaited
/// or not (`js_callable_return_type`).
type Asked = (String, bool, bool);

/// Everything the call pass reads, built once per run.
pub struct View<'a> {
    pub index: &'a ProjectIndex,
    pub facts: &'a Facts,
    pub store: Store<'a>,
    tables: Tables<'a>,
    sites: HashMap<&'a str, HashMap<&'a str, &'a ImportSite>>,
    /// The type aliases some method is registered under
    /// (`_owns_signatures`).
    object_types: HashSet<&'a str>,
    pub marks: &'a HashMap<String, Marks>,
    /// The names of the getters and setters (`property_names`,
    /// `setter_names`).
    accessor_names: HashSet<&'a str>,
    locations: &'a HashMap<String, HashMap<Span, Location>>,
    /// What each method another file asked about returns
    /// (`_infer_js_method_return_type`), and what a call to each callable
    /// evaluates to.
    method_returns: Mutex<HashMap<String, Option<String>>>,
    results: Mutex<HashMap<Asked, Option<String>>>,
}

impl<'a> View<'a> {
    pub fn new(linked: &'a Linked, members: &'a Members<'a>, facts: &'a Facts) -> View<'a> {
        let registry = &linked.index.registry;
        let mut object_types = HashSet::new();
        for name in registry.names() {
            if registry.entry(name) != Some(Label::Method) {
                continue;
            }
            let mut held = name;
            while let Some(at) = held.rfind(DOT) {
                held = &held[..at];
                if registry.entry(held) == Some(Label::Type) {
                    object_types.insert(held);
                }
            }
        }
        View {
            index: &linked.index,
            facts,
            store: Store::new(&linked.root),
            tables: linked.tables(members),
            sites: linked
                .modules
                .sites
                .iter()
                .map(|(module_qn, sites)| {
                    let named = sites
                        .iter()
                        .map(|(local, site)| (local.as_str(), site))
                        .collect();
                    (module_qn.as_str(), named)
                })
                .collect(),
            object_types,
            marks: &linked.modules.marks,
            accessor_names: linked
                .modules
                .marks
                .iter()
                .filter(|(_, marks)| marks.is_getter || marks.is_setter)
                .map(|(name, _)| last_part(natural_qn(name)))
                .collect(),
            locations: &linked.modules.locations,
            method_returns: Mutex::default(),
            results: Mutex::default(),
        }
    }

    /// `function_registry.get(qualified_name)`.
    pub fn label(&self, qualified_name: &str) -> Option<Label> {
        self.index.registry.entry(qualified_name)
    }

    /// `qualified_name in function_registry`.
    pub fn is_registered(&self, qualified_name: &str) -> bool {
        self.index.registry.contains(qualified_name)
    }

    /// `_owns_signatures`: an interface, or a type alias with methods.
    pub fn owns_signatures(&self, qualified_name: &str) -> bool {
        match self.label(qualified_name) {
            Some(Label::Interface) => true,
            Some(Label::Type) => self.object_types.contains(qualified_name),
            _ => false,
        }
    }

    /// Whether a getter or a setter has the name.
    pub fn is_accessor_name(&self, name: &str) -> bool {
        self.accessor_names.contains(name)
    }

    /// Whether the run has no accessor at all.
    pub fn has_no_accessor(&self) -> bool {
        self.accessor_names.is_empty()
    }

    /// `_recorded_caller`: where the function starting at `span` landed.
    pub fn recorded(&self, module_qn: &str, span: Span) -> Option<&'a Location> {
        self.locations.get(module_qn)?.get(&span)
    }

    /// `import_mapping[module_qn].get(name)`.
    pub fn imported(&self, module_qn: &str, name: &str) -> Option<&'a String> {
        self.tables.imported(module_qn, name)
    }

    /// `binds_js_whole_module`.
    pub fn binds_whole_module(&self, module_qn: &str, name: &str) -> bool {
        self.site(module_qn, name)
            .is_some_and(ImportSite::binds_whole_module)
    }

    /// `js_import_site_start`: the line from 1 and the byte column a local's
    /// import declaration begins at.
    pub fn import_start(&self, module_qn: &str, name: &str) -> Option<(usize, usize)> {
        let (line, column, _, _): Site = self.site(module_qn, name)?.site;
        Some((line, column))
    }

    fn site(&self, module_qn: &str, name: &str) -> Option<&'a ImportSite> {
        self.sites.get(module_qn)?.get(name).copied()
    }

    /// `follow_js_reexports`: where an import of the name leads through the
    /// barrels re-exporting it; None when the lookup gives up.
    pub fn followed(&self, qualified_name: &str, member: bool, exported: bool) -> Option<String> {
        let mut walk = if exported {
            Walk::exported(&self.tables)
        } else {
            Walk::new(&self.tables)
        };
        walk.try_follow(qualified_name, member).ok()
    }

    /// `is_js_member_import`.
    pub fn is_member_import(&self, module_qn: &str, name: &str) -> bool {
        self.tables.is_member_import(module_qn, name)
    }

    /// `is_module_private`.
    pub fn is_private(&self, qualified_name: &str) -> bool {
        self.tables.private.contains(qualified_name)
    }

    /// Whether the JS/TS module `module_qn` names, itself or its folder's
    /// index, exports `target` as `name`.
    pub fn exports_as(&self, module_qn: &str, name: &str, target: &str) -> bool {
        self.tables
            .js_ts_module(module_qn)
            .and_then(|barrel| self.tables.export(&barrel, name))
            .is_some_and(|export| export.target == target)
    }

    /// `_module_of_qn`: the module a definition is declared in, else the
    /// name it is held under.
    pub fn module_of<'q>(&self, qualified_name: &'q str) -> Option<&'q str> {
        self.tables
            .declaring_module(qualified_name)
            .or_else(|| qualified_name.rfind(DOT).map(|at| &qualified_name[..at]))
    }

    /// `_js_qn_path`: the JS/TS module a definition is declared in, with the
    /// segments of its name below it.
    pub fn path_below<'q>(&self, qualified_name: &'q str) -> Option<(&'q str, Vec<&'q str>)> {
        let module_qn = self.tables.declaring_module(qualified_name)?;
        self.js_ts_file(module_qn)?;
        let below = &qualified_name[module_qn.len() + DOT.len_utf8()..];
        Some((module_qn, below.split(DOT).collect()))
    }

    /// The name, path and grammar of a JS/TS module.
    pub fn js_ts_file(&self, module_qn: &str) -> Option<(&'a str, &'a str, Grammar)> {
        let (name, module) = self.index.modules.get_key_value(module_qn)?;
        Some((name, &module.path, Grammar::of(&module.language)?))
    }

    /// What `find` works out of the method, asked of a run once; an answer it
    /// gives up on (None) is kept from no other file. Two workers may ask at
    /// the same time, and work it out the same.
    pub fn method_return(
        &self,
        method_qn: &str,
        find: impl FnOnce() -> Option<Option<String>>,
    ) -> Option<String> {
        remembered(&self.method_returns, method_qn.to_owned(), find)
    }

    /// The same of a callable's result.
    pub fn result(
        &self,
        asked: Asked,
        find: impl FnOnce() -> Option<Option<String>>,
    ) -> Option<String> {
        remembered(&self.results, asked, find)
    }
}

fn remembered<K: std::hash::Hash + Eq + Clone>(
    kept: &Mutex<HashMap<K, Option<String>>>,
    key: K,
    find: impl FnOnce() -> Option<Option<String>>,
) -> Option<String> {
    let known = |kept: &Mutex<HashMap<K, Option<String>>>| {
        let kept = kept.lock().unwrap_or_else(PoisonError::into_inner);
        kept.get(&key).cloned()
    };
    if let Some(found) = known(kept) {
        return found;
    }
    let found = find()?;
    kept.lock()
        .unwrap_or_else(PoisonError::into_inner)
        .insert(key, found.clone());
    found
}

/// A class's name and the method's of `Class.method`'s qualified name, and
/// the module they are directly in (`_find_method_ast_node`).
pub fn method_parts(method_qn: &str) -> Option<(&str, &str, &str)> {
    let method = last_part(method_qn);
    let class_qn = method_qn.strip_suffix(method)?.strip_suffix(DOT)?;
    let class = last_part(class_qn);
    let module_qn = class_qn.strip_suffix(class)?.strip_suffix(DOT)?;
    Some((module_qn, class, method))
}
