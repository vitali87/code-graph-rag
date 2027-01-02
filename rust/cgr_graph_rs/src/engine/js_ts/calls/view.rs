//! The registries the call pass reads for JS/TS, as Python's resolver holds
//! them once stage 6 has run: the fold's index with the tables stage 6
//! read (`Linked`), read-only, the type checker's facts, and the lookups
//! `import_processor.py`, `type_inference.py` and the registry answer.

use std::collections::{BTreeSet, HashMap, HashSet, VecDeque};
use std::path::PathBuf;
use std::sync::{Arc, Mutex, OnceLock, PoisonError};

use super::annotations::Declared;
use super::factories::Factories;
use super::file::Store;
use super::nodes::DOT;
use super::sides::{ClassMembers, PrototypeMembers};
use super::symbols::Installed;
use super::types::Types;
use crate::engine::generics::Shapes;
use crate::engine::go::props::{NodeRow, Value, MODIFIERS, NAME};
use crate::engine::js_ts::extract::{Location, Span};
use crate::engine::js_ts::extras::{natural_qn, Site};
use crate::engine::js_ts::fold::Folded;
use crate::engine::js_ts::imports::ImportSite;
use crate::engine::js_ts::props::{
    IS_BODY_SCOPED_NAME, IS_OBJECT_MEMBER, IS_PROPERTY, OBJECT_BINDING,
};
use crate::engine::js_ts::reexports::{Members, Tables, Walk};
use crate::engine::js_ts::syntax as sx;
use crate::engine::js_ts::tables::Exports;
use crate::engine::js_ts::{Grammar, Sources};
use crate::engine::merge::registry::{container_of, last_part};
use crate::engine::merge::{Label, ProjectIndex};
use crate::engine::string_calls::StringCalls;

/// A default import's target, and what TypeScript's `import x = require()`
/// reads (`cs.IMPORT_DEFAULT_SUFFIX`, `cs.IMPORT_EXPORT_ASSIGNMENT_SUFFIX`).
pub const DEFAULT_SUFFIX: &str = ".default";
pub const ASSIGNMENT_SUFFIX: &str = ".=";
/// What a class whose methods never run is named after (`cs.PY_PROTOCOL`).
const PROTOCOL: &str = "Protocol";
/// Between a name and the line of its second definition in a file.
const DUP_MARKER: char = '@';

/// Where an expression starts: the file's path from the root, the line from
/// 1 and the byte column.
pub type Place = (String, usize, usize);
/// A call as the compiler names it: where its callee's name starts, and the
/// name (`CallSiteKey`).
pub type CallPlace = (String, usize, usize, String);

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
    /// The marks of the functions and methods that have one.
    pub marks: HashMap<String, Marks>,
    /// The locals bound to a non-standard scheme's module
    /// (`js_ts_bare_imports`), and those bound to a package's
    /// (`js_ts_package_imports`).
    pub bare: HashMap<String, Vec<String>>,
    pub package: HashMap<String, Vec<String>>,
    /// The definition a module's ESM default export names
    /// (`esm_default_exports`), and the one its `module.exports` is
    /// (`commonjs_direct_exports`).
    pub default_exports: HashMap<String, String>,
    pub direct_exports: HashMap<String, String>,
    pub object_bindings: ObjectBindings,
    /// The other names each function is registered under
    /// (`same_definition`).
    pub same_definitions: HashMap<String, BTreeSet<String>>,
    /// The parameters each function calls, each with its place
    /// (`callable_params`).
    pub callable_params: HashMap<String, Vec<(String, usize)>>,
    /// The Symbol constants every module mints (`js_symbol_constants`), and
    /// the names of the keys each installs values under.
    pub symbols: HashSet<String>,
    pub symbol_keys: HashMap<String, Vec<String>>,
    /// The module each import of a module that binds no name loads, a literal
    /// `import("./a")` among them (`js_dynamic_imports`), by where it
    /// starts: line from 1, byte column.
    pub loaded: HashMap<String, HashMap<(usize, usize), String>>,
}

/// The object literals' members by the name each literal is bound to and
/// the member's key (`mark_object_binding`).
#[derive(Default)]
pub struct ObjectBindings {
    members: HashMap<String, HashMap<String, BTreeSet<String>>>,
}

impl ObjectBindings {
    /// The bindings of `rows`' definitions, one written twice by its last
    /// row.
    fn of<'r>(rows: impl Iterator<Item = &'r NodeRow>) -> ObjectBindings {
        let mut bound: HashMap<&str, (&str, &str)> = HashMap::new();
        for row in rows {
            let text = |wanted: &str| {
                row.properties.iter().find_map(|(key, value)| match value {
                    Value::Text(text) if *key == wanted => Some(text.as_str()),
                    _ => None,
                })
            };
            if let (Some(binding), Some(key)) = (text(OBJECT_BINDING), text(NAME)) {
                bound.insert(&row.qualified_name, (binding, key));
            }
        }
        let mut bindings = ObjectBindings::default();
        for (member, (binding, key)) in bound {
            bindings
                .members
                .entry(binding.to_owned())
                .or_default()
                .entry(key.to_owned())
                .or_default()
                .insert(member.to_owned());
        }
        bindings
    }

    /// Each binding a member is known by: `(member, binding, key)`.
    pub fn triples(&self) -> Vec<(String, String, String)> {
        let mut found = Vec::new();
        for (binding, keys) in &self.members {
            for (key, members) in keys {
                let one = |member: &String| (member.clone(), binding.clone(), key.clone());
                found.extend(members.iter().map(one));
            }
        }
        found
    }

    /// `has_object_bindings`.
    pub fn is_empty(&self) -> bool {
        self.members.is_empty()
    }

    /// `has_object_binding`.
    pub fn has(&self, binding: &str) -> bool {
        self.members.contains_key(binding)
    }

    /// `object_binding_member`: the one member `binding.key` names, none when
    /// literals of sibling blocks share the binding.
    pub fn member(&self, binding: &str, key: &str) -> Option<&str> {
        let mut found = self.members.get(binding)?.get(key)?.iter();
        let only = found.next()?;
        found.next().is_none().then_some(only.as_str())
    }
}

/// What the registry marks a function or method as
/// (`_mark_registered_method`, `mark_object_member`,
/// `mark_body_scoped_name`).
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct Marks {
    pub is_getter: bool,
    pub is_setter: bool,
    pub is_static: bool,
    /// Whether it is a member declared without a body (`mark_abstract`).
    pub is_abstract: bool,
    /// Whether it is reached through the object literal that holds it.
    pub is_object_member: bool,
    /// Whether only the function expression's own body knows its name.
    pub is_body_scoped: bool,
}

impl Marks {
    /// The marks of a definition's row.
    fn of(row: &NodeRow) -> Marks {
        let mut marks = Marks::default();
        let is_method = row.label == Label::Method.name();
        for (key, value) in &row.properties {
            match value {
                Value::Bool(true) => match *key {
                    IS_PROPERTY => marks.is_getter = is_method,
                    IS_OBJECT_MEMBER => marks.is_object_member = true,
                    IS_BODY_SCOPED_NAME => marks.is_body_scoped = true,
                    _ => {}
                },
                Value::List(modifiers) if is_method && *key == MODIFIERS => {
                    let has = |keyword: &str| modifiers.iter().any(|held| held == keyword);
                    marks.is_setter = has(sx::SET);
                    marks.is_static = has(sx::STATIC);
                }
                _ => {}
            }
        }
        marks
    }

    /// Adds what another row of the same name marks.
    fn join(&mut self, other: Marks) {
        self.is_getter |= other.is_getter;
        self.is_setter |= other.is_setter;
        self.is_static |= other.is_static;
        self.is_object_member |= other.is_object_member;
        self.is_body_scoped |= other.is_body_scoped;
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
            tables
                .bare
                .insert(module_qn.clone(), file.imports.bare.clone());
            tables
                .package
                .insert(module_qn.clone(), file.imports.package.clone());
            let minted = file.symbols.minted.iter();
            tables
                .symbols
                .extend(minted.map(|name| format!("{module_qn}{DOT}{name}")));
            if !file.symbols.installed.is_empty() {
                tables
                    .symbol_keys
                    .insert(module_qn.clone(), file.symbols.installed.clone());
            }
            if !file.imports.unbound.is_empty() {
                let loaded = file.imports.unbound.iter();
                let placed = loaded.map(|(target, import)| {
                    let (line, column, ..) = import.site;
                    ((line, column), target.clone())
                });
                tables.loaded.insert(module_qn.clone(), placed.collect());
            }
            let extras = &file.extracted.extras;
            if let Some(exported) = &extras.default_export {
                tables
                    .default_exports
                    .insert(module_qn.clone(), exported.clone());
            }
            if let Some(exported) = &extras.direct_export {
                tables
                    .direct_exports
                    .insert(module_qn.clone(), exported.clone());
            }
            for (first, second) in &file.extracted.same_definitions {
                for (one, other) in [(first, second), (second, first)] {
                    tables
                        .same_definitions
                        .entry(one.clone())
                        .or_default()
                        .insert(other.clone());
                }
            }
            tables
                .callable_params
                .extend(file.extracted.callable_params.iter().cloned());
            for row in &file.extracted.rows {
                let marks = Marks::of(row);
                if marks != Marks::default() {
                    tables
                        .marks
                        .entry(row.qualified_name.clone())
                        .or_default()
                        .join(marks);
                }
            }
            for found in file.extracted.locations.values() {
                if found.is_bodiless {
                    let marks = tables.marks.entry(found.qualified_name.clone());
                    marks.or_default().is_abstract = true;
                }
            }
        }
        tables.object_bindings =
            ObjectBindings::of(files.iter().flat_map(|file| &file.extracted.rows));
        tables
    }
}

/// What a run's fold leaves for its call pass: the project index as stage 6
/// left it and the tables of the import processor beside it.
pub struct Linked {
    pub root: PathBuf,
    /// The bytes the run read of its files itself.
    pub sources: Arc<Sources>,
    /// The name every qualified name starts with.
    pub project_name: String,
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
#[derive(Debug, Default)]
pub struct Facts {
    /// The class each expression evaluates to (`expression_type`).
    pub expression_types: HashMap<Place, String>,
    /// The definition each call reaches, None for one outside the project
    /// (`call`).
    pub calls: HashMap<CallPlace, Option<(Label, String)>>,
    /// The functions the member each call reads holds (`member_functions`).
    pub members: HashMap<CallPlace, Vec<(Label, String)>>,
    /// The dispatchers the project's `.cgr.toml` declares, whose calls name
    /// what they reach in a string: no answer of the compiler's, but told to
    /// the pass the same way.
    pub strings: StringCalls,
}

impl Facts {
    /// The answers on expressions alone.
    pub fn of_expressions(expression_types: HashMap<Place, String>) -> Facts {
        Facts {
            expression_types,
            ..Facts::default()
        }
    }
}

/// A question about a callable of another file, by its qualified name: what
/// a call to it evaluates to, of its class's static member or not, awaited
/// or not (`js_callable_return_type`).
type Asked = (String, bool, bool);

/// What one file's reading of another is kept by for the run: answers by
/// the name of the module, class or callable they are about.
type Kept<K, T> = Mutex<HashMap<K, T>>;

/// Everything the call pass reads, built once per run.
pub struct View<'a> {
    pub index: &'a ProjectIndex,
    pub facts: &'a Facts,
    pub store: Store<'a>,
    linked: &'a Linked,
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
    method_returns: Kept<String, Option<String>>,
    results: Kept<Asked, Option<String>>,
    /// The types of each module's own variables, and the members of each
    /// class and of each module's constructors.
    pub(super) module_types: Kept<String, Arc<Types>>,
    pub(super) class_members: Kept<String, Option<Arc<ClassMembers>>>,
    pub(super) prototypes: Kept<String, Arc<PrototypeMembers>>,
    /// The class a call to each factory hands back
    /// (`_js_factory_return_class`), and what each class declares each of
    /// its properties as (`_js_property_type`).
    pub(super) factories: Kept<String, Option<String>>,
    /// The factories of each module's constants, and the function each
    /// factory's body hands back.
    pub(super) built: Kept<String, Arc<Factories>>,
    pub(super) returned_functions: Kept<String, Option<String>>,
    /// What each module's classes declare of their type parameters.
    pub(super) shapes: Kept<String, Arc<Shapes>>,
    /// The classes installed under each Symbol constant.
    pub(super) installed: Kept<(), Arc<Installed>>,
    pub(super) properties: Kept<(String, String), Option<Declared>>,
    /// What few calls ask, made when the first does: the registered names in
    /// order, for a search by their start; which class runs for a
    /// protocol's; and the classes below each class.
    names: OnceLock<Vec<String>>,
    protocols: OnceLock<HashMap<String, String>>,
    subclasses: OnceLock<Option<HashMap<String, Vec<String>>>>,
    /// The order each class's members are looked up in (`_c3_mro`).
    pub(super) orders: Kept<String, Arc<Vec<String>>>,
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
            store: Store::new(&linked.root, &linked.sources),
            linked,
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
            module_types: Mutex::default(),
            class_members: Mutex::default(),
            prototypes: Mutex::default(),
            factories: Mutex::default(),
            built: Mutex::default(),
            returned_functions: Mutex::default(),
            shapes: Mutex::default(),
            installed: Mutex::default(),
            properties: Mutex::default(),
            names: OnceLock::new(),
            protocols: OnceLock::new(),
            subclasses: OnceLock::new(),
            orders: Mutex::default(),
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
        if exported {
            let found = Walk::exported(&self.tables).try_follow_exported(qualified_name);
            return found.ok().map(Option::unwrap_or_default);
        }
        Walk::new(&self.tables)
            .try_follow(qualified_name, member)
            .ok()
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

    /// `js_symbol_constants`.
    pub fn symbols(&self) -> &'a HashSet<String> {
        &self.linked.modules.symbols
    }

    /// The names of the keys each module installs values under.
    pub fn symbol_keys(&self) -> &'a HashMap<String, Vec<String>> {
        &self.linked.modules.symbol_keys
    }

    /// The module the literal `import("./a")` at a line and a column names.
    pub fn dynamic_import(&self, module_qn: &str, place: (usize, usize)) -> Option<&'a str> {
        let loaded = self.linked.modules.loaded.get(module_qn)?;
        loaded.get(&place).map(String::as_str)
    }

    /// `module_qn_for_entity`: the module a definition is declared in.
    pub fn declaring_module<'q>(&self, qualified_name: &'q str) -> Option<&'q str> {
        self.tables.declaring_module(qualified_name)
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

    /// Whether a file of the project is the module, whatever its language.
    pub fn is_module(&self, module_qn: &str) -> bool {
        self.index.modules.contains_key(module_qn)
    }

    /// The name, path and grammar of a JS/TS module.
    pub fn js_ts_file(&self, module_qn: &str) -> Option<(&'a str, &'a str, Grammar)> {
        let (name, module) = self.index.modules.get_key_value(module_qn)?;
        Some((name, &module.path, Grammar::of(&module.language)?))
    }

    /// The name the project's qualified names start with.
    pub fn project_name(&self) -> &'a str {
        &self.linked.project_name
    }

    /// What the registry marks the name as.
    pub fn marks_of(&self, qualified_name: &str) -> Marks {
        self.marks.get(qualified_name).copied().unwrap_or_default()
    }

    /// `_variant_spec`: a target under its own label. One file can have a
    /// class and a function of one name, and a lookup says the label of the
    /// first.
    pub fn own_label(&self, label: Label, target: &str) -> Label {
        target
            .contains(DUP_MARKER)
            .then(|| self.label(target))
            .flatten()
            .filter(|own| is_twin_label(label) && is_twin_label(*own))
            .unwrap_or(label)
    }

    /// `callable_params`: the parameters a function calls, each with its
    /// place.
    pub fn callable_params(&self, qualified_name: &str) -> &'a [(String, usize)] {
        let invoked = self.linked.modules.callable_params.get(qualified_name);
        invoked.map_or(&[], Vec::as_slice)
    }

    pub fn object_bindings(&self) -> &'a ObjectBindings {
        &self.linked.modules.object_bindings
    }

    /// Whether the module has an import map at all.
    pub fn imports_any(&self, module_qn: &str) -> bool {
        self.index.imports.contains_key(module_qn)
    }

    /// The module's `export *` and wildcard imports, in its map's order.
    pub fn stars(&self, module_qn: &str) -> &[&'a String] {
        self.tables.stars(module_qn)
    }

    /// `js_ts_module_qn`.
    pub fn js_ts_module(&self, module_qn: &str) -> Option<String> {
        self.tables.js_ts_module(module_qn)
    }

    /// Whether the export table of `module_qn` holds the name.
    pub fn exports(&self, module_qn: &str, name: &str) -> bool {
        self.tables.export(module_qn, name).is_some()
    }

    /// The module's import map (`import_mapping[module_qn]`).
    pub fn import_map(&self, module_qn: &str) -> &'a [(String, String)] {
        self.index.imports.get(module_qn).map_or(&[], Vec::as_slice)
    }

    /// `js_ts_bare_imports`.
    pub fn is_bare_import(&self, module_qn: &str, name: &str) -> bool {
        holds(&self.linked.modules.bare, module_qn, name)
    }

    /// `js_ts_package_imports`.
    pub fn is_package_import(&self, module_qn: &str, name: &str) -> bool {
        holds(&self.linked.modules.package, module_qn, name)
    }

    /// `esm_default_exports`.
    pub fn default_export(&self, module_qn: &str) -> Option<&'a String> {
        self.linked.modules.default_exports.get(module_qn)
    }

    /// `js_whole_export`: the binding a module's `module.exports = Base`
    /// names, as the export the walk follows, else the function written
    /// there.
    pub fn whole_export(&self, module_qn: &str) -> Option<String> {
        if self.tables.assigns_exports(module_qn) {
            return Some(format!("{module_qn}{ASSIGNMENT_SUFFIX}"));
        }
        self.linked.modules.direct_exports.get(module_qn).cloned()
    }

    /// `_import_target_is_a_namespace`: whether the name is a class's, or one
    /// that definitions are held under.
    pub fn is_namespace(&self, qualified_name: &str) -> bool {
        if let Some(label) = self.label(qualified_name) {
            return label == Label::Class;
        }
        let names = self.names.get_or_init(|| {
            let mut names: Vec<String> = self.index.registry.names().map(str::to_owned).collect();
            names.sort_unstable();
            names
        });
        let below = format!("{qualified_name}{DOT}");
        let at = names.partition_point(|name| *name < below);
        names.get(at).is_some_and(|name| name.starts_with(&below))
    }

    /// `bfs_mro`: the class and every class above it, each once.
    pub fn lineage<'q>(&self, class_qn: &'q str) -> Vec<&'q str>
    where
        'a: 'q,
    {
        let mut order: Vec<&str> = Vec::new();
        let mut seen: HashSet<&str> = HashSet::new();
        let mut waiting: VecDeque<&str> = VecDeque::from([class_qn]);
        while let Some(class) = waiting.pop_front() {
            if seen.insert(class) {
                order.push(class);
                waiting.extend(self.parents(class).iter().map(String::as_str));
            }
        }
        order
    }

    /// `class_inheritance.get(class_qn, [])`.
    pub fn parents(&self, class_qn: &str) -> &'a [String] {
        self.index.parents.get(class_qn).map_or(&[], Vec::as_slice)
    }

    /// `_protocol_impl_map`: the one class named `Xxx` that runs for
    /// `XxxProtocol`, a class with a base `Protocol`.
    pub fn implementer(&self, class_qn: &str) -> Option<&str> {
        self.protocols
            .get_or_init(|| {
                let parents = &self.index.parents;
                let is_protocol =
                    |bases: &[String]| bases.iter().any(|base| last_part(base) == PROTOCOL);
                let mut named: HashMap<&str, Vec<&str>> = HashMap::new();
                for (class, bases) in parents {
                    if !is_protocol(bases) {
                        named.entry(last_part(class)).or_default().push(class);
                    }
                }
                parents
                    .iter()
                    .filter(|(_, bases)| is_protocol(bases))
                    .filter_map(|(class, _)| {
                        let base = last_part(class).strip_suffix(PROTOCOL)?;
                        match named.get(base).filter(|_| !base.is_empty())?.as_slice() {
                            [only] => Some((class.clone(), (*only).to_owned())),
                            _ => None,
                        }
                    })
                    .collect()
            })
            .get(class_qn)
            .map(String::as_str)
    }

    /// `_subclass_map`: the classes naming each class as a base, through
    /// what re-exports it; None when a lookup gave up.
    pub fn subclasses(&self) -> Option<&HashMap<String, Vec<String>>> {
        self.subclasses
            .get_or_init(|| {
                let mut named: HashMap<String, Vec<String>> = HashMap::new();
                for (class, bases) in &self.index.parents {
                    for base in bases {
                        let base = self.reexported(base, false)?;
                        named.entry(base).or_default().push(class.clone());
                    }
                }
                Some(named)
            })
            .as_ref()
    }

    /// `interface_sole_impl_targets`: the one class that implements the
    /// interface.
    pub fn sole_implementer(&self, interface_qn: &str) -> Option<&'a str> {
        let mut classes = self.index.implementers.get(interface_qn)?.iter();
        let only = classes.next()?;
        classes.next().is_none().then_some(only.as_str())
    }

    /// `same_definition`: the other names the function is registered under,
    /// in order.
    pub fn same_definition(&self, qualified_name: &str) -> impl Iterator<Item = &'a str> {
        let names = self.linked.modules.same_definitions.get(qualified_name);
        names.into_iter().flatten().map(String::as_str)
    }

    /// `is_abstract` and `_is_bodiless_declaration`: an `abstract` member, or
    /// one an interface or an object type declares.
    pub fn is_bodiless(&self, qualified_name: &str) -> bool {
        self.marks_of(qualified_name).is_abstract
            || matches!(
                self.label(container_of(qualified_name)),
                Some(Label::Interface | Label::Type)
            )
    }

    /// `_ts_type_signature`.
    pub fn is_signature(&self, qualified_name: &str) -> bool {
        self.index.registry.label(qualified_name) == Some(Label::Method)
            && matches!(
                self.label(container_of(qualified_name)),
                Some(Label::Interface | Label::Type)
            )
    }

    /// What `find` works out of the method, asked of a run once; an answer it
    /// gives up on (None) is kept from no other file. Two workers may ask at
    /// the same time, and work it out the same.
    pub fn method_return(
        &self,
        method_qn: &str,
        find: impl FnOnce() -> Option<Option<String>>,
    ) -> Option<String> {
        remembered(&self.method_returns, method_qn.to_owned(), find).flatten()
    }

    /// The same of a callable's result.
    pub fn result(
        &self,
        asked: Asked,
        find: impl FnOnce() -> Option<Option<String>>,
    ) -> Option<String> {
        remembered(&self.results, asked, find).flatten()
    }
}

/// The kinds one name can hold two of in a file (`_TWIN_LABELS`).
fn is_twin_label(label: Label) -> bool {
    matches!(label, Label::Function | Label::Class)
}

fn holds(names: &HashMap<String, Vec<String>>, module_qn: &str, name: &str) -> bool {
    names
        .get(module_qn)
        .is_some_and(|names| names.iter().any(|held| held == name))
}

/// The answer kept under `key`, else what `find` works out, kept unless it
/// gave up (None).
pub(super) fn remembered<K: std::hash::Hash + Eq, T: Clone>(
    kept: &Kept<K, T>,
    key: K,
    find: impl FnOnce() -> Option<T>,
) -> Option<T> {
    let held = || kept.lock().unwrap_or_else(PoisonError::into_inner);
    let known = held().get(&key).cloned();
    if known.is_some() {
        return known;
    }
    let found = find()?;
    held().insert(key, found.clone());
    Some(found)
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
