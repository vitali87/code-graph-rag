//! Stages 5 and 6 for Go (docs/reports/PHASE3_GO.md, section 3): the type
//! checker's proven pairs joined by position, and the interface link, a
//! port of `_join_go_implements` (`codebase_rag/graph_updater.py`) and of
//! `GoInterfaceMixin.link_go_interfaces`
//! (`codebase_rag/parsers/go/interface_ingest.py`), over the project index
//! once its receiver methods are placed.
//!
//! The link, step for step: the predeclared names each package declares;
//! each interface's embeds resolved, one meaning per build where a name is
//! declared per build, and its INHERITS rows; the method sets; the methods a
//! type's other builds declare; full method sets per set of builds; the
//! implicit implementations by method name, counts and predeclared types,
//! outside the modules the type checker analysed and the files it checked;
//! the OVERRIDES of each implementer's methods; the links between the
//! declarations one interface's method set joins; the builds each pair
//! holds in; and `implementers_unknown` on every interface. Its rows are in
//! the order Python wrote them, the join's first.
//!
//! Python's registries are of every language; the engine's index holds
//! Go's. Where Python's steps find a declaration by name and read its label,
//! they find what another language holds directly under a Go module's name
//! too (a C# class `proj.Core.Util.Reader` of `namespace Util` in `Core.cs`,
//! under Go's module `proj.Core.Util` of `Core/Util.go`): a declaration of
//! that Go package to them. The run hands those over (`Others`), and the
//! link here finds them as Python's does. One case stays Python's alone: an
//! embed `pkg.X` looks for `X` among any language's interfaces in `pkg`'s
//! folder, where Python's registry can find a TypeScript or Java interface
//! of that name in a module of its own. The link here finds only Go's and
//! those others.

use std::collections::{BTreeMap, BTreeSet, HashMap, HashSet};
use std::path::Path;
use std::sync::Arc;

use super::builds::{all_of, any_of, file_constraint, negate, Expr};
use super::index::{is_test_file, package_key, InterfaceDecl, MethodSpec, TEST_STEM_SUFFIX};
use super::interfaces::{
    builtin_interface, covering, embedded_method_links, full_method_sets, method_key, satisfies,
    Alternatives, BuildSet, Covered, Decider, FullMethodSets, MethodKey, MethodSet, Ordered, Sig,
    Signature, TypeMethods, PREDECLARED_ALIASES, PREDECLARED_TYPES,
};
use crate::engine::merge::registry::last_part;
use crate::engine::merge::{Label, Position, ProjectIndex};

#[cfg(test)]
mod tests;

/// The graph's names the link's rows carry (`codebase_rag/constants`):
/// labels, relationship types, property keys and values.
pub const INTERFACE: &str = "Interface";
pub const METHOD: &str = "Method";
pub const CLASS: &str = "Class";
pub const IMPLEMENTS: &str = "IMPLEMENTS";
pub const INHERITS: &str = "INHERITS";
pub const OVERRIDES: &str = "OVERRIDES";
pub const QUALIFIED_NAME: &str = "qualified_name";
pub const RESOLUTION: &str = "resolution";
pub const BASE_INDEX: &str = "base_index";
pub const IMPLEMENTERS_UNKNOWN: &str = "implementers_unknown";
/// A pair matched by name and arity alone (`cs.EdgeResolution.HEURISTIC`).
pub const HEURISTIC: &str = "heuristic";
/// Why an interface's implementers are unknown
/// (`cs.GoImplementersUnknown`).
pub const UNKNOWN_BUILDS: &str = "builds";
pub const UNKNOWN_EMBEDS: &str = "embeds";
pub const UNKNOWN_CONSTRAINT: &str = "constraint";
/// Each of them, by the name `codebase_rag/constants` gives it, for the
/// test that holds them to Python's.
pub const NAMES: &[(&str, &str)] = &[
    ("INTERFACE", INTERFACE),
    ("METHOD", METHOD),
    ("CLASS", CLASS),
    ("IMPLEMENTS", IMPLEMENTS),
    ("INHERITS", INHERITS),
    ("OVERRIDES", OVERRIDES),
    ("KEY_QUALIFIED_NAME", QUALIFIED_NAME),
    ("KEY_RESOLUTION", RESOLUTION),
    ("KEY_BASE_INDEX", BASE_INDEX),
    ("KEY_IMPLEMENTERS_UNKNOWN", IMPLEMENTERS_UNKNOWN),
    ("HEURISTIC", HEURISTIC),
    ("BUILDS", UNKNOWN_BUILDS),
    ("EMBEDS", UNKNOWN_EMBEDS),
    ("CONSTRAINT", UNKNOWN_CONSTRAINT),
];

/// The file every Go module's folder holds at its root
/// (`cs.DEP_FILE_GOMOD`).
const GO_MOD: &str = "go.mod";
/// A Go file's extension (`cs.EXT_GO`).
const GO_EXTENSION: &str = ".go";
/// What a package's `_test.go` files' scope adds to its key
/// (`cs.GO_TEST_SCOPE_SUFFIX`).
const TEST_SCOPE_SUFFIX: &str = " [test]";
/// The folder of a file at the root.
const ROOT_FOLDER: &str = ".";
const DOT: char = '.';
const PACKAGE_SEPARATOR: char = ':';
const PATH_SEPARATOR: char = '/';

/// What a Go type that can carry methods is registered as
/// (`_GO_IMPLEMENTER_TYPES`), and what a method's owner can be
/// (`_GO_METHOD_OWNER_TYPES`).
const IMPLEMENTER_LABELS: [Label; 2] = [Label::Class, Label::Type];
const OWNER_LABELS: [Label; 3] = [Label::Class, Label::Type, Label::Interface];
/// What a package-level type declaration is registered as
/// (`go_utils.TYPE_DECLARATION_TYPES`).
const TYPE_DECLARATION_LABELS: [Label; 3] = [Label::Class, Label::Type, Label::Interface];

/// What the type checker's runs found (`SemanticFacts`): each proven pair,
/// the implementer's declaring position and the interface's; the module
/// roots it analysed; the files of them it type-checked; the declarations
/// of the types and interfaces it compared; and the pairs across two modules
/// it refused.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct Facts {
    pub implements: Vec<(Position, Position)>,
    pub analysed_roots: HashSet<String>,
    pub checked_files: BTreeSet<String>,
    pub compared: Vec<Position>,
    pub refuted: Vec<(Position, Position)>,
}

/// A property value a row carries.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Property {
    Text(String),
    Number(usize),
}

/// A relationship row: `start -[rel_type]-> end`, each end a label and a
/// qualified name, and its properties, None where Python passes none.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct RelationshipRow {
    pub start: (&'static str, String),
    pub rel_type: &'static str,
    pub end: (&'static str, String),
    pub properties: Option<Vec<(&'static str, Property)>>,
}

/// A node row: its label and properties, in the order Python's dict holds
/// them.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct NodeRow {
    pub label: &'static str,
    pub properties: Vec<(&'static str, Property)>,
}

/// Per type, per method name, the declarations its build variants hold for
/// it, in Python's order.
pub type VariantMethods = Vec<(String, Vec<(String, Vec<String>)>)>;

/// What the join and the link hand back: their rows, in the order Python
/// writes them (every relationship before the interfaces' nodes), and the
/// tables they refill.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct Link {
    pub relationships: Vec<RelationshipRow>,
    pub nodes: Vec<NodeRow>,
    /// The pairs the type checker proved, as (interface, implementer), in
    /// the join's order.
    pub proven: Vec<(String, String)>,
    /// The pairs matched by name, as (interface, implementer), in the
    /// link's order (`go_guessed_pairs`).
    pub guessed: Vec<(String, String)>,
    /// Each interface's first-party embeds, the INHERITS bases
    /// (`class_inheritance`).
    pub parents: Vec<(String, Vec<String>)>,
    /// The builds each pair holds in (`go_pair_builds`).
    pub pair_builds: Vec<((String, String), Expr)>,
    /// The predeclared names each package scope declares
    /// (`go_builtin_shadows`).
    pub shadows: Vec<(String, Vec<String>)>,
    /// Per type, per method name, the declarations its build variants hold
    /// for it (`go_variant_methods`).
    pub variant_methods: VariantMethods,
    /// Each interface another build declares again, with every declaration
    /// of its name (`go_declaration_variants`).
    pub declaration_variants: Vec<(String, Vec<String>)>,
}

/// The definitions other languages hold directly under a Go module's name,
/// as Python's one registry holds them at stage 6: each one's label, None
/// for one no Go declaration takes (a C# enum), and the names Python finds
/// each by (`simple_name_lookup`: its last dotted part, and that part less
/// a duplicate's `@line`).
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct Others {
    labels: HashMap<String, Option<Label>>,
    named: HashMap<String, BTreeSet<String>>,
}

impl Others {
    /// `found`, each `(qualified name, label as Python spells it)`, less
    /// what `index` registered itself: Go's own definitions.
    pub fn new(index: &ProjectIndex, found: Vec<(String, String)>) -> Others {
        let mut others = Others::default();
        for (qualified_name, label) in found {
            if index.registry.label(&qualified_name).is_some() {
                continue;
            }
            let last = last_part(&qualified_name);
            for name in [last, strip_dup_marker(last)] {
                others
                    .named
                    .entry(name.to_owned())
                    .or_default()
                    .insert(qualified_name.clone());
            }
            let label = LABELS.into_iter().find(|known| known.name() == label);
            others.labels.insert(qualified_name, label);
        }
        others
    }

    /// Each of them whose label a Go declaration takes, with that label.
    pub fn labelled(&self) -> impl Iterator<Item = (&String, Label)> {
        self.labels
            .iter()
            .filter_map(|(qualified_name, label)| Some((qualified_name, (*label)?)))
    }
}

/// Every label a Go declaration takes.
const LABELS: [Label; 5] = [
    Label::Function,
    Label::Method,
    Label::Class,
    Label::Interface,
    Label::Type,
];

/// The join and the link over `index`, its imports as `imports` holds them
/// (the run's maps, stage 6 having pointed them at their own language's
/// modules), and what other languages hold under its modules' names as
/// `others` holds it, with the type checker's `facts`; `root` is the
/// repository's root and `project_name` its project.
pub fn link(
    index: &ProjectIndex,
    root: &Path,
    project_name: &str,
    imports: &HashMap<String, HashMap<String, String>>,
    others: &Others,
    facts: &Facts,
) -> Link {
    let mut linker = Linker::new(index, root, project_name, imports, others);
    let proven = linker.join(facts);
    linker.interfaces(facts, proven);
    linker.out
}

/// A method owner's declarations of one method: one per build that
/// declares it again, each with its signature (in its package), its
/// package and file, and its qualified name.
#[derive(Debug, Clone)]
struct Declaration {
    signature: Sig,
    package: String,
    file: String,
    method_qn: String,
}

/// Each method owner's method set, the package declaring it, and every
/// declaration of each of its methods (`_GoMethodOwners`), in Python's
/// order.
#[derive(Default)]
struct Owners {
    method_sets: Ordered<String, Ordered<MethodKey, Vec<Sig>>>,
    packages: HashMap<String, String>,
    declarations: HashMap<String, Ordered<MethodKey, Vec<Declaration>>>,
}

impl Owners {
    /// `_add_declaration`.
    fn add(&mut self, owner: &str, key: MethodKey, declaration: Declaration) {
        self.method_sets
            .entry(owner.to_owned(), Ordered::default)
            .entry(key.clone(), Vec::new)
            .push(Arc::clone(&declaration.signature));
        self.packages
            .insert(owner.to_owned(), declaration.package.clone());
        self.declarations
            .entry(owner.to_owned())
            .or_default()
            .entry(key, Vec::new)
            .push(declaration);
    }

    /// An owner's method set as a method set (`dict(own.get(qn, {}))`).
    fn method_set(&self, owner: &str) -> MethodSet {
        self.method_sets
            .get(&owner.to_owned())
            .map(|set| {
                set.iter()
                    .map(|(key, signatures)| (key.clone(), signatures.clone()))
                    .collect()
            })
            .unwrap_or_default()
    }
}

/// The type checker's positions as the index names them.
struct Compared<'a> {
    types: HashSet<&'a str>,
    /// Each (type, interface) pair across two modules it refused.
    refuted: HashSet<(&'a str, &'a str)>,
}

impl<'a> Compared<'a> {
    fn new(index: &'a ProjectIndex, facts: &Facts) -> Self {
        let named = |position: &Position| {
            let found = index.type_locations.get(position);
            found.map(|(qn, _)| qn.as_str())
        };
        Compared {
            types: facts.compared.iter().filter_map(named).collect(),
            refuted: facts
                .refuted
                .iter()
                .filter_map(|(implementer, interface)| {
                    Some((named(implementer)?, named(interface)?))
                })
                .collect(),
        }
    }
}

struct Linker<'a> {
    index: &'a ProjectIndex,
    root: &'a Path,
    project_name: &'a str,
    imports: &'a HashMap<String, HashMap<String, String>>,
    others: &'a Others,
    decider: Decider,
    /// The methods' declarations in the order they were registered, as
    /// Python's `go_methods` holds them.
    methods: Vec<(&'a String, &'a MethodSpec)>,
    /// Each natural name's registrations (`function_registry.variants`).
    variants: HashMap<&'a str, Vec<&'a str>>,
    /// Constraints of files the fold never read, read once.
    unread: HashMap<String, Expr>,
    /// Each folder's module root (`module_root`'s memo).
    roots: HashMap<String, Option<String>>,
    shadows: HashMap<String, BTreeSet<String>>,
    /// Each interface's declaration, by qualified name.
    declared: HashMap<&'a str, &'a InterfaceDecl>,
    /// Per type, per method name, the declarations its build variants hold
    /// for it, in Python's order.
    variant_methods: Ordered<String, Ordered<String, Vec<String>>>,
    out: Link,
}

impl<'a> Linker<'a> {
    fn new(
        index: &'a ProjectIndex,
        root: &'a Path,
        project_name: &'a str,
        imports: &'a HashMap<String, HashMap<String, String>>,
        others: &'a Others,
    ) -> Linker<'a> {
        let mut methods = Vec::with_capacity(index.go.methods.len());
        let mut variants: HashMap<&str, Vec<&str>> = HashMap::new();
        for entry in index.registry.registered() {
            if let Some((qn, spec)) = index.go.methods.get_key_value(&entry.qualified_name) {
                methods.push((qn, spec));
            }
            if entry.qualified_name != entry.natural {
                let bucket = variants
                    .entry(entry.natural.as_str())
                    .or_insert_with(|| vec![entry.natural.as_str()]);
                if !bucket.contains(&entry.qualified_name.as_str()) {
                    bucket.push(entry.qualified_name.as_str());
                }
            }
        }
        Linker {
            index,
            root,
            project_name,
            imports,
            others,
            decider: Decider::default(),
            methods,
            variants,
            unread: HashMap::new(),
            roots: HashMap::new(),
            shadows: HashMap::new(),
            declared: index
                .go
                .interfaces
                .iter()
                .map(|(qn, decl)| (qn.as_str(), decl))
                .collect(),
            variant_methods: Ordered::default(),
            out: Link::default(),
        }
    }

    /// `function_registry.get(qn)`, of Go's definitions and the others.
    fn label(&self, qn: &str) -> Option<Label> {
        self.index
            .registry
            .label(qn)
            .or_else(|| self.others.labels.get(qn).copied().flatten())
    }

    /// The constraint of the Go file at `rel_path` (`GoBuilds.constraint`):
    /// the fold's, read with the file.
    fn constraint(&mut self, rel_path: &str) -> Expr {
        if rel_path.is_empty() {
            return Expr::always();
        }
        if let Some(constraint) = self.index.go.builds.get(rel_path) {
            return constraint.clone();
        }
        let root = self.root;
        self.unread
            .entry(rel_path.to_owned())
            .or_insert_with(|| file_constraint(root, rel_path))
            .clone()
    }

    /// The path from the root of the file declaring package-level `qn`, ""
    /// when unknown (`_go_declaring_rel`).
    fn declaring_rel(&self, qn: &str) -> &'a str {
        self.index
            .modules
            .get(parent(qn))
            .map_or("", |module| module.path.as_str())
    }

    /// `function_registry.find_ending_with(name)`, of Go's definitions and
    /// the others, sorted.
    fn ending_with(&self, name: &str) -> Vec<&'a String> {
        let registry = &self.index.registry;
        let others = self.others;
        let mut found: Vec<&String> = if name.contains(DOT) {
            let suffix = format!("{DOT}{name}");
            registry
                .labels()
                .keys()
                .chain(others.labels.keys())
                .filter(|qn| qn.ends_with(&suffix))
                .collect()
        } else {
            registry
                .named(name)
                .chain(others.named.get(name).into_iter().flatten())
                .collect()
        };
        found.sort();
        found
    }

    /// The scope that sees Go declaration `qn` when it is package-level
    /// (`_go_declaration_scope`).
    fn declaration_scope(&self, qn: &str) -> Option<String> {
        if self.label(qn) == Some(Label::Method) {
            return None;
        }
        let path = self.declaring_rel(qn);
        if !path.ends_with(GO_EXTENSION) {
            return None;
        }
        let clause = self.index.go.packages.get(parent(qn)).map(String::as_str);
        Some(declaration_scope(path, &package_key(path, clause)))
    }

    /// `shadowed_in(file, package, shadows)`.
    fn shadowed_in(&self, file: &str, package: &str) -> BTreeSet<String> {
        let mut shadowed = self.shadows.get(package).cloned().unwrap_or_default();
        if let Some(test_scope) = self.shadows.get(&declaration_scope(file, package)) {
            shadowed.extend(test_scope.iter().cloned());
        }
        shadowed
    }

    /// `in_package(spec, shadows)`: a method's signature with the
    /// predeclared names its package declares.
    fn in_package(&self, spec: &MethodSpec) -> Sig {
        Arc::new(Signature {
            params: spec.signature.params.clone(),
            results: Some(spec.signature.results.clone()),
            shadowed: self.shadowed_in(&spec.file, &spec.package),
        })
    }

    /// The package of Go file module `module_qn`, as the import map spells
    /// one (`file_package_qn`): the project and its file's folders.
    fn module_package(&self, module_qn: &str) -> String {
        let Some(module) = self.index.modules.get(module_qn) else {
            return parent(module_qn).to_owned();
        };
        let mut package = self.project_name.to_owned();
        if let Some(at) = module.path.rfind(PATH_SEPARATOR) {
            for part in module.path[..at].split(PATH_SEPARATOR) {
                package.push(DOT);
                package.push_str(part);
            }
        }
        package
    }

    /// `_go_imported_file(module_qn, package_qn)`: whether Go file
    /// `module_qn` is a file of the package an import binding `package_qn`
    /// names, and not of the external test package beside it.
    fn imported_file(&self, module_qn: &str, package_qn: &str) -> bool {
        let in_test_file = match self.index.modules.get(module_qn) {
            Some(module) => is_test_file(&module.path),
            None => last_part(module_qn).ends_with(TEST_STEM_SUFFIX),
        };
        let clause = self.index.go.packages.get(module_qn);
        self.module_package(module_qn) == package_qn
            && !(in_test_file && clause.is_some_and(|clause| clause.ends_with(TEST_STEM_SUFFIX)))
    }

    /// The nearest folder at or above `rel_dir` holding a `go.mod`
    /// (`module_root`).
    fn module_root(&mut self, rel_dir: &str) -> Option<String> {
        if let Some(found) = self.roots.get(rel_dir) {
            return found.clone();
        }
        let mut current = if rel_dir.is_empty() {
            ROOT_FOLDER
        } else {
            rel_dir
        };
        let found = loop {
            if self.root.join(current).join(GO_MOD).is_file() {
                break Some(current.to_owned());
            }
            if current == ROOT_FOLDER {
                break None;
            }
            current = current
                .rfind(PATH_SEPARATOR)
                .map_or(ROOT_FOLDER, |at| &current[..at]);
        };
        self.roots.insert(rel_dir.to_owned(), found.clone());
        found
    }

    fn package_root(&mut self, package: Option<&str>) -> Option<String> {
        let package = package?;
        let folder = package
            .rfind(PACKAGE_SEPARATOR)
            .map_or("", |at| &package[..at]);
        self.module_root(folder)
    }

    /// Stage 5: each proven pair whose two declaring positions name types
    /// the index holds, an IMPLEMENTS row each (`_join_go_implements`).
    fn join(&mut self, facts: &Facts) -> Vec<(String, String)> {
        let index = self.index;
        let locations = &index.type_locations;
        for (implementer, interface) in &facts.implements {
            let (Some(found), Some(target)) =
                (locations.get(implementer), locations.get(interface))
            else {
                continue;
            };
            self.out.relationships.push(RelationshipRow {
                start: (found.1.name(), found.0.clone()),
                rel_type: IMPLEMENTS,
                end: (target.1.name(), target.0.clone()),
                properties: None,
            });
            self.out.proven.push((target.0.clone(), found.0.clone()));
        }
        self.out.proven.clone()
    }

    /// Stage 6: the link (`link_go_interfaces`).
    fn interfaces(&mut self, facts: &Facts, proven: Vec<(String, String)>) {
        let index = self.index;
        let proven: HashSet<(String, String)> = proven.into_iter().collect();
        let compared = Compared::new(index, facts);
        self.record_shadows();
        let embeds = self.resolve_embeds();
        let mut owners = self.owners();
        self.share_variant_methods(&mut owners);
        self.record_interface_variants();
        let mut files: HashMap<String, Expr> = HashMap::new();
        for (qn, decl) in &index.go.interfaces {
            let constraint = self.constraint(&decl.file);
            files.insert(qn.clone(), constraint);
        }
        let full = full_method_sets(
            &|qn: &str| owners.method_set(qn),
            &embeds,
            &files,
            &mut self.decider,
        );
        let trusted = &facts.checked_files;
        let trusted_builds = all_of(
            trusted
                .iter()
                .map(|path| self.constraint(path))
                .collect::<Vec<_>>(),
        );
        let mut pairs = PairBuilds {
            owners: &owners,
            sets: &full,
            trusted,
            trusted_builds,
            proven: &proven,
            memo: HashMap::new(),
        };
        let types = self.implementer_types(&owners);
        // Once for both readers, as Python does (#3823).
        let covered = covering(&full.sets, &types);
        let guessed = self.link_implicit(&mut pairs, facts, &compared, &covered);
        let implementers = implementers(&proven, &guessed);
        self.link_overrides(&mut pairs, &implementers, &guessed);
        self.link_embedded_methods(&embeds, &owners, &files);
        self.record_pair_builds(&mut pairs, &implementers);
        self.record_implementers_unknown(&mut pairs, &covered);
    }

    /// `_record_go_builtin_shadows`: the predeclared names each package
    /// declares for itself, by the scope that sees the declaration.
    fn record_shadows(&mut self) {
        let names = PREDECLARED_TYPES
            .iter()
            .chain(PREDECLARED_ALIASES.iter().map(|(alias, _)| alias));
        let mut shadows: HashMap<String, BTreeSet<String>> = HashMap::new();
        for name in names {
            for qn in self.ending_with(name) {
                if let Some(scope) = self.declaration_scope(qn) {
                    shadows.entry(scope).or_default().insert((*name).to_owned());
                }
            }
        }
        let mut written: Vec<(String, Vec<String>)> = shadows
            .iter()
            .map(|(scope, names)| (scope.clone(), names.iter().cloned().collect()))
            .collect();
        written.sort();
        self.out.shadows = written;
        self.shadows = shadows;
    }

    /// `_resolve_go_embeds`: each interface's embedded names, each as the
    /// interfaces (or the predeclared name) it is in the builds that
    /// compile the interface, None when one does not resolve.
    fn resolve_embeds(&mut self) -> Ordered<String, Option<Vec<Alternatives>>> {
        let index = self.index;
        let mut resolved = Ordered::default();
        for (interface_qn, decl) in &index.go.interfaces {
            if self.label(interface_qn) != Some(Label::Interface) {
                continue;
            }
            let embeds = self.parsed_embeds(interface_qn, decl);
            resolved.set(interface_qn.clone(), embeds);
        }
        resolved
    }

    /// `_parsed_embeds`, with the interface's INHERITS rows.
    fn parsed_embeds(
        &mut self,
        interface_qn: &str,
        decl: &InterfaceDecl,
    ) -> Option<Vec<Alternatives>> {
        let all = self.imports;
        let none = HashMap::new();
        let imports = all.get(&decl.module).unwrap_or(&none);
        let mut resolved: Vec<Option<Alternatives>> = Vec::with_capacity(decl.embeds.len());
        for text in &decl.embeds {
            let found = match text.split_once(DOT) {
                None => self.embed_alternatives(decl, text, None),
                Some((qualifier, name)) => match imports.get(qualifier) {
                    Some(package_qn) => self.embed_alternatives(decl, name, Some(package_qn)),
                    None => None,
                },
            };
            resolved.push(found);
        }
        let bases: Vec<String> = resolved
            .iter()
            .filter_map(|found| first_party(found.as_ref()))
            .collect();
        self.record_embedding(interface_qn, bases);
        resolved.into_iter().collect()
    }

    /// `_record_go_embedding`: an embedded interface is to Go what an
    /// extended one is to Java, an INHERITS row with its place in the list.
    fn record_embedding(&mut self, interface_qn: &str, bases: Vec<String>) {
        for (at, base) in bases.iter().enumerate() {
            let label = self.label(base).map_or(CLASS, Label::name);
            self.out.relationships.push(RelationshipRow {
                start: (INTERFACE, interface_qn.to_owned()),
                rel_type: INHERITS,
                end: (label, base.clone()),
                properties: Some(vec![(BASE_INDEX, Property::Number(at))]),
            });
        }
        self.out.parents.push((interface_qn.to_owned(), bases));
    }

    /// `_embed_alternatives`: what embedded `name` is in the builds that
    /// compile `decl`'s file: its own package's (`package_qn` None) or an
    /// imported package's declarations of it.
    fn embed_alternatives(
        &mut self,
        decl: &InterfaceDecl,
        name: &str,
        package_qn: Option<&str>,
    ) -> Option<Alternatives> {
        let builtin = package_qn.is_none() && builtin_interface(name).is_some();
        let meanings = if builtin && !self.shadowed_in(&decl.file, &decl.package).contains(name) {
            Some(vec![(name.to_owned(), Expr::always())])
        } else {
            self.declared_meanings(decl, name, package_qn, builtin)
        };
        meanings.filter(|meanings| !meanings.is_empty())
    }

    /// `_declared_meanings`.
    fn declared_meanings(
        &mut self,
        decl: &InterfaceDecl,
        name: &str,
        package_qn: Option<&str>,
        builtin: bool,
    ) -> Option<Alternatives> {
        let candidates: Vec<&String> = match package_qn {
            None => self.package_declarations(decl, name),
            Some(package_qn) => self
                .ending_with(name)
                .into_iter()
                .filter(|qn| {
                    self.label(qn) == Some(Label::Interface)
                        && self.imported_file(parent(qn), package_qn)
                })
                .collect(),
        };
        let found: Vec<&String> = if candidates.len() == 1 && !builtin {
            candidates
        } else {
            let paired: Vec<(&String, &str)> = candidates
                .into_iter()
                .map(|qn| (qn, self.declaring_rel(qn)))
                .collect();
            self.build_variants(paired, &decl.file)?
        };
        if found
            .iter()
            .any(|qn| self.label(qn) != Some(Label::Interface))
        {
            return None;
        }
        let mut meanings: Alternatives = found
            .into_iter()
            .map(|qn| {
                let path = self.declaring_rel(qn);
                (qn.clone(), self.constraint(path))
            })
            .collect();
        if builtin {
            // The predeclared name in every build that holds none of them.
            let elsewhere = negate(any_of(meanings.iter().map(|(_, builds)| builds.clone())));
            meanings.push((name.to_owned(), elsewhere));
        }
        Some(meanings)
    }

    /// `_go_package_declarations`: the types named `name` that `decl`'s
    /// package declares and its file sees.
    fn package_declarations(&self, decl: &InterfaceDecl, name: &str) -> Vec<&'a String> {
        let seen_from = [
            decl.package.clone(),
            declaration_scope(&decl.file, &decl.package),
        ];
        self.ending_with(name)
            .into_iter()
            .filter(|qn| {
                last_part(qn) == name
                    && self
                        .label(qn)
                        .is_some_and(|label| TYPE_DECLARATION_LABELS.contains(&label))
                    && self
                        .declaration_scope(qn)
                        .is_some_and(|scope| seen_from.contains(&scope))
            })
            .collect()
    }

    /// `GoBuilds.variants(candidates, rel_path)` over the link's files.
    fn build_variants<'q>(
        &mut self,
        candidates: Vec<(&'q String, &str)>,
        rel_path: &str,
    ) -> Option<Vec<&'q String>> {
        super::builds::build_variants(candidates, rel_path, |paths| self.apart(paths))
    }

    /// Whether one build certainly compiles every file of `rel_paths`
    /// (`GoBuilds.together`), or none does (`apart`).
    fn decide_files(&mut self, rel_paths: &[&str]) -> Option<bool> {
        let constraints: BTreeSet<Expr> =
            rel_paths.iter().map(|path| self.constraint(path)).collect();
        self.decider.decide(constraints)
    }

    fn together(&mut self, rel_paths: &[&str]) -> bool {
        self.decide_files(rel_paths) == Some(true)
    }

    fn apart(&mut self, rel_paths: &[&str]) -> bool {
        self.decide_files(rel_paths) == Some(false)
    }

    /// `_go_method_sets`: each method owner's methods, in `go_methods`'
    /// order, each signature in its package.
    fn owners(&self) -> Owners {
        let mut owners = Owners::default();
        for (method_qn, spec) in &self.methods {
            if self.label(method_qn) != Some(Label::Method) {
                continue;
            }
            let owner = parent(method_qn);
            if !self
                .label(owner)
                .is_some_and(|label| OWNER_LABELS.contains(&label))
            {
                continue;
            }
            let name = strip_dup_marker(last_part(method_qn));
            let key = method_key(name, &spec.package);
            let declaration = Declaration {
                signature: self.in_package(spec),
                package: spec.package.clone(),
                file: spec.file.clone(),
                method_qn: (*method_qn).clone(),
            };
            owners.add(owner, key, declaration);
        }
        owners
    }

    /// `_go_implementer_types`: each type that can carry methods, with its
    /// method set, in the owners' order.
    fn implementer_types<'o>(&self, owners: &'o Owners) -> Vec<(&'o str, TypeMethods<'o>)> {
        owners
            .method_sets
            .iter()
            .filter(|(qn, _)| {
                self.label(qn)
                    .is_some_and(|label| IMPLEMENTER_LABELS.contains(&label))
            })
            .map(|(qn, methods)| (qn.as_str(), methods.iter().collect()))
            .collect()
    }

    /// `_share_go_variant_methods`: a type each build declares again is one
    /// type to the methods a file both builds compile declares, so the
    /// other declaration has them too.
    fn share_variant_methods(&mut self, owners: &mut Owners) {
        let mut sorted: Vec<&String> = owners.method_sets.keys().collect();
        sorted.sort();
        let own: Vec<(String, Vec<(MethodKey, Declaration)>)> = sorted
            .into_iter()
            .filter(|owner| {
                self.label(owner)
                    .is_some_and(|label| IMPLEMENTER_LABELS.contains(&label))
            })
            .map(|owner| {
                let declared = owners.declarations[owner]
                    .iter()
                    .flat_map(|(key, all)| {
                        all.iter().map(move |found| (key.clone(), found.clone()))
                    })
                    .collect();
                (owner.clone(), declared)
            })
            .collect();
        let mut shared: Ordered<String, Ordered<String, Vec<String>>> = Ordered::default();
        for (owner, declared) in own {
            for variant in self.type_variants(&owner, &IMPLEMENTER_LABELS) {
                let variant_file = self.declaring_rel(variant);
                for (key, declaration) in &declared {
                    if self.together(&[&declaration.file, variant_file]) {
                        owners.add(variant, key.clone(), declaration.clone());
                        shared
                            .entry(variant.clone(), Ordered::default)
                            .entry(key.1.clone(), Vec::new)
                            .push(declaration.method_qn.clone());
                    }
                }
            }
        }
        self.out.variant_methods = shared
            .iter()
            .map(|(variant, methods)| {
                (
                    variant.clone(),
                    methods
                        .iter()
                        .map(|(name, qns)| (name.clone(), qns.clone()))
                        .collect(),
                )
            })
            .collect();
        self.variant_methods = shared;
    }

    /// `_go_type_variants`: the other declarations of `type_qn`'s name in
    /// its package that no build compiles with it.
    fn type_variants(&mut self, type_qn: &str, labels: &[Label]) -> Vec<&'a String> {
        let scope = self.declaration_scope(type_qn);
        let own_file = self.declaring_rel(type_qn);
        let name = last_part(type_qn);
        let mut found = Vec::new();
        for qn in self.ending_with(name) {
            if qn == type_qn
                || last_part(qn) != name
                || !self.label(qn).is_some_and(|label| labels.contains(&label))
                || self.declaration_scope(qn) != scope
            {
                continue;
            }
            let other_file = self.declaring_rel(qn);
            if self.apart(&[own_file, other_file]) {
                found.push(qn);
            }
        }
        found
    }

    /// `_record_go_interface_variants`.
    fn record_interface_variants(&mut self) {
        let index = self.index;
        let mut groups = Vec::new();
        for (interface_qn, _) in &index.go.interfaces {
            if self.label(interface_qn) != Some(Label::Interface) {
                continue;
            }
            let variants = self.type_variants(interface_qn, &[Label::Interface]);
            if variants.is_empty() {
                continue;
            }
            let mut group: Vec<String> = std::iter::once(interface_qn)
                .chain(variants)
                .cloned()
                .collect();
            group.sort();
            groups.push((interface_qn.clone(), group));
        }
        self.out.declaration_variants = groups;
    }

    /// `_link_implicit_implementations`: the pairs matched by name, outside
    /// what the type checker owns, and the proven pairs it cannot speak for
    /// in every build; an IMPLEMENTS row each, labelled heuristic.
    fn link_implicit(
        &mut self,
        pairs: &mut PairBuilds<'_>,
        facts: &Facts,
        compared: &Compared<'_>,
        covered: &[Covered<'_>],
    ) -> Vec<(String, String)> {
        let full = pairs.sets;
        // An interface whose method set differs between builds: the one
        // build the type checker read speaks for no other.
        let mut per_build: HashSet<&str> = full.varying.iter().map(String::as_str).collect();
        per_build.extend(
            full.sets
                .iter()
                .filter(|(_, sets)| sets.as_ref().is_some_and(|sets| sets.len() > 1))
                .map(|(qn, _)| qn.as_str()),
        );
        let mut found: Vec<(String, String)> = Vec::new();
        let mut seen: HashSet<(&str, &str)> = HashSet::new();
        for &(type_qn, interface_qn, set) in covered {
            if seen.contains(&(type_qn, interface_qn)) {
                continue;
            }
            if pairs.in_some_build(self, type_qn, set) {
                seen.insert((type_qn, interface_qn));
                found.push((type_qn.to_owned(), interface_qn.to_owned()));
            }
        }
        let mut linked: Vec<(String, String)> = Vec::new();
        for (type_qn, interface_qn) in found {
            let pair = (interface_qn.clone(), type_qn.clone());
            if pairs.proven.contains(&pair)
                || self.compiler_owned(pairs, facts, compared, &per_build, &type_qn, &interface_qn)
            {
                continue;
            }
            linked.push((type_qn, interface_qn));
        }
        let mut kept: Vec<(String, String)> = Vec::new();
        let proven = pairs.proven;
        for (interface_qn, type_qn) in proven {
            if per_build.contains(interface_qn.as_str())
                || pairs.partial(self, type_qn, interface_qn)
            {
                kept.push((type_qn.clone(), interface_qn.clone()));
            }
        }
        kept.sort();
        linked.extend(kept);
        for (type_qn, interface_qn) in &linked {
            let label = self.label(type_qn).map_or(CLASS, Label::name);
            self.out.relationships.push(RelationshipRow {
                start: (label, type_qn.clone()),
                rel_type: IMPLEMENTS,
                end: (INTERFACE, interface_qn.clone()),
                properties: Some(vec![(RESOLUTION, Property::Text(HEURISTIC.to_owned()))]),
            });
        }
        let guessed: Vec<(String, String)> = linked
            .into_iter()
            .map(|(type_qn, interface_qn)| (interface_qn, type_qn))
            .collect();
        self.out.guessed = guessed.clone();
        guessed
    }

    /// Whether the type checker answers for the pair alone
    /// (`compiler_owned` and `_GoCompilerView.owns`): a type and an
    /// interface of one module it analysed, both compared, whose
    /// declarations, and every one that may satisfy a method the interface
    /// asks for, are in files it checked. It answers for a pair across two
    /// modules only where it refused it.
    fn compiler_owned(
        &mut self,
        pairs: &PairBuilds<'_>,
        facts: &Facts,
        compared: &Compared<'_>,
        per_build: &HashSet<&str>,
        type_qn: &str,
        interface_qn: &str,
    ) -> bool {
        if per_build.contains(interface_qn) {
            return false;
        }
        let Some(decl) = self.declared.get(interface_qn).copied() else {
            return false;
        };
        let checked = &facts.checked_files;
        if !compared.types.contains(type_qn)
            || !compared.types.contains(interface_qn)
            || !checked.contains(&decl.file)
        {
            return false;
        }
        let declared = pairs.owners.declarations.get(type_qn);
        let methods = pairs.sets.sets[interface_qn]
            .as_ref()
            .and_then(|sets| sets.first())
            .map(|set| &set.methods);
        for (key, wanted) in methods.into_iter().flatten() {
            let files: HashSet<&str> = declared
                .and_then(|declared| declared.get(key))
                .into_iter()
                .flatten()
                .filter(|found| satisfies(std::slice::from_ref(&found.signature), wanted))
                .map(|found| found.file.as_str())
                .collect();
            if files.is_empty() || !files.iter().all(|file| checked.contains(*file)) {
                return false;
            }
        }
        if compared.refuted.contains(&(type_qn, interface_qn)) {
            return true;
        }
        let type_root = self.package_root(pairs.owners.packages.get(type_qn).map(String::as_str));
        let interface_root = self.package_root(Some(&decl.package));
        type_root.is_some()
            && type_root == interface_root
            && type_root.is_some_and(|root| facts.analysed_roots.contains(&root))
    }

    /// `_link_go_overrides`: each implementer's methods OVERRIDES the
    /// interface method it satisfies, for every interface it implements.
    fn link_overrides(
        &mut self,
        pairs: &mut PairBuilds<'_>,
        implementers: &BTreeMap<String, BTreeSet<String>>,
        guessed: &[(String, String)],
    ) {
        let guessed: HashSet<(&str, &str)> = guessed
            .iter()
            .map(|(interface_qn, type_qn)| (interface_qn.as_str(), type_qn.as_str()))
            .collect();
        let owners = pairs.owners;
        for (interface_qn, types) in implementers {
            let Some(declared) = owners.method_sets.get(interface_qn) else {
                continue;
            };
            if declared.is_empty() || !self.declared.contains_key(interface_qn.as_str()) {
                continue;
            }
            for type_qn in types {
                let held = owners.method_sets.get(type_qn);
                let mut shared: Vec<(&MethodKey, &Vec<Sig>)> = declared
                    .iter()
                    .filter(|(key, _)| held.is_some_and(|held| held.contains_key(key)))
                    .collect();
                shared.sort_by(|a, b| a.0.cmp(b.0));
                let guess = guessed.contains(&(interface_qn.as_str(), type_qn.as_str()));
                self.override_pair(pairs, type_qn, interface_qn, &shared, guess);
            }
        }
    }

    /// `_override_pair`: a declaration overrides only in a build where its
    /// type implements the interface.
    fn override_pair(
        &mut self,
        pairs: &mut PairBuilds<'_>,
        type_qn: &str,
        interface_qn: &str,
        shared: &[(&MethodKey, &Vec<Sig>)],
        guessed: bool,
    ) {
        let mut holding = pairs.holding(self, type_qn, interface_qn, !guessed);
        if !guessed && self.decider.impossible([holding.clone()]) {
            holding = Expr::always();
        }
        let of_type = pairs.of_type(self, type_qn);
        let claim = all_of([of_type, holding.clone()]);
        let scope = pairs.interface_builds(interface_qn);
        for (key, wanted) in shared {
            let method_qn = format!("{type_qn}{DOT}{}", key.1);
            let registered: Vec<String> = match self.variants.get(method_qn.as_str()) {
                Some(bucket) => bucket.iter().map(|qn| (*qn).to_owned()).collect(),
                None => vec![method_qn.clone()],
            };
            let shared_variants: Vec<String> = self
                .variant_methods
                .get(&type_qn.to_owned())
                .and_then(|methods| methods.get(&key.1))
                .cloned()
                .unwrap_or_default();
            let mut found = Vec::new();
            for variant in registered.into_iter().chain(shared_variants) {
                let builds = self.method_builds(&variant);
                if self.decider.possible([builds, holding.clone()]) {
                    found.push(variant);
                }
            }
            let mut exact = Vec::new();
            if !guessed {
                for variant in &found {
                    let builds = all_of([self.method_builds(variant), scope.clone()]);
                    if self.decider.holds_wherever(builds, claim.clone()) {
                        exact.push(variant.clone());
                    }
                }
            }
            let target = format!("{interface_qn}{DOT}{}", key.1);
            self.override_declarations(&exact, &target, wanted, Some(pairs.trusted));
            let rest: Vec<String> = found
                .into_iter()
                .filter(|variant| !exact.contains(variant))
                .collect();
            self.override_declarations(&rest, &target, wanted, None);
        }
    }

    /// The builds of the file declaring method `method_qn`
    /// (`_go_method_builds`).
    fn method_builds(&mut self, method_qn: &str) -> Expr {
        match self.index.go.methods.get(method_qn) {
            Some(spec) => {
                let file = spec.file.clone();
                self.constraint(&file)
            }
            None => Expr::always(),
        }
    }

    /// `_override_declarations`: every build's declaration of the method
    /// overrides the interface method; `proven_in` holds the files of the
    /// build the type checker proved the pair for (None for a guessed
    /// pair), where a declaration is the compiler's word.
    fn override_declarations(
        &mut self,
        declarations: &[String],
        interface_method_qn: &str,
        wanted: &[Sig],
        proven_in: Option<&BTreeSet<String>>,
    ) {
        for variant in declarations {
            let spec = self.index.go.methods.get(variant);
            let proven =
                proven_in.is_some_and(|files| spec.is_none_or(|spec| files.contains(&spec.file)));
            let matches = || match spec {
                None => true,
                Some(spec) => satisfies(&[self.in_package(spec)], wanted),
            };
            if proven || matches() {
                self.emit_override(variant, interface_method_qn, !proven);
            }
        }
    }

    /// `_emit_go_override`: an OVERRIDES row between two methods the index
    /// holds, labelled heuristic for a guess.
    fn emit_override(&mut self, method_qn: &str, interface_method_qn: &str, guessed: bool) {
        if self.label(method_qn) != Some(Label::Method)
            || self.label(interface_method_qn) != Some(Label::Method)
        {
            return;
        }
        let properties = if guessed {
            vec![(RESOLUTION, Property::Text(HEURISTIC.to_owned()))]
        } else {
            Vec::new()
        };
        self.out.relationships.push(RelationshipRow {
            start: (METHOD, method_qn.to_owned()),
            rel_type: OVERRIDES,
            end: (METHOD, interface_method_qn.to_owned()),
            properties: Some(properties),
        });
    }

    /// `_link_go_embedded_methods`: an interface method and the
    /// declarations of it its embeds hold, joined.
    fn link_embedded_methods(
        &mut self,
        embeds: &Ordered<String, Option<Vec<Alternatives>>>,
        owners: &Owners,
        files: &HashMap<String, Expr>,
    ) {
        let parents: HashMap<&str, &Vec<String>> = self
            .out
            .parents
            .iter()
            .map(|(qn, bases)| (qn.as_str(), bases))
            .collect();
        let index = self.index;
        let mut bases: Ordered<String, Vec<String>> = Ordered::default();
        for (interface_qn, _) in &index.go.interfaces {
            if self.label(interface_qn) != Some(Label::Interface) {
                continue;
            }
            let mut found: Ordered<String, ()> = Ordered::default();
            for base in parents
                .get(interface_qn.as_str())
                .into_iter()
                .copied()
                .flatten()
            {
                found.set(base.clone(), ());
            }
            for alternatives in embeds
                .get(interface_qn)
                .and_then(Option::as_ref)
                .into_iter()
                .flatten()
            {
                for (base, _) in alternatives {
                    found.set(base.clone(), ());
                }
            }
            bases.set(
                interface_qn.clone(),
                found
                    .keys()
                    .filter(|base| builtin_interface(base).is_none())
                    .cloned()
                    .collect(),
            );
        }
        let own: Ordered<String, Vec<(MethodKey, String)>> = bases
            .keys()
            .map(|interface_qn| {
                let declared = owners
                    .declarations
                    .get(interface_qn)
                    .map(|declared| {
                        declared
                            .iter()
                            .map(|(key, all)| (key.clone(), all[0].method_qn.clone()))
                            .collect()
                    })
                    .unwrap_or_default();
                (interface_qn.clone(), declared)
            })
            .collect();
        for (method_qn, other) in embedded_method_links(&own, &bases, files, &mut self.decider) {
            self.emit_override(&method_qn, &other, false);
        }
    }

    /// `_record_go_pair_builds`: the builds each pair holds in.
    fn record_pair_builds(
        &mut self,
        pairs: &mut PairBuilds<'_>,
        implementers: &BTreeMap<String, BTreeSet<String>>,
    ) {
        let mut found = Vec::new();
        for (interface_qn, types) in implementers {
            if !self.declared.contains_key(interface_qn.as_str()) {
                continue;
            }
            for type_qn in types {
                let guessed = !pairs
                    .proven
                    .contains(&(interface_qn.clone(), type_qn.clone()));
                let of_type = pairs.of_type(self, type_qn);
                let held = pairs.holding(self, type_qn, interface_qn, !guessed);
                let mut holding = all_of([of_type.clone(), held]);
                // A pair the type checker proved that the names cannot see
                // holds wherever both ends do.
                if !guessed && self.decider.impossible([holding.clone()]) {
                    holding = of_type;
                }
                found.push(((interface_qn.clone(), type_qn.clone()), holding));
            }
        }
        self.out.pair_builds = found;
    }

    /// `_record_go_implementers_unknown`: each interface's mark, written on
    /// every interface so a sync clears one that no longer holds.
    fn record_implementers_unknown(&mut self, pairs: &mut PairBuilds<'_>, covered: &[Covered<'_>]) {
        let full = pairs.sets;
        let mut unknown: HashMap<&str, &'static str> = HashMap::new();
        for (interface_qn, sets) in &full.sets {
            if sets.is_none() {
                let reason = if full.varying.contains(interface_qn) {
                    UNKNOWN_BUILDS
                } else {
                    UNKNOWN_EMBEDS
                };
                unknown.insert(interface_qn.as_str(), reason);
            }
        }
        for &(type_qn, interface_qn, set) in covered {
            if !unknown.contains_key(interface_qn) && pairs.undecided(self, type_qn, set) {
                unknown.insert(interface_qn, UNKNOWN_CONSTRAINT);
            }
        }
        let mut interfaces: Vec<&String> = full.sets.keys().collect();
        interfaces.sort();
        for interface_qn in interfaces {
            let reason = unknown.get(interface_qn.as_str()).copied().unwrap_or("");
            self.out.nodes.push(NodeRow {
                label: INTERFACE,
                properties: vec![
                    (QUALIFIED_NAME, Property::Text(interface_qn.clone())),
                    (IMPLEMENTERS_UNKNOWN, Property::Text(reason.to_owned())),
                ],
            });
        }
    }
}

/// The builds in which a type implements an interface (`_GoPairBuilds`).
struct PairBuilds<'p> {
    owners: &'p Owners,
    sets: &'p FullMethodSets,
    /// The files the type checker type-checked: in a pair it proved, a
    /// declaration there is the compiler's in the build it read.
    trusted: &'p BTreeSet<String>,
    /// The build the type checker read compiles every file it checked.
    trusted_builds: Expr,
    proven: &'p HashSet<(String, String)>,
    memo: HashMap<(String, String, bool), Expr>,
}

impl PairBuilds<'_> {
    fn of_type(&self, linker: &mut Linker<'_>, type_qn: &str) -> Expr {
        let path = linker.declaring_rel(type_qn);
        linker.constraint(path)
    }

    /// `within(type_qn, found, proven)`.
    fn within(
        &self,
        linker: &mut Linker<'_>,
        type_qn: &str,
        found: &BuildSet,
        proven: bool,
    ) -> Expr {
        let declared = self.owners.declarations.get(type_qn);
        let mut parts = vec![found.builds.clone(), self.of_type(linker, type_qn)];
        for (key, wanted) in &found.methods {
            let mut options = Vec::new();
            for declaration in declared
                .and_then(|declared| declared.get(key))
                .into_iter()
                .flatten()
            {
                options.push(self.declared(linker, declaration, wanted, proven));
            }
            parts.push(any_of(options));
        }
        all_of(parts)
    }

    /// `_declared(spec, wanted, proven)`: the builds in which a
    /// declaration may be the method `wanted` asks for.
    fn declared(
        &self,
        linker: &mut Linker<'_>,
        declaration: &Declaration,
        wanted: &[Sig],
        proven: bool,
    ) -> Expr {
        let builds = linker.constraint(&declaration.file);
        if satisfies(std::slice::from_ref(&declaration.signature), wanted) {
            return builds;
        }
        if proven && self.trusted.contains(&declaration.file) {
            return all_of([builds, self.trusted_builds.clone()]);
        }
        Expr::never()
    }

    fn in_some_build(&self, linker: &mut Linker<'_>, type_qn: &str, found: &BuildSet) -> bool {
        let within = self.within(linker, type_qn, found, false);
        linker.decider.possible([within])
    }

    /// `undecided(type_qn, found)`: whether cgr cannot tell if a build
    /// holds the type with `found`, or with one of its declarations of a
    /// method `found` asks for.
    fn undecided(&self, linker: &mut Linker<'_>, type_qn: &str, found: &BuildSet) -> bool {
        let within = self.within(linker, type_qn, found, false);
        if linker.decider.decide([within.clone()]).is_none() {
            return true;
        }
        let declared = self.owners.declarations.get(type_qn);
        for (key, _) in &found.methods {
            for declaration in declared
                .and_then(|declared| declared.get(key))
                .into_iter()
                .flatten()
            {
                let builds = linker.constraint(&declaration.file);
                if linker.decider.decide([builds, within.clone()]).is_none() {
                    return true;
                }
            }
        }
        false
    }

    /// `holding(type_qn, interface_qn, proven)`.
    fn holding(
        &mut self,
        linker: &mut Linker<'_>,
        type_qn: &str,
        interface_qn: &str,
        proven: bool,
    ) -> Expr {
        if self.sets.varying.contains(interface_qn) {
            return if self
                .proven
                .contains(&(interface_qn.to_owned(), type_qn.to_owned()))
            {
                self.trusted_builds.clone()
            } else {
                Expr::unknown()
            };
        }
        let key = (type_qn.to_owned(), interface_qn.to_owned(), proven);
        if let Some(found) = self.memo.get(&key) {
            return found.clone();
        }
        let mut options = Vec::new();
        if let Some(Some(sets)) = self.sets.sets.get(interface_qn) {
            for found in sets.iter().filter(|found| !found.methods.is_empty()) {
                options.push(self.within(linker, type_qn, found, proven));
            }
        }
        let holding = any_of(options);
        self.memo.insert(key, holding.clone());
        holding
    }

    /// `interface_builds(interface_qn)`: the builds compiling the
    /// interface, one of its method sets holding.
    fn interface_builds(&self, interface_qn: &str) -> Expr {
        if self.sets.varying.contains(interface_qn) {
            return Expr::unknown();
        }
        match self.sets.sets.get(interface_qn) {
            Some(Some(sets)) => any_of(sets.iter().map(|found| found.builds.clone())),
            _ => Expr::never(),
        }
    }

    /// `partial(type_qn, interface_qn)`: whether a pair the type checker
    /// proved holds in some build holding both ends but not in another.
    fn partial(&mut self, linker: &mut Linker<'_>, type_qn: &str, interface_qn: &str) -> bool {
        let holding = self.holding(linker, type_qn, interface_qn, true);
        let of_type = self.of_type(linker, type_qn);
        let scope = all_of([of_type, self.interface_builds(interface_qn)]);
        !linker.decider.impossible([scope.clone(), holding.clone()])
            && !linker.decider.holds_wherever(scope, holding)
    }
}

/// The Go pairs `interface_implementers` holds once the join and the link
/// replaced theirs: every proven and every guessed one, by interface.
fn implementers(
    proven: &HashSet<(String, String)>,
    guessed: &[(String, String)],
) -> BTreeMap<String, BTreeSet<String>> {
    let mut found: BTreeMap<String, BTreeSet<String>> = BTreeMap::new();
    for (interface_qn, type_qn) in proven.iter().chain(guessed) {
        found
            .entry(interface_qn.clone())
            .or_default()
            .insert(type_qn.clone());
    }
    found
}

/// The interface an embed's INHERITS row names: the first of the
/// declarations it may be (`_first_party`).
fn first_party(alternatives: Option<&Alternatives>) -> Option<String> {
    alternatives?
        .iter()
        .find(|(base, _)| builtin_interface(base).is_none())
        .map(|(base, _)| base.clone())
}

/// `qn.rpartition(".")[0]`: "" for a name with no dot.
fn parent(qn: &str) -> &str {
    qn.rfind(DOT).map_or("", |at| &qn[..at])
}

/// The files of `package` (a `package_key`) that see a package-level
/// declaration in its Go file `rel_path` (`declaration_scope`).
fn declaration_scope(rel_path: &str, package: &str) -> String {
    if is_test_file(rel_path) {
        format!("{package}{TEST_SCOPE_SUFFIX}")
    } else {
        package.to_owned()
    }
}

/// `strip_dup_marker(name)`: `M@12` and `M@12_5` are `M`.
pub(crate) fn strip_dup_marker(name: &str) -> &str {
    let Some(at) = name.rfind('@') else {
        return name;
    };
    let marker = &name[at + 1..];
    let (line, column) = marker.split_once('_').unwrap_or((marker, "1"));
    let digits = |text: &str| !text.is_empty() && text.bytes().all(|byte| byte.is_ascii_digit());
    if digits(line) && digits(column) {
        &name[..at]
    } else {
        name
    }
}
