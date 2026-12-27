//! Go's own tables in the project index, and stage 6's receiver methods
//! (docs/reports/PHASE3_GO.md, section 3).
//!
//! The fold fills the tables file by file, in walk order, keyed by
//! qualified name as the definition processor keys them, so a later entry
//! replaces an earlier one where Python's dicts do: each module's package
//! clause (`go_package_names`), each method spec's signature with its
//! package and file (`go_methods`), each free function's first result
//! (`go_function_return_types`, keyed by the natural name pass 2 asked
//! for, as Python keys it), each interface's embedded types as written with
//! its package and file (`go_interfaces`), and each file's build constraint
//! (`GoBuilds`).
//!
//! A method with a receiver type waits for stage 6
//! (`resolve_deferred_go_methods`): its type may be declared in another
//! file of the package, registered after it. Once every file's definitions
//! are in, each is placed in the order its file was walked, under the type
//! `_resolve_go_container_qn` chooses: the same file's, else one its
//! package declares and its file sees, a build compiling it preferred among
//! several, else the same file's name as a fallback.

use std::collections::{BTreeMap, BTreeSet, HashMap};

use super::builds::{decide, Expr};
use super::extract::{GoFile, Receiver, Signature};
use super::facts::{pending_imports, Members, Owner};
use super::props::{module_row, Enclosing, NodeRow};
use super::rows::{Child, Contained, Parent};
use crate::engine::merge::registry::container_of;
use crate::engine::merge::{Label, ProjectIndex};

#[cfg(test)]
mod tests;

/// Between a package's folder and its clause (`package_key`).
const PACKAGE_SEPARATOR: char = ':';
/// The folder of a file at the root (`PurePosixPath("a.go").parent`).
const ROOT_FOLDER: &str = ".";
const PATH_SEPARATOR: char = '/';
const DOT: char = '.';
/// The stem a test file's ends with (`cs.GO_TEST_FILE_SUFFIX`).
pub(crate) const TEST_STEM_SUFFIX: &str = "_test";
/// What a receiver's type can be registered as (`_GO_TYPE_NODE_TYPES`).
const TYPE_LABELS: [Label; 3] = [Label::Class, Label::Type, Label::Interface];

/// A method's signature, the package declaring it (`package_key`) and its
/// file (`GoMethodSpec`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct MethodSpec {
    pub signature: Signature,
    pub result_parameter: Option<usize>,
    pub package: String,
    pub file: String,
}

/// The types a Go interface embeds, as written, its package, its file and
/// its module (`GoInterfaceDecl`, and the module `go_interfaces_parsed`
/// records, whose imports its embeds are resolved through).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct InterfaceDecl {
    pub embeds: Vec<String>,
    pub package: String,
    pub file: String,
    pub module: String,
}

/// A receiver method waiting for stage 6, with the module and file that
/// declare it.
/// A recorded definition's label, its qualified name and its container
/// (`FunctionLocation`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Location {
    pub label: Label,
    pub qualified_name: String,
    pub container: Option<String>,
}

#[derive(Debug, Clone, PartialEq, Eq)]
struct Deferred {
    module_qn: String,
    path: String,
    receiver: Receiver,
    /// Its type facts and parameters, when its file was read for its rows.
    members: Option<Members>,
}

/// Go's own tables, and the receiver methods stage 6 places.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct GoIndex {
    /// Each package variable that holds one function for good, by package and
    /// name: the module that declares it and the function its initializer
    /// names. None, until `place_receivers`, for one declared twice, started
    /// as anything else or assigned to.
    pub package_bindings: BTreeMap<String, Option<(String, String)>>,
    /// Each definition's name token and start, and each receiver method's
    /// name token, by module and position, as the definition processor
    /// records them (`function_locations`): what a call site's caller and
    /// the type checker's targets are found by.
    pub locations: HashMap<(String, usize, usize), Location>,
    /// Each function's and method's single result's type name, under the
    /// name it asked for (`method_return_types`).
    pub chain_returns: BTreeMap<String, String>,
    /// Each struct's fields and their types (`class_field_types`).
    pub field_types: BTreeMap<String, BTreeMap<String, String>>,
    pub struct_embeds: BTreeMap<String, Vec<String>>,
    /// Each alias and the type it is written for (`_go_aliases_in`).
    pub aliases: BTreeMap<String, String>,
    /// Each function's and method's parameters its body calls, with their
    /// places (`callable_params`).
    pub callable_params: BTreeMap<String, Vec<(String, usize)>>,
    pub packages: BTreeMap<String, String>,
    pub methods: BTreeMap<String, MethodSpec>,
    pub return_types: BTreeMap<String, String>,
    /// Each interface's declaration, in the order its interface was
    /// registered, as Python's dict holds them.
    pub interfaces: Vec<(String, InterfaceDecl)>,
    /// Each Go file's build constraint, by its path from the root.
    pub builds: BTreeMap<String, Expr>,
    /// The run's Go files that could not be read when the index was read
    /// (`Engine::go_index`), by their path from the root, in walk order.
    /// They claim nothing, so their rows are missing, and the run marks
    /// them to be read again, or an unchanged hash would keep them missing.
    pub unreadable: Vec<String>,
    /// Whether the files were read for their node properties
    /// (`Engine::go_index_with`).
    pub props_read: bool,
    /// The md5 of the bytes each Go file held when the index read it, as
    /// lowercase hex, by its path from the root: what the run compares with
    /// the bytes it commits to its hash cache, as a file edited in between
    /// has rows and an index that describe another source.
    pub read_digests: BTreeMap<String, String>,
    /// Each Go file's node rows, by its path from the root: its Module's,
    /// its definitions' in registration order, then its receiver methods'
    /// as stage 6 placed them.
    pub definition_rows: BTreeMap<String, Vec<NodeRow>>,
    /// Each such file's module, and what contains each of its definitions,
    /// in the order of its node rows, for its relationship rows (`rows`);
    /// with its members and what it queues for after stage 6 (`facts`).
    pub containment: BTreeMap<String, Contained>,
    deferred: Vec<Deferred>,
}

impl GoIndex {
    /// Fold a Go file's facts: `names` are the qualified names its
    /// definitions took, in order, and `naturals` the names they asked for.
    pub(crate) fn fold(
        &mut self,
        module_qn: &str,
        path: &str,
        (names, naturals, positions): (&[String], &[String], &[(usize, usize)]),
        go: GoFile,
    ) {
        let stem = super::calls::view::file_stem(path);
        let package = module_qn.strip_suffix(stem).unwrap_or(module_qn);
        for (name, value) in go.package_bindings {
            self.package_bindings
                .entry(format!("{package}{name}"))
                .and_modify(|binding| *binding = None)
                .or_insert_with(|| value.map(|v| (module_qn.to_owned(), v)));
        }
        if let Some(clause) = &go.package {
            self.packages.insert(module_qn.to_owned(), clause.clone());
        }
        let mut receiver_members: HashMap<usize, Members> = HashMap::new();
        if let Some(read) = go.props {
            receiver_members.extend(read.receivers);
            let rows = self.definition_rows.entry(path.to_owned()).or_default();
            rows.push(module_row(
                module_qn,
                path,
                read.docstring,
                go.package.as_deref(),
            ));
            let contained = self
                .containment
                .entry(path.to_owned())
                .or_insert_with(|| Contained {
                    module_qn: module_qn.to_owned(),
                    ..Contained::default()
                });
            let labels: HashMap<usize, Label> = read
                .definitions
                .iter()
                .map(|(at, definition)| (*at, definition.label))
                .collect();
            let interface_of: HashMap<usize, usize> = go
                .interface_method_names
                .iter()
                .map(|(at, interface_at, _)| (*at, *interface_at))
                .collect();
            let mut enclosed: HashMap<usize, Enclosing> = read.enclosed.into_iter().collect();
            for (at, definition) in read.definitions {
                let Some(qn) = names.get(at) else {
                    continue;
                };
                let interface = interface_of.get(&at).and_then(|of| names.get(*of));
                let parent = match (interface, enclosed.remove(&at)) {
                    (Some(interface), _) => Parent::Interface(interface.clone()),
                    (None, Some(enclosing)) => Parent::Enclosing(enclosing),
                    (None, None) => Parent::Module,
                };
                contained.children.push(Child {
                    label: definition.label,
                    qualified_name: qn.clone(),
                    parent,
                });
                rows.push(NodeRow::new(
                    definition.label.name(),
                    qn,
                    definition.properties,
                ));
            }
            // In the order pass 2 queues them: each definition's, in
            // registration order.
            for (at, members) in read.members {
                let (Some(qn), Some(label)) = (names.get(at), labels.get(&at)) else {
                    continue;
                };
                let owner = Owner {
                    label: *label,
                    qualified_name: qn,
                    module_qn,
                    path,
                };
                owner.add(members, &mut contained.members, &mut contained.pending);
            }
            contained.pending.imports = pending_imports(module_qn, read.imports);
        }
        let package = package_key(path, go.package.as_deref());
        for (at, signature) in go.signatures {
            if let Some(method_qn) = names.get(at) {
                self.methods.insert(
                    method_qn.clone(),
                    MethodSpec {
                        signature,
                        result_parameter: None,
                        package: package.clone(),
                        file: path.to_owned(),
                    },
                );
            }
        }
        for (at, embeds) in go.interfaces {
            if let Some(interface_qn) = names.get(at) {
                self.interfaces.push((
                    interface_qn.clone(),
                    InterfaceDecl {
                        embeds,
                        package: package.clone(),
                        file: path.to_owned(),
                        module: module_qn.to_owned(),
                    },
                ));
            }
        }
        for (at, first) in go.first_results {
            // Under the name it asked for: pass 2 records it under the
            // natural name, not the `@line` one a duplicate took.
            if let Some(natural) = naturals.get(at) {
                self.return_types.insert(natural.clone(), first);
            }
        }
        for (at, chain) in go.chain_returns {
            if let Some(natural) = naturals.get(at) {
                self.chain_returns.insert(natural.clone(), chain);
            }
        }
        for (at, invoked) in go.callable_params {
            if let Some(qn) = names.get(at) {
                self.callable_params.insert(qn.clone(), invoked);
            }
        }
        for (at, embeds) in go.struct_embeds {
            if let Some(qn) = names.get(at) {
                self.struct_embeds.insert(qn.clone(), embeds);
            }
        }
        for (at, written) in go.aliases {
            if let Some(qn) = names.get(at) {
                self.aliases.insert(qn.clone(), written);
            }
        }
        for (at, fields) in go.fields {
            if let Some(class_qn) = names.get(at) {
                self.field_types
                    .insert(class_qn.clone(), fields.into_iter().collect());
            }
        }
        // A free function's start and its name token, each to the same
        // location, in registration order: the later write wins.
        let mut named: HashMap<usize, (usize, usize)> = go.name_positions.into_iter().collect();
        for (at, qn) in names.iter().enumerate() {
            let Some(&(line, column)) = positions.get(at) else {
                continue;
            };
            let Some(name) = named.remove(&at) else {
                continue;
            };
            let location = Location {
                label: Label::Function,
                qualified_name: qn.clone(),
                container: None,
            };
            self.locations
                .insert((module_qn.to_owned(), line, column), location.clone());
            self.locations
                .insert((module_qn.to_owned(), name.0, name.1), location);
        }
        // An interface method's name token, which the type checker names a
        // call through the interface by.
        for (at, interface_at, (line, column)) in go.interface_method_names {
            let (Some(method_qn), Some(interface_qn)) = (names.get(at), names.get(interface_at))
            else {
                continue;
            };
            self.locations.insert(
                (module_qn.to_owned(), line, column),
                Location {
                    label: Label::Method,
                    qualified_name: method_qn.clone(),
                    container: Some(interface_qn.clone()),
                },
            );
        }
        self.builds.insert(path.to_owned(), go.constraint);
        self.deferred.extend(
            go.receivers
                .into_iter()
                .enumerate()
                .map(|(at, receiver)| Deferred {
                    module_qn: module_qn.to_owned(),
                    path: path.to_owned(),
                    receiver,
                    members: receiver_members.remove(&at),
                }),
        );
    }
}

/// `package_key(rel_path, clause)`: a package is its folder and its clause.
pub fn package_key(rel_path: &str, clause: Option<&str>) -> String {
    let folder = rel_path
        .rfind(PATH_SEPARATOR)
        .map_or(ROOT_FOLDER, |at| &rel_path[..at]);
    format!("{folder}{PACKAGE_SEPARATOR}{}", clause.unwrap_or_default())
}

/// A file's folder, for telling two files of one package apart from two
/// of different folders.
fn folder(rel_path: &str) -> &str {
    rel_path
        .rfind(PATH_SEPARATOR)
        .map_or("", |at| &rel_path[..at])
}

/// A path's stem as pathlib reads it: its name less its suffix.
pub(crate) fn stem(rel_path: &str) -> &str {
    let name = &rel_path[rel_path.rfind(PATH_SEPARATOR).map_or(0, |at| at + 1)..];
    match name.rfind(DOT) {
        Some(at) if at > 0 && at < name.len() - 1 => &name[..at],
        _ => name,
    }
}

/// Whether a file is a `_test.go` file, by its stem as pathlib reads it
/// (`is_test_file`).
pub(crate) fn is_test_file(rel_path: &str) -> bool {
    stem(rel_path).ends_with(TEST_STEM_SUFFIX)
}

/// The build decisions stage 6 asks, each set of constraints once.
struct Builds<'a> {
    constraints: &'a BTreeMap<String, Expr>,
    decided: HashMap<BTreeSet<Expr>, Option<bool>>,
}

impl Builds<'_> {
    /// Whether one build certainly compiles both files
    /// (`GoBuilds.together`).
    fn together(&mut self, first: &str, second: &str) -> bool {
        let key: BTreeSet<Expr> = [first, second]
            .iter()
            .map(|path| {
                self.constraints
                    .get(*path)
                    .cloned()
                    .unwrap_or_else(Expr::always)
            })
            .collect();
        *self
            .decided
            .entry(key)
            .or_insert_with_key(|key| decide(key.iter().cloned()))
            == Some(true)
    }
}

/// Stage 6: each receiver method placed under its type, in the order its
/// file was walked, and registered with its file, as
/// `resolve_deferred_go_methods` registers it.
pub fn place_receivers(index: &mut ProjectIndex) {
    // Every file is folded: a name is written in its package or it is not.
    index.go.package_bindings.retain(|_, held| held.is_some());
    let deferred = std::mem::take(&mut index.go.deferred);
    let constraints = index.go.builds.clone();
    let mut builds = Builds {
        constraints: &constraints,
        decided: HashMap::new(),
    };
    for entry in deferred {
        let container = container_of_receiver(index, &entry, &mut builds);
        let Some(name) = entry.receiver.name else {
            continue;
        };
        let natural = format!("{container}{DOT}{name}");
        if let Some(chain) = &entry.receiver.chain_return {
            index
                .go
                .chain_returns
                .insert(natural.clone(), chain.clone());
        }
        let method_qn = index.registry.register(
            natural,
            name,
            Label::Method,
            (entry.receiver.line, entry.receiver.column),
            Some(&entry.path),
        );
        if let Some(properties) = entry.receiver.props {
            index
                .go
                .definition_rows
                .entry(entry.path.clone())
                .or_default()
                .push(NodeRow::new(Label::Method.name(), &method_qn, properties));
            if let Some(contained) = index.go.containment.get_mut(&entry.path) {
                contained.children.push(Child {
                    label: Label::Method,
                    qualified_name: method_qn.clone(),
                    parent: Parent::Container(container.clone()),
                });
                if let Some(members) = entry.members {
                    let owner = Owner {
                        label: Label::Method,
                        qualified_name: &method_qn,
                        module_qn: &entry.module_qn,
                        path: &entry.path,
                    };
                    owner.add(members, &mut contained.members, &mut contained.receivers);
                }
            }
        }
        if !entry.receiver.callable_params.is_empty() {
            index
                .go
                .callable_params
                .insert(method_qn.clone(), entry.receiver.callable_params.clone());
        }
        // At its declaration as well as its name, as a free function's is:
        // the call pass finds a body's method at `func`, where rebuilt from
        // the receiver a second build's copy (`T.M@3`) was the first's `T.M`
        // (#3951, Python's #3952).
        let location = Location {
            label: Label::Method,
            qualified_name: method_qn.clone(),
            container: Some(container.clone()),
        };
        index.go.locations.insert(
            (
                entry.module_qn.clone(),
                entry.receiver.line,
                entry.receiver.column,
            ),
            location.clone(),
        );
        if let Some((line, column)) = entry.receiver.name_position {
            index
                .go
                .locations
                .insert((entry.module_qn.clone(), line, column), location);
        }
        let clause = index.go.packages.get(&entry.module_qn).map(String::as_str);
        index.go.methods.insert(
            method_qn,
            MethodSpec {
                signature: entry.receiver.signature,
                result_parameter: entry.receiver.result_parameter,
                package: package_key(&entry.path, clause),
                file: entry.path,
            },
        );
    }
}

/// `_resolve_go_container_qn`.
fn container_of_receiver(
    index: &ProjectIndex,
    entry: &Deferred,
    builds: &mut Builds<'_>,
) -> String {
    let receiver_type = &entry.receiver.receiver_type;
    let same_file = format!("{}{DOT}{receiver_type}", entry.module_qn);
    if index.registry.label(&same_file).is_some() {
        return same_file;
    }
    let visible: Vec<&String> = index
        .registry
        .named(receiver_type)
        .filter(|qn| {
            index
                .registry
                .label(qn)
                .is_some_and(|label| TYPE_LABELS.contains(&label))
                && visible_from(index, container_of(qn), entry)
        })
        .collect();
    let chosen = if visible.len() > 1 {
        let building: Vec<&String> = visible
            .iter()
            .copied()
            .filter(|qn| {
                let type_path = index
                    .modules
                    .get(container_of(qn))
                    .map_or("", |module| module.path.as_str());
                builds.together(&entry.path, type_path)
            })
            .collect();
        building.first().or(visible.first()).copied()
    } else {
        visible.first().copied()
    };
    chosen.cloned().unwrap_or(same_file)
}

/// `_go_type_visible_from`: whether a type of `type_module` is one the
/// receiver's file sees: in its folder and package, and not a test file's
/// unless the receiver's file is a test file too.
fn visible_from(index: &ProjectIndex, type_module: &str, entry: &Deferred) -> bool {
    let type_path = index
        .modules
        .get(type_module)
        .map(|module| module.path.as_str());
    if let Some(type_path) = type_path {
        if !is_test_file(&entry.path) && is_test_file(type_path) {
            return false;
        }
    }
    let packages = &index.go.packages;
    if let (Some(method_package), Some(type_package)) =
        (packages.get(&entry.module_qn), packages.get(type_module))
    {
        if method_package != type_package {
            return false;
        }
    }
    match type_path {
        Some(type_path) => folder(type_path) == folder(&entry.path),
        // A type of no module the index holds: Python's qn-prefix fallback.
        None => container_of(type_module) == container_of(&entry.module_qn),
    }
}
