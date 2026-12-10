//! Go's part of the project index, folded from its files' declarations
//! (docs/reports/PHASE3_GO.md, section 3, stage 4's merge and stage 6's
//! receiver methods): the definitions, each by the name the registry gives
//! it, their simple names, the methods' signatures, the interfaces'
//! declarations and the free functions' first results.
//!
//! Files are folded in the order pass 2 registers them, the run's walk
//! order. A file's free functions register first, then its types, each
//! interface's methods right after it; each receiver method waits until
//! every file's types are in, then registers under its receiver type, in
//! the order the files were walked. The order decides which of two
//! definitions of one name keeps it plain (`Registry::register_unique`).
//!
//! The registry holds Go's definitions only: no other language's module
//! shares a qualified name's prefix with a Go module, so no other
//! definition can take a Go one's name.

use std::collections::{BTreeMap, BTreeSet, HashMap};
use std::path::Path;

use super::builds::GoBuilds;
use super::definitions::{Declarations, Label, Method, Signature, Start};

#[cfg(test)]
mod tests;

/// Before the line a duplicate's name is told apart by (`cs.DUP_QN_MARKER`).
const LINE_MARKER: char = '@';
/// Before the column, when the line alone does not (`DUP_QN_COLUMN_MARKER`).
const COLUMN_MARKER: char = '_';
/// The column slots one file's twin of another file's definition skips
/// (`_ORIGIN_SLOT`): past any real column.
const ORIGIN_SLOT: usize = 10_000;
/// Between a qualified name's parts.
const DOT: char = '.';
/// A test file's stem ends so (`cs.GO_TEST_FILE_SUFFIX`).
const TEST_SUFFIX: &str = "_test";
/// Between a package key's folder and clause (`cs.CHAR_COLON`).
const COLON: char = ':';
/// The folder of a file at the root, as `PurePosixPath.parent` names it.
const ROOT_FOLDER: &str = ".";

/// The label of a registered definition.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
pub enum Registered {
    Function,
    Method,
    Type(Label),
}

impl Registered {
    /// The label's name in the graph.
    pub fn name(self) -> &'static str {
        match self {
            Registered::Function => "Function",
            Registered::Method => "Method",
            Registered::Type(label) => label.name(),
        }
    }
}

/// One Go file to fold: its module, its path from the root (`/` between
/// parts), its package clause, and what it declares.
pub struct GoFile<'a> {
    pub module: &'a str,
    pub rel_path: &'a str,
    pub clause: Option<&'a str>,
    pub declarations: Declarations,
}

/// A method's signature, its package (`package_key`) and its file.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct MethodSpec {
    pub signature: Signature,
    pub package: String,
    pub file: String,
}

/// An interface's embeds as written, its package and its file.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct InterfaceSpec {
    pub embeds: Vec<String>,
    pub package: String,
    pub file: String,
}

/// Go's part of the index.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct GoIndex {
    pub definitions: BTreeMap<String, Registered>,
    pub simple_names: BTreeMap<String, BTreeSet<String>>,
    pub methods: BTreeMap<String, MethodSpec>,
    pub interfaces: BTreeMap<String, InterfaceSpec>,
    pub return_types: BTreeMap<String, String>,
}

/// The names `FunctionRegistryTrie.register_unique_qn` hands out.
#[derive(Default)]
struct Registry {
    columns: HashMap<String, usize>,
    origins: HashMap<String, String>,
}

impl Registry {
    /// A name for the definition at `start` whose natural name is
    /// `natural`: the natural name while nothing holds it, else
    /// `natural@line`, with `_col` when another column claimed that line
    /// first; a definition passing its file as `origin` (a Go method, whose
    /// natural name its receiver type's file gives) moves to the first
    /// column slot past any real one that another file does not hold.
    fn register_unique(
        &mut self,
        entries: &BTreeMap<String, Registered>,
        natural: &str,
        start: Start,
        origin: Option<&str>,
    ) -> String {
        if !entries.contains_key(natural) {
            return natural.to_owned();
        }
        let line_variant = format!("{natural}{LINE_MARKER}{}", start.line);
        let claimed = *self.columns.entry(line_variant.clone()).or_insert(start.col);
        let mut variant = if claimed == start.col {
            line_variant
        } else {
            format!("{line_variant}{COLUMN_MARKER}{}", start.col)
        };
        if let Some(origin) = origin {
            let mut slot = 0;
            while self
                .origins
                .entry(variant.clone())
                .or_insert_with(|| origin.to_owned())
                != origin
            {
                slot += 1;
                variant = format!(
                    "{natural}{LINE_MARKER}{}{COLUMN_MARKER}{}",
                    start.line,
                    start.col + ORIGIN_SLOT * slot
                );
            }
        }
        variant
    }
}

/// Registers `qn` under `label`, findable by `name` and, as the registry
/// indexes every name it holds, by its last part: a duplicate's variant
/// (`init@7`) by that too.
fn register(index: &mut GoIndex, qn: String, label: Registered, name: &str) {
    let last = qn.rsplit(DOT).next().unwrap_or_default().to_owned();
    index
        .simple_names
        .entry(last)
        .or_default()
        .insert(qn.clone());
    index
        .simple_names
        .entry(name.to_owned())
        .or_default()
        .insert(qn.clone());
    index.definitions.insert(qn, label);
}

/// `PurePosixPath(rel_path).parent.as_posix()`.
fn folder(rel_path: &str) -> &str {
    match rel_path.rsplit_once('/') {
        Some(("", _)) => "/",
        Some((parent, _)) => parent,
        None => ROOT_FOLDER,
    }
}

/// `PurePath.stem` of the file's name.
fn stem(rel_path: &str) -> &str {
    let name = rel_path.rsplit('/').next().unwrap_or_default();
    match name.rfind('.') {
        Some(dot) if dot > 0 && dot < name.len() - 1 => &name[..dot],
        _ => name,
    }
}

/// `package_key`: a package is its folder and its clause together.
fn package_key(rel_path: &str, clause: Option<&str>) -> String {
    format!("{}{COLON}{}", folder(rel_path), clause.unwrap_or_default())
}

/// The module part of a type's qualified name (`qn.rsplit('.', 1)[0]`).
fn module_of(qn: &str) -> &str {
    qn.rsplit_once(DOT).map_or(qn, |(module, _)| module)
}

/// A receiver method waiting for every file's types: its file's index in
/// the fold, its receiver type and itself.
struct Deferred<'a> {
    file: usize,
    receiver_type: &'a str,
    method: &'a Method,
}

/// The fold of `files`, in the order given, under the repository at `root`
/// (whose files' build constraints decide between a type each build
/// declares again).
pub fn fold(root: &Path, files: &[GoFile<'_>]) -> GoIndex {
    let mut index = GoIndex::default();
    let mut registry = Registry::default();
    let mut deferred: Vec<Deferred<'_>> = Vec::new();
    let mut builds = GoBuilds::new(root);
    let clauses: HashMap<&str, Option<&str>> =
        files.iter().map(|file| (file.module, file.clause)).collect();
    let paths: HashMap<&str, &str> = files
        .iter()
        .map(|file| (file.module, file.rel_path))
        .collect();

    for (at, file) in files.iter().enumerate() {
        let package = package_key(file.rel_path, file.clause);
        for function in &file.declarations.functions {
            let natural = format!("{}{DOT}{}", file.module, function.name);
            let qn = registry.register_unique(&index.definitions, &natural, function.start, None);
            register(&mut index, qn.clone(), Registered::Function, &function.name);
            if let Some(first) = &function.first_return {
                index.return_types.insert(qn, first.clone());
            }
        }
        for declared in &file.declarations.types {
            let natural = format!("{}{DOT}{}", file.module, declared.name);
            let qn = registry.register_unique(&index.definitions, &natural, declared.start, None);
            register(
                &mut index,
                qn.clone(),
                Registered::Type(declared.label),
                &declared.name,
            );
            let Some(interface) = &declared.interface else {
                continue;
            };
            index.interfaces.insert(
                qn.clone(),
                InterfaceSpec {
                    embeds: interface.embeds.clone(),
                    package: package.clone(),
                    file: file.rel_path.to_owned(),
                },
            );
            for method in &interface.methods {
                register_method(&mut index, &mut registry, &qn, method, file, &package);
            }
        }
        deferred.extend(file.declarations.receivers.iter().map(|receiver| Deferred {
            file: at,
            receiver_type: &receiver.receiver_type,
            method: &receiver.method,
        }));
    }

    for waiting in deferred {
        let file = &files[waiting.file];
        let container = container(
            &index,
            &mut builds,
            &clauses,
            &paths,
            file,
            waiting.receiver_type,
        );
        let package = package_key(file.rel_path, file.clause);
        register_method(
            &mut index,
            &mut registry,
            &container,
            waiting.method,
            file,
            &package,
        );
    }
    index
}

/// `ingest_method` for a Go method of `container`, with its spec.
fn register_method(
    index: &mut GoIndex,
    registry: &mut Registry,
    container: &str,
    method: &Method,
    file: &GoFile<'_>,
    package: &str,
) {
    let natural = format!("{container}{DOT}{}", method.name);
    let qn = registry.register_unique(
        &index.definitions,
        &natural,
        method.start,
        Some(file.rel_path),
    );
    register(index, qn.clone(), Registered::Method, &method.name);
    index.methods.insert(
        qn,
        MethodSpec {
            signature: method.signature.clone(),
            package: package.to_owned(),
            file: file.rel_path.to_owned(),
        },
    );
}

/// `_go_type_visible_from`: whether a type of `type_module` is one the
/// method's file can declare methods on. Go's package is a folder and a
/// clause together, and a `_test.go` declaration is compiled only with the
/// tests.
fn visible_from(
    clauses: &HashMap<&str, Option<&str>>,
    paths: &HashMap<&str, &str>,
    type_module: &str,
    method: &GoFile<'_>,
) -> bool {
    let type_path = paths.get(type_module).copied();
    let method_is_test = stem(method.rel_path).ends_with(TEST_SUFFIX);
    if !method_is_test && type_path.is_some_and(|path| stem(path).ends_with(TEST_SUFFIX)) {
        return false;
    }
    let type_clause = clauses.get(type_module).copied().flatten();
    if let (Some(method_clause), Some(type_clause)) = (method.clause, type_clause) {
        if method_clause != type_clause {
            return false;
        }
    }
    match type_path {
        Some(type_path) => folder(type_path) == folder(method.rel_path),
        // No Go file: compared by the qualified names' prefixes.
        None => module_of(type_module) == module_of(method.module),
    }
}

/// `_resolve_go_container_qn`: the receiver type in the method's own file,
/// else the one the method's package declares in another file; of a type
/// each build declares again, one a build compiling the method's file
/// holds, else the first by name. A receiver no file declares keeps the
/// name in the method's own file.
fn container(
    index: &GoIndex,
    builds: &mut GoBuilds<'_>,
    clauses: &HashMap<&str, Option<&str>>,
    paths: &HashMap<&str, &str>,
    file: &GoFile<'_>,
    receiver_type: &str,
) -> String {
    let same_file = format!("{}{DOT}{receiver_type}", file.module);
    if index.definitions.contains_key(&same_file) {
        return same_file;
    }
    let visible: Vec<&String> = index
        .simple_names
        .get(receiver_type)
        .into_iter()
        .flatten()
        .filter(|qn| matches!(index.definitions.get(*qn), Some(Registered::Type(_))))
        .filter(|qn| visible_from(clauses, paths, module_of(qn), file))
        .collect();
    let chosen = if visible.len() > 1 {
        let building: Vec<&String> = visible
            .iter()
            .copied()
            .filter(|qn| {
                let type_path = paths.get(module_of(qn)).copied().unwrap_or_default();
                builds.together([file.rel_path, type_path])
            })
            .collect();
        building.first().or(visible.first()).copied()
    } else {
        visible.first().copied()
    };
    chosen.cloned().unwrap_or(same_file)
}
