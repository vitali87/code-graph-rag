//! The registries stage 7 reads for Go, as Python's call resolver holds
//! them once stage 6 has run (`CallResolver`, `TypeInferenceEngine`): the
//! engine's index and its link's tables, read-only, with the lookups the
//! resolver asks of the function registry trie and the build constraints.
//! Python's trie is of every language, so its lookups find what another
//! language holds under a Go module's name too (a C# class
//! `proj.Core.Util.Helper` of `namespace Util` in `Core.cs`, under Go's
//! module of `Core/Util.go`): the trie here holds those of them whose label
//! a Go declaration takes (`link::Others`) beside Go's own.

use std::collections::{BTreeMap, BTreeSet, HashMap, HashSet};
use std::path::Path;
use std::sync::{Mutex, OnceLock};

use crate::engine::go::builds::{all_of, any_of, decide, file_constraint, holds_wherever, Expr};
use crate::engine::go::index::{is_test_file, stem, Location, MethodSpec};
use crate::engine::go::interfaces::Signature as LinkSignature;
use crate::engine::go::link::strip_dup_marker;
use crate::engine::merge::registry::{container_of, last_part};
use crate::engine::merge::{Label, ProjectIndex};

use super::resolve::{free_functions, protocol_impls, FreeFunctions};
use super::CallInputs;

pub(crate) const DOT: char = '.';
pub(crate) const PATH_SEPARATOR: char = '/';
/// The suffix of a Go test file's stem (`cs.GO_TEST_FILE_SUFFIX`).
pub const TEST_SUFFIX: &str = "_test";
/// What a test file's declarations are scoped under (`cs.GO_TEST_SCOPE_SUFFIX`).
const TEST_SCOPE_SUFFIX: &str = " [test]";
/// What a qualified name marks a duplicate by (`cs.DUP_QN_MARKER`).
pub(crate) const DUP_MARKER: char = '@';
pub const DUP_MARKER_TEXT: &str = "@";

/// A call site the type checker names by its file, line, byte column and
/// the callee's name (`CallSiteKey`).
pub type SiteKey = (String, usize, usize, String);

/// The type checker's facts the call pass reads: each exact call site's
/// declared target `(file, line, col)`, and the sites it proved leave the
/// module.
#[derive(Debug, Clone, Default)]
pub struct SiteFacts {
    pub calls: HashMap<SiteKey, (String, usize, usize)>,
    pub externals: HashSet<SiteKey>,
}

/// Everything the call pass reads, built once per run.
pub struct View<'a> {
    pub index: &'a ProjectIndex,
    pub root: &'a Path,
    pub project: &'a str,
    /// Each Go module's import map as the run holds it at stage 7.
    pub imports: &'a HashMap<String, HashMap<String, String>>,
    pub facts: &'a SiteFacts,
    pub checked_files: &'a BTreeSet<String>,
    /// Each module's path from the root, and back.
    pub path_to_module: HashMap<String, String>,
    /// The modules of each folder (`_package_modules`).
    folder_modules: HashMap<String, Vec<String>>,
    /// Each natural name's duplicates, the natural first (`variants`): Go's
    /// in registration order, then other languages' by their place.
    variants: HashMap<String, Vec<String>>,
    /// Every registered name and every other language's, for the prefix
    /// lookups of the trie.
    sorted_names: Vec<String>,
    /// Other languages' definitions under the Go modules' names, by
    /// qualified name and by the names Python finds each by.
    other_labels: HashMap<String, Label>,
    other_named: HashMap<String, Vec<String>>,
    /// Each class's parents (`class_inheritance`): the index's, then the
    /// link's interface embeds over them, in that order, with each entry's
    /// place.
    all_parents: Vec<(String, Vec<String>)>,
    parent_at: HashMap<String, usize>,
    /// The link's tables.
    pub implementers: HashMap<String, Vec<String>>,
    pub guessed: HashSet<(String, String)>,
    pub variant_methods: HashMap<String, HashMap<String, Vec<String>>>,
    pub declaration_variants: HashMap<String, Vec<String>>,
    pub pair_builds: HashMap<(String, String), Expr>,
    pub shadows: HashMap<String, HashSet<String>>,
    /// The constraints decided so far, per set of constraints.
    decided: Mutex<HashMap<BTreeSet<Expr>, Option<bool>>>,
    /// The resolver's tables of the whole index, built at the first file
    /// that asks and read by every file after (`free_functions`,
    /// `protocol_impls`).
    free_functions: OnceLock<FreeFunctions>,
    protocol_impls: OnceLock<HashMap<String, String>>,
}

impl<'a> View<'a> {
    pub fn new(inputs: &CallInputs<'a>) -> View<'a> {
        let CallInputs {
            index,
            link,
            root,
            project,
            imports,
            others,
            facts,
            checked_files,
        } = *inputs;
        let mut path_to_module = HashMap::new();
        let mut folder_modules: HashMap<String, Vec<String>> = HashMap::new();
        for (qn, module) in &index.modules {
            path_to_module.insert(module.path.clone(), qn.clone());
            folder_modules
                .entry(folder(&module.path).to_owned())
                .or_default()
                .push(qn.clone());
        }
        let mut variants: HashMap<String, Vec<String>> = HashMap::new();
        for entry in index.registry.registered() {
            if entry.qualified_name != entry.natural {
                let bucket = variants
                    .entry(entry.natural.clone())
                    .or_insert_with(|| vec![entry.natural.clone()]);
                if !bucket.contains(&entry.qualified_name) {
                    bucket.push(entry.qualified_name.clone());
                }
            }
        }
        let mut sorted_names: Vec<String> = index.registry.labels().keys().cloned().collect();
        let mut other_labels: HashMap<String, Label> = HashMap::new();
        let mut other_named: HashMap<String, Vec<String>> = HashMap::new();
        let mut other_variants: Vec<(MarkerPosition, &String, &str)> = Vec::new();
        for (qualified_name, label) in others.labelled() {
            sorted_names.push(qualified_name.clone());
            other_labels.insert(qualified_name.clone(), label);
            let last = last_part(qualified_name);
            let stripped = strip_dup_marker(last);
            for name in BTreeSet::from([last, stripped]) {
                other_named
                    .entry(name.to_owned())
                    .or_default()
                    .push(qualified_name.clone());
            }
            if stripped.len() < last.len() {
                let natural =
                    &qualified_name[..qualified_name.len() - (last.len() - stripped.len())];
                other_variants.push((
                    marker_position(&last[stripped.len()..]),
                    qualified_name,
                    natural,
                ));
            }
        }
        sorted_names.sort();
        // Python's one registry buckets every language's `@line` variant
        // with its natural name, so a call bound to Go's `func Helper` fans
        // out over a Python method `Helper@2` held under its module (#3948).
        other_variants.sort();
        for (_, qualified_name, natural) in other_variants {
            let bucket = variants
                .entry(natural.to_owned())
                .or_insert_with(|| vec![natural.to_owned()]);
            if !bucket.contains(qualified_name) {
                bucket.push(qualified_name.clone());
            }
        }
        let mut implementers: HashMap<String, Vec<String>> = HashMap::new();
        for (interface, implementer) in link.proven.iter().chain(&link.guessed) {
            let held = implementers.entry(interface.clone()).or_default();
            if !held.contains(implementer) {
                held.push(implementer.clone());
            }
        }
        let mut all_parents: Vec<(String, Vec<String>)> = Vec::new();
        let mut parent_at: HashMap<String, usize> = HashMap::new();
        for (qn, bases) in index
            .parents
            .iter()
            .chain(link.parents.iter().map(|(qn, bases)| (qn, bases)))
        {
            match parent_at.get(qn) {
                Some(&at) => all_parents[at].1 = bases.clone(),
                None => {
                    parent_at.insert(qn.clone(), all_parents.len());
                    all_parents.push((qn.clone(), bases.clone()));
                }
            }
        }
        View {
            index,
            root,
            project,
            imports,
            facts,
            checked_files,
            path_to_module,
            folder_modules,
            variants,
            sorted_names,
            other_labels,
            other_named,
            all_parents,
            parent_at,
            implementers,
            guessed: link.guessed.iter().cloned().collect(),
            variant_methods: link
                .variant_methods
                .iter()
                .map(|(type_qn, methods)| (type_qn.clone(), methods.iter().cloned().collect()))
                .collect(),
            declaration_variants: link.declaration_variants.iter().cloned().collect(),
            pair_builds: link.pair_builds.iter().cloned().collect(),
            shadows: link
                .shadows
                .iter()
                .map(|(scope, names)| (scope.clone(), names.iter().cloned().collect()))
                .collect(),
            decided: Mutex::new(HashMap::new()),
            free_functions: OnceLock::new(),
            protocol_impls: OnceLock::new(),
        }
    }

    /// Go's free functions by package and name, with their first results.
    pub fn free_functions(&self) -> &FreeFunctions {
        self.free_functions.get_or_init(|| free_functions(self))
    }

    /// The protocol each class implements by name.
    pub fn protocol_impls(&self) -> &HashMap<String, String> {
        self.protocol_impls.get_or_init(|| protocol_impls(self))
    }

    // The function registry.

    pub fn label(&self, qn: &str) -> Option<Label> {
        self.index
            .registry
            .label(qn)
            .or_else(|| self.other_labels.get(qn).copied())
    }

    pub fn contains(&self, qn: &str) -> bool {
        self.label(qn).is_some()
    }

    /// `variants`: a natural name's duplicates, itself first, or the name.
    pub fn variants(&self, qn: &str) -> Vec<String> {
        self.variants
            .get(qn)
            .cloned()
            .unwrap_or_else(|| vec![qn.to_owned()])
    }

    /// `find_ending_with`: the names whose last part is `name`, sorted; a
    /// dotted suffix matches whole trailing parts.
    pub fn ending_with(&self, suffix: &str) -> Vec<String> {
        if suffix.contains(DOT) {
            return self.with_prefix_and_suffix("", suffix);
        }
        let mut found: Vec<String> = self.named(suffix).cloned().collect();
        found.sort();
        found
    }

    /// The names found by `name` (`simple_name_lookup[name]`): every
    /// registered name and other language's whose last part is `name`,
    /// among others, unsorted.
    fn named(&self, name: &str) -> impl Iterator<Item = &String> {
        self.index
            .registry
            .named(name)
            .chain(self.other_named.get(name).into_iter().flatten())
    }

    /// `find_with_prefix`: the names at or under `prefix`, part by part.
    pub fn with_prefix(&self, prefix: &str) -> Vec<String> {
        if prefix.is_empty() {
            return self.sorted_names.clone();
        }
        let under = format!("{prefix}{DOT}");
        let start = self.sorted_names.partition_point(|qn| qn.as_str() < prefix);
        self.sorted_names[start..]
            .iter()
            .take_while(|qn| qn.starts_with(prefix))
            .filter(|qn| qn.as_str() == prefix || qn.starts_with(&under))
            .cloned()
            .collect()
    }

    /// `find_with_prefix_and_suffix`, sorted: a name ending with `.suffix`
    /// has the suffix's last part as its own, so only the names found by
    /// that part are read (`_find_with_prefix_and_suffix_indexed`), never
    /// the whole package.
    pub fn with_prefix_and_suffix(&self, prefix: &str, suffix: &str) -> Vec<String> {
        let tail = format!("{DOT}{suffix}");
        let under = format!("{prefix}{DOT}");
        let mut found: Vec<String> = self
            .named(last(suffix))
            .filter(|qn| {
                qn.ends_with(&tail)
                    && (prefix.is_empty() || qn.as_str() == prefix || qn.starts_with(&under))
            })
            .cloned()
            .collect();
        found.sort();
        found
    }

    /// `has_prefix`.
    pub fn has_prefix(&self, prefix: &str) -> bool {
        !self.with_prefix(prefix).is_empty()
    }

    // The definition processor's tables.

    /// A module's path from the root, when the run holds the module.
    pub fn module_path(&self, module_qn: &str) -> Option<&str> {
        self.index
            .modules
            .get(module_qn)
            .map(|module| module.path.as_str())
    }

    pub fn is_go_module(&self, module_qn: &str) -> bool {
        self.index
            .modules
            .get(module_qn)
            .is_some_and(|module| module.language == crate::engine::go::GO_LANGUAGE)
    }

    pub fn package(&self, module_qn: &str) -> Option<&str> {
        self.index.go.packages.get(module_qn).map(String::as_str)
    }

    pub fn imports_of(&self, module_qn: &str) -> Option<&HashMap<String, String>> {
        self.imports.get(module_qn)
    }

    pub fn parents(&self, qn: &str) -> Option<&Vec<String>> {
        self.parent_at.get(qn).map(|&at| &self.all_parents[at].1)
    }

    /// Every class with parents and its parents, in `class_inheritance`'s
    /// order.
    pub fn all_parents(&self) -> impl Iterator<Item = (&String, &Vec<String>)> {
        self.all_parents.iter().map(|(qn, bases)| (qn, bases))
    }

    pub fn location(&self, key: &(String, usize, usize)) -> Option<&Location> {
        self.index.go.locations.get(key)
    }

    pub fn method_spec(&self, qn: &str) -> Option<&MethodSpec> {
        self.index.go.methods.get(qn)
    }

    pub fn chain_return(&self, qn: &str) -> Option<&str> {
        self.index.go.chain_returns.get(qn).map(String::as_str)
    }

    pub fn first_result(&self, qn: &str) -> Option<&str> {
        self.index.go.return_types.get(qn).map(String::as_str)
    }

    pub fn field_types(&self, class_qn: &str) -> Option<&BTreeMap<String, String>> {
        self.index.go.field_types.get(class_qn)
    }

    /// The modules in a module's folder, the module's own included
    /// (`_package_modules`).
    pub fn folder_modules(&self, module_qn: &str) -> &[String] {
        self.module_path(module_qn)
            .and_then(|path| self.folder_modules.get(folder(path)))
            .map_or(&[], Vec::as_slice)
    }

    /// The language of the file that holds `qn` or the module above it
    /// (`_module_language`): Go for a Go module, another for any other,
    /// None for none.
    pub fn module_is_go(&self, qn: &str) -> Option<bool> {
        let mut probe = qn;
        loop {
            if let Some(module) = self.index.modules.get(probe) {
                return Some(module.language == crate::engine::go::GO_LANGUAGE);
            }
            if !probe.contains(DOT) {
                return None;
            }
            probe = container_of(probe);
        }
    }

    /// `_definition_language(qn, module_qn) == GO`.
    pub fn defined_in_go(&self, module_qn: &str) -> bool {
        match self.index.modules.get(module_qn) {
            Some(module) => module.language == crate::engine::go::GO_LANGUAGE,
            None => self.module_is_go(module_qn) == Some(true),
        }
    }

    // The build constraints (`GoBuilds`).

    pub fn constraint(&self, rel_path: &str) -> Expr {
        if rel_path.is_empty() {
            return Expr::always();
        }
        match self.index.go.builds.get(rel_path) {
            Some(constraint) => constraint.clone(),
            None => file_constraint(self.root, rel_path),
        }
    }

    fn decide(&self, rel_paths: &[&str]) -> Option<bool> {
        let key: BTreeSet<Expr> = rel_paths.iter().map(|path| self.constraint(path)).collect();
        if let Some(&decided) = self
            .decided
            .lock()
            .ok()
            .as_ref()
            .and_then(|held| held.get(&key))
        {
            return decided;
        }
        let decided = decide(key.iter().cloned());
        if let Ok(mut held) = self.decided.lock() {
            held.insert(key, decided);
        }
        decided
    }

    pub fn together(&self, rel_paths: &[&str]) -> bool {
        self.decide(rel_paths) == Some(true)
    }

    pub fn apart(&self, rel_paths: &[&str]) -> bool {
        self.decide(rel_paths) == Some(false)
    }

    pub fn covered(&self, rel_path: &str, others: &[&str]) -> bool {
        holds_wherever(
            self.constraint(rel_path),
            any_of(others.iter().map(|path| self.constraint(path))),
        )
    }

    pub fn everywhere(&self, rel_path: &str, needed: &[&str]) -> bool {
        holds_wherever(
            self.constraint(rel_path),
            all_of(needed.iter().map(|path| self.constraint(path))),
        )
    }

    // The resolver's Go helpers.

    /// `go_caller_rel`.
    pub fn caller_rel(&self, module_qn: &str) -> String {
        self.module_path(module_qn).unwrap_or_default().to_owned()
    }

    /// `_go_declaring_path`: the file of the module above a declaration.
    pub fn declaring_path(&self, qn: &str) -> Option<&str> {
        self.module_path(container_of_or_empty(qn))
    }

    /// `go_declaring_rel`.
    pub fn declaring_rel(&self, qn: &str) -> String {
        if let Some(spec) = self.method_spec(qn) {
            return spec.file.clone();
        }
        self.declaring_path(qn).unwrap_or_default().to_owned()
    }

    /// `go_declaration_is_visible`.
    pub fn declaration_visible(&self, qn: &str, module_qn: &str) -> bool {
        let Some(declaring) = self.declaring_path(qn) else {
            return true;
        };
        let declaring_qn = container_of_or_empty(qn);
        let requester = self.module_path(module_qn);
        let requester_is_test = requester.is_some_and(is_test_file);
        let own_package = match requester {
            Some(requester) => folder(declaring) == folder(requester),
            None => container_of_or_empty(declaring_qn) == container_of_or_empty(module_qn),
        };
        if is_test_file(declaring) && !(requester_is_test && own_package) {
            return false;
        }
        if !own_package {
            return true;
        }
        match (self.package(module_qn), self.package(declaring_qn)) {
            (Some(requester), Some(declaring)) => requester == declaring,
            _ => true,
        }
    }

    /// `in_package(go_methods[qn], go_builtin_shadows)`: a method's
    /// signature with the predeclared names its package declares.
    pub fn link_signature(&self, qn: &str) -> Option<LinkSignature> {
        let spec = self.method_spec(qn)?;
        let mut shadowed: BTreeSet<String> = BTreeSet::new();
        let scope = if is_test_file(&spec.file) {
            format!("{}{TEST_SCOPE_SUFFIX}", spec.package)
        } else {
            spec.package.clone()
        };
        for key in [&spec.package, &scope] {
            if let Some(names) = self.shadows.get(key) {
                shadowed.extend(names.iter().cloned());
            }
        }
        Some(LinkSignature {
            params: spec.signature.params.clone(),
            results: Some(spec.signature.results.clone()),
            shadowed,
        })
    }
}

/// The line and column a `@line` or `@line_col` marker names, a plain
/// line before its column-suffixed twins.
type MarkerPosition = (usize, Option<usize>);

/// `marker_position`.
fn marker_position(marker: &str) -> MarkerPosition {
    let digits = marker.trim_start_matches(DUP_MARKER);
    let (line, column) = match digits.split_once('_') {
        Some((line, column)) => (line, column.parse().ok()),
        None => (digits, None),
    };
    (line.parse().unwrap_or_default(), column)
}

/// `qn.rpartition(".")[0]`: "" for a name without a dot.
pub(crate) fn container_of_or_empty(qn: &str) -> &str {
    qn.rfind(DOT).map_or("", |at| &qn[..at])
}

/// A path's folder, "" for the root's files.
pub(crate) fn folder(rel_path: &str) -> &str {
    rel_path
        .rfind(PATH_SEPARATOR)
        .map_or("", |at| &rel_path[..at])
}

/// A path's file stem, as `Path.stem` gives it.
pub(crate) fn file_stem(rel_path: &str) -> &str {
    stem(rel_path)
}

/// The part after the last dot.
pub(crate) fn last(qn: &str) -> &str {
    last_part(qn)
}

/// `natural_qn`: a qualified name without its duplicate marker.
pub(crate) fn natural(qn: &str) -> &str {
    let tail_start = qn.rfind(DOT).map_or(0, |at| at + 1);
    match qn[tail_start..].find(DUP_MARKER) {
        Some(at) => &qn[..tail_start + at],
        None => qn,
    }
}

/// Python's `str.isidentifier`, closely enough for names a call spells.
pub(crate) fn is_identifier(text: &str) -> bool {
    let mut chars = text.chars();
    match chars.next() {
        Some(first) if first == '_' || first.is_alphabetic() => {}
        _ => return false,
    }
    chars.all(|ch| ch == '_' || ch.is_alphanumeric())
}
