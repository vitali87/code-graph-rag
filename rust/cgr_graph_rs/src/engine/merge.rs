//! The merge (docs/reports/PHASE2_FRAME.md, section 10): each file a
//! language engine reads hands the frame a summary, and the frame folds the
//! summaries into the project's index. The fold takes them in walk order,
//! each file's place in the run's file plan, whatever order they arrive in,
//! and never in sorted path order: Python registers files in walk order,
//! and the order decides which of two files claims a module's name (#1569).
//!
//! Phase 2 fills one section, the module names: which file claims each
//! module's bare name and which keep their extension, a copy of the
//! definition processor's (`base_module_qn` and `_disambiguate_module_qn`
//! in `codebase_rag/parsers/definition_processor.py`), rule for rule:
//!
//! - **From the path**: the project's name, the file's folders and its stem
//!   with the module extension removed, a compound one (`.d.ts`) whole,
//!   joined by dots. A package's `__init__.py` and `__init__.pyi`, and a
//!   Rust `mod.rs`, take their folder's name.
//! - **A script**, a file without an extension, is `script` below its name,
//!   so `tool` leaves `proj.tool` to `tool.py`.
//! - **A notebook** keeps its extension (`proj.analysis.ipynb`, #2480).
//! - **A same-stem file of another language family on disk** makes both
//!   keep their extensions (#2586).
//! - **Otherwise a declaration** (`.d.ts`) **beside its implementation**
//!   keeps its declaration extension, so the implementation takes the bare
//!   name (#1720).
//! - **Otherwise the first file in walk order claims the name**, and a later
//!   one gets its last suffix appended (#1569), over whatever holds that
//!   name in turn, as Python's map is written.
//!
//! "On disk" is Python's question, asked the same way: a sibling counts
//! when the folder's listing holds its exact name, it is a regular file and
//! no link, and the ignore rules would not skip it
//! (`IgnoreRules::should_skip_rel_path`, the walk's own predicate). It is
//! not asked of the file plan: an implementation is found by name, so on a
//! file system that ignores case `Foo.ts` finds `foo.ts`, as Python's
//! `is_file` does, and a single-file run, whose plan holds one file, still
//! sees its siblings.
//!
//! The language tables (each extension's language, the families, the
//! module extensions, the names a folder's file takes) are the language
//! specs' and `codebase_rag/constants`', passed in as `NamingRules`, not
//! copied here.
//!
//! The folders are listed and each file's candidate name derived on the
//! engine's pool; only the claims are folded in order, so the result is the
//! same on any number of threads.
//!
//! From phase 3 a language fills the other sections (Go first,
//! docs/reports/PHASE3_GO.md, section 3): each file's definitions are
//! registered in walk order under the module the claims named, in
//! `registry` (`register_unique_qn`'s rules), with each class's parents and
//! each module's imports, where each type is defined (what a type checker's
//! facts are joined against), and a Go file's own tables (`go::index`). A
//! file's definitions are registered before the next file's, as pass 2
//! registers them, and the registration order decides which of two
//! duplicates takes the plain name.

use std::collections::{BTreeMap, BTreeSet, HashMap, HashSet};
use std::ffi::OsString;
use std::fs;
use std::path::{Path, PathBuf};

use super::go::extract::GoFile;
use super::go::index::GoIndex;
use super::ignore::{IgnoreRules, PatternError};
use super::lstat::{lstat_kind, Kind};
use super::state::resolve;
use super::structure::suffix;
use super::Engine;

pub mod registry;
#[cfg(test)]
mod tests;

pub use registry::{Held, Label, Registered, Registry};

/// Between a qualified name's parts (`cs.SEPARATOR_DOT`), and before an
/// extension.
const DOT: char = '.';
/// The last part of a script's name (`cs.SCRIPT_MODULE_SEGMENT`).
const SCRIPT_SEGMENT: &str = "script";
/// Between the parts of a path from the root.
const SLASH: &str = "/";

/// A definition a file declares, before the fold names its module: its
/// name, what it is declared in (an earlier definition of the file, by its
/// place in the list, or else the module) and the scope names between that
/// and it, its label and where it starts (line from 1, byte column from 0).
/// `per_file` marks one whose natural name another file may declare again
/// (`register_unique_qn`'s `origin`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Definition {
    pub name: String,
    pub scope: Vec<String>,
    pub label: Label,
    pub line: usize,
    pub column: usize,
    pub container: Option<usize>,
    pub per_file: bool,
}

/// A class's parents, in declaration order, by the class's place in the
/// file's definitions. `append` marks a TypeScript class or interface that
/// shares its name with the other (issue #2520): its parents add to what
/// the name already held, where any other declaration's replace them.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Parents {
    pub definition: usize,
    pub parents: Vec<String>,
    pub append: bool,
}

/// A type a file defines, by its place in the file's definitions, and the
/// line (from 1) and byte column (from 0) a type checker's facts name it
/// at.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TypeLocation {
    pub definition: usize,
    pub line: usize,
    pub column: usize,
}

/// Where a type is defined: its file's path from the root, the line and
/// the column.
pub type Position = (String, usize, usize);

/// One import binding: the local name and the name it binds.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Import {
    pub local: String,
    pub target: String,
}

/// What a language engine hands the frame for one file it read.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct FileSummary {
    /// The file's place in the run's file plan, the order the fold takes.
    pub walk_index: usize,
    /// Its path from the root, `/` between parts, as the plan names it.
    pub path: String,
    /// The language it was read as (`cs.SupportedLanguage`'s value); its
    /// family is the naming rules'.
    pub language: String,
    /// The function registry's entries: each function, method and class
    /// the file defines, in the order pass 2 registers them. The first
    /// registration takes the plain name, later ones `@line`, then
    /// `@line_col`, across files with an `_10000·k` slot; the label is
    /// last-wins. (TypeScript's type-and-value twins register through
    /// `Registry::register_js_ts`, in JS/TS's own fold, `js_ts::fold`.)
    pub definitions: Vec<Definition>,
    /// Each class's parents, in declaration order: the last assignment
    /// wins, but for a TypeScript class and interface of one name, whose
    /// parents append (`Parents::append`).
    pub parents: Vec<Parents>,
    /// The file's imports, by local name: last-wins per module and local
    /// name. The Scala and Rust cross-file passes are their languages' own.
    pub imports: Vec<Import>,
    /// Where each type is defined, which the type checker's facts are
    /// joined against: the first claim per file, line and column holds.
    pub type_locations: Vec<TypeLocation>,
    /// A Go file's own facts, folded into Go's tables.
    pub go: Option<GoFile>,
}

impl FileSummary {
    /// A summary of the file at `path`, `walk_index` in the plan, read as
    /// `language`, declaring nothing.
    pub fn new(walk_index: usize, path: String, language: String) -> FileSummary {
        FileSummary {
            walk_index,
            path,
            language,
            definitions: Vec::new(),
            parents: Vec::new(),
            imports: Vec::new(),
            type_locations: Vec::new(),
            go: None,
        }
    }
}

/// A module the index holds: the file that claimed its name, and the
/// language that file was read as.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Module {
    pub path: String,
    pub language: String,
}

/// The project's index, folded from its files' summaries: the modules by
/// qualified name (`module_qn_to_file_path`), the definitions registered
/// (`function_registry` and `simple_name_lookup`), each class's parents
/// (`class_inheritance`), the classes that implement each interface
/// (`interface_implementers`), each module's imports (`import_mapping`), each
/// type's qualified name and label by where it is defined
/// (`go_type_locations`), and Go's own tables; each its summaries' section
/// folded by the rule its field there names.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct ProjectIndex {
    pub modules: BTreeMap<String, Module>,
    pub registry: Registry,
    pub parents: BTreeMap<String, Vec<String>>,
    pub implementers: HashMap<String, BTreeSet<String>>,
    pub imports: BTreeMap<String, Vec<(String, String)>>,
    pub type_locations: BTreeMap<Position, (String, Label)>,
    pub go: GoIndex,
}

impl ProjectIndex {
    /// Register `summary`'s definitions, parents and imports under
    /// `module_qn`, in its order, and fold its Go facts.
    fn fold(&mut self, module_qn: &str, summary: FileSummary) {
        let mut names: Vec<String> = Vec::with_capacity(summary.definitions.len());
        let mut naturals: Vec<String> = Vec::with_capacity(summary.definitions.len());
        let mut labels: Vec<Label> = Vec::with_capacity(summary.definitions.len());
        let mut positions: Vec<(usize, usize)> = Vec::with_capacity(summary.definitions.len());
        for definition in summary.definitions {
            labels.push(definition.label);
            positions.push((definition.line, definition.column));
            let container = definition
                .container
                .and_then(|at| names.get(at))
                .map_or(module_qn, String::as_str);
            let mut natural = container.to_owned();
            for part in definition.scope.iter().chain([&definition.name]) {
                natural.push(DOT);
                natural.push_str(part);
            }
            let origin = definition.per_file.then_some(summary.path.as_str());
            let qn = self.registry.register(
                natural.clone(),
                definition.name,
                definition.label,
                (definition.line, definition.column),
                origin,
            );
            names.push(qn);
            naturals.push(natural);
        }
        for parents in summary.parents {
            if let Some(class_qn) = names.get(parents.definition) {
                let held = self.parents.entry(class_qn.clone()).or_default();
                if !parents.append {
                    held.clear();
                }
                held.extend(parents.parents);
            }
        }
        for location in summary.type_locations {
            if let Some(type_qn) = names.get(location.definition) {
                self.type_locations
                    .entry((summary.path.clone(), location.line, location.column))
                    .or_insert_with(|| (type_qn.clone(), labels[location.definition]));
            }
        }
        // Every module read gets its map, empty or not: a parse resets it.
        let imports = self.imports.entry(module_qn.to_owned()).or_default();
        imports.clear();
        for import in summary.imports {
            match imports.iter_mut().find(|(local, _)| *local == import.local) {
                Some(held) => held.1 = import.target,
                None => imports.push((import.local, import.target)),
            }
        }
        if let Some(go) = summary.go {
            self.go.fold(
                module_qn,
                &summary.path,
                (&names, &naturals, &positions),
                go,
            );
        }
    }
}

/// The language tables a module's name is derived by, as Python passes
/// them in.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct NamingRules {
    /// Each extension's language (`get_language_for_extension`).
    languages: HashMap<String, String>,
    /// The extensions a module's stem drops whole, longest first
    /// (`JS_TS_MODULE_EXTENSIONS`).
    module_extensions: Vec<String>,
    /// Those of them that mark a declaration (`.d.ts`), in that order.
    declaration_extensions: Vec<String>,
    /// The rest: the implementations a declaration yields to.
    implementation_extensions: Vec<String>,
    /// The files that take their folder's name (`__init__.py`,
    /// `__init__.pyi`, `mod.rs`).
    package_files: HashSet<String>,
    /// A notebook's suffix (`.ipynb`).
    notebook_suffix: String,
    /// For each language, every extension a same-stem module of another
    /// family can carry, compound ones included, sorted.
    other_family_extensions: HashMap<String, Vec<String>>,
}

impl NamingRules {
    /// The rules from the tables: each `(extension, language)`, the
    /// families (a language in none is a family of its own), the module
    /// extensions, the prefix that marks a declaration among them, the
    /// files named after their folder, and a notebook's suffix.
    pub fn new(
        languages: Vec<(String, String)>,
        families: &[Vec<String>],
        module_extensions: Vec<String>,
        declaration_prefix: &str,
        package_files: Vec<String>,
        notebook_suffix: String,
    ) -> NamingRules {
        let languages: HashMap<String, String> = languages.into_iter().collect();
        let mut module_extensions = module_extensions;
        // Stable, as `sorted(key=len, reverse=True)` is: two extensions of
        // one length never both end a name, so their order is moot anyway.
        module_extensions.sort_by_key(|ext| std::cmp::Reverse(ext.len()));
        let (declaration_extensions, implementation_extensions) = module_extensions
            .iter()
            .cloned()
            .partition(|ext| ext.starts_with(declaration_prefix));
        let other_family_extensions =
            other_family_extensions(&languages, &module_extensions, families);
        NamingRules {
            languages,
            module_extensions,
            declaration_extensions,
            implementation_extensions,
            package_files: package_files.into_iter().collect(),
            notebook_suffix,
            other_family_extensions,
        }
    }

    /// `module_stem(name)`: the name less its module extension, a compound
    /// one whole, or else less its suffix.
    fn module_stem<'a>(&self, name: &'a str, dot_suffix: bool) -> &'a str {
        for ext in &self.module_extensions {
            if name.len() > ext.len() && name.ends_with(ext.as_str()) {
                return &name[..name.len() - ext.len()];
            }
        }
        &name[..name.len() - suffix(name, dot_suffix).len()]
    }

    /// `declaration_extension(name)`.
    fn declaration_extension<'a>(&'a self, name: &str) -> Option<&'a str> {
        self.declaration_extensions
            .iter()
            .find(|ext| name.len() > ext.len() && name.ends_with(ext.as_str()))
            .map(String::as_str)
    }

    /// `base_module_qn`: the project, the folders and the stem, by dots.
    fn base_name(&self, project_name: &str, file: &FilePath<'_>, dot_suffix: bool) -> String {
        let mut qn = project_name.to_owned();
        let stem = if self.package_files.contains(file.name) {
            None
        } else {
            Some(self.module_stem(file.name, dot_suffix))
        };
        for part in file.folders.iter().copied().chain(stem) {
            qn.push(DOT);
            qn.push_str(part);
        }
        // A script without an extension leaves the bare name to `tool.py`.
        if stem.is_some() && suffix(file.name, dot_suffix).is_empty() {
            qn.push(DOT);
            qn.push_str(SCRIPT_SEGMENT);
        }
        qn
    }

    /// `own_extension_module_qn`: `qn` with the name's module extension,
    /// its leading dots gone, as its last part.
    fn own_extension(&self, qn: &str, name: &str, dot_suffix: bool) -> String {
        let extension = &name[self.module_stem(name, dot_suffix).len()..];
        format!("{qn}{DOT}{}", extension.trim_start_matches(DOT))
    }
}

/// For each language of the table, the extensions of every other family:
/// `_OTHER_FAMILY_EXTENSIONS`, each extension's language read off its last
/// suffix (`.d.ts` is TypeScript's).
fn other_family_extensions(
    languages: &HashMap<String, String>,
    module_extensions: &[String],
    families: &[Vec<String>],
) -> HashMap<String, Vec<String>> {
    let extensions: BTreeSet<&str> = languages
        .keys()
        .chain(module_extensions)
        .map(String::as_str)
        .collect();
    let last_suffix_language = |ext: &str| {
        let last = ext.rfind(DOT).map_or(ext, |i| &ext[i..]);
        languages.get(last)
    };
    let mut found = HashMap::new();
    for language in languages.values() {
        if found.contains_key(language) {
            continue;
        }
        let family = families
            .iter()
            .find(|family| family.contains(language))
            .map_or_else(|| vec![language.clone()], Clone::clone);
        let others = extensions
            .iter()
            .filter(|ext| last_suffix_language(ext).is_some_and(|other| !family.contains(other)))
            .map(|ext| (*ext).to_owned())
            .collect();
        found.insert(language.clone(), others);
    }
    found
}

/// A file's path from the root, split: its folders and its name.
struct FilePath<'a> {
    folders: Vec<&'a str>,
    name: &'a str,
}

impl<'a> FilePath<'a> {
    fn new(path: &'a str) -> FilePath<'a> {
        let mut folders: Vec<&str> = path.split(SLASH).collect();
        let name = folders.pop().unwrap_or_default();
        FilePath { folders, name }
    }

    /// The folder's path from the root, empty for the root.
    fn folder(&self) -> String {
        self.folders.join(SLASH)
    }

    /// A file of `name` in the same folder, its path from the root.
    fn sibling(&self, name: &str) -> String {
        if self.folders.is_empty() {
            name.to_owned()
        } else {
            format!("{}{SLASH}{name}", self.folder())
        }
    }
}

/// What a run's module names are derived under: the repository's root as
/// the run names it, the project, the ignore rules, the language tables,
/// and whether the running Python gives a name ending in a dot a suffix
/// (`PurePath("a.").suffix`, `.` from 3.14 on).
pub struct NamingInputs<'a> {
    pub root: &'a Path,
    pub project_name: &'a str,
    pub rules: &'a IgnoreRules,
    pub naming: &'a NamingRules,
    pub dot_suffix: bool,
}

impl NamingInputs<'_> {
    /// `get_language_for_extension` for the file at `path`'s suffix.
    pub fn language_of(&self, path: &str) -> Option<&str> {
        let extension = suffix(FilePath::new(path).name, self.dot_suffix);
        self.naming.languages.get(extension).map(String::as_str)
    }

    /// Whether the file at `path` is a notebook (`is_notebook_path`).
    pub fn is_notebook(&self, path: &str) -> bool {
        suffix(FilePath::new(path).name, self.dot_suffix) == self.naming.notebook_suffix
    }

    /// The bare name of the stem the file at `path` shares with another
    /// language's, when its module `qn` keeps its extension, and whether the
    /// file is a declaration (`stem_sibling_modules`).
    pub fn own_extension_base(&self, qn: &str, path: &str) -> Option<(String, bool)> {
        self.language_of(path)?;
        let file = FilePath::new(path);
        let extension = &file.name[self.naming.module_stem(file.name, self.dot_suffix).len()..];
        // Most modules carry no extension: no name is made for them.
        if !qn.ends_with(extension) {
            return None;
        }
        let base = self
            .naming
            .base_name(self.project_name, &file, self.dot_suffix);
        let own = self.naming.own_extension(&base, file.name, self.dot_suffix);
        let declaration = self.naming.declaration_extension(file.name).is_some();
        (qn == own).then_some((base, declaration))
    }
}

/// The names a folder's listing holds, or none when it cannot be listed.
type Listing = Option<HashSet<OsString>>;

impl Engine {
    /// The project's index folded from `summaries`, in walk order whatever
    /// order they come in; an error where Python raises on a pattern
    /// pathspec refuses.
    pub fn merge(
        &self,
        summaries: Vec<FileSummary>,
        inputs: &NamingInputs<'_>,
    ) -> Result<ProjectIndex, PatternError> {
        self.merge_into(ProjectIndex::default(), summaries, inputs)
    }

    /// `merge`, folding into `index` (one whose registry holds other
    /// languages' names, `Registry::hold`).
    pub fn merge_into(
        &self,
        mut index: ProjectIndex,
        mut summaries: Vec<FileSummary>,
        inputs: &NamingInputs<'_>,
    ) -> Result<ProjectIndex, PatternError> {
        summaries.sort_by_key(|summary| summary.walk_index);
        let paths: Vec<FilePath<'_>> = summaries
            .iter()
            .map(|summary| FilePath::new(&summary.path))
            .collect();
        // Each folder listed once, as Python's listing is cached.
        let mut folders: Vec<String> = Vec::new();
        let mut slots: HashMap<String, usize> = HashMap::new();
        let folder_of: Vec<usize> = paths
            .iter()
            .map(|path| {
                *slots.entry(path.folder()).or_insert_with_key(|folder| {
                    folders.push(folder.clone());
                    folders.len() - 1
                })
            })
            .collect();
        let listings = self.map_ordered(&folders, |folder| listing(&inputs.root.join(folder)));
        let resolved_root = resolve(inputs.root);
        let namer = Namer {
            inputs,
            resolved_root: &resolved_root,
        };
        let indices: Vec<usize> = (0..paths.len()).collect();
        let candidates = self.map_ordered(&indices, |&i| {
            namer.candidate(&paths[i], &listings[folder_of[i]])
        });
        for (summary, candidate) in summaries.into_iter().zip(candidates) {
            let mut qn = candidate?;
            // A name told apart by the file's extension may be taken as well
            // (`disambiguate_module_qn`).
            while let Some(claimed) = index.modules.get(&qn) {
                if claimed.path == summary.path {
                    break;
                }
                let name = FilePath::new(&summary.path).name;
                let last = match suffix(name, inputs.dot_suffix).trim_start_matches(DOT) {
                    "" => SCRIPT_SEGMENT,
                    own => own,
                };
                qn = format!("{qn}{DOT}{last}");
            }
            index.modules.insert(
                qn.clone(),
                Module {
                    path: summary.path.clone(),
                    language: summary.language.clone(),
                },
            );
            if summary.go.is_some() || !summary.definitions.is_empty() {
                index.fold(&qn, summary);
            }
        }
        Ok(index)
    }
}

/// `os.listdir`'s names, or none when the folder cannot be listed whole.
fn listing(folder: &Path) -> Listing {
    fs::read_dir(folder)
        .ok()?
        .map(|entry| entry.ok().map(|entry| entry.file_name()))
        .collect()
}

/// A file's name before the walk-order claim, derived on the pool.
struct Namer<'a> {
    inputs: &'a NamingInputs<'a>,
    resolved_root: &'a Path,
}

impl Namer<'_> {
    /// The name the file asks for: its path's, then the notebook, sibling
    /// and declaration rules, in `_disambiguate_module_qn`'s order.
    fn candidate(&self, file: &FilePath<'_>, listing: &Listing) -> Result<String, PatternError> {
        let naming = self.inputs.naming;
        let dot_suffix = self.inputs.dot_suffix;
        let mut qn = naming.base_name(self.inputs.project_name, file, dot_suffix);
        // A script claimed by its shebang has no grammar suffix to strip.
        // Keep an unknown suffix as part of the name, just as Python does.
        let extension = suffix(file.name, dot_suffix);
        if extension == naming.notebook_suffix
            || (!extension.is_empty() && !naming.languages.contains_key(extension))
        {
            qn = naming.own_extension(&qn, file.name, dot_suffix);
        }
        if self.has_other_language_sibling(file, listing)? {
            qn = naming.own_extension(&qn, file.name, dot_suffix);
        } else if let Some(declaration) = naming.declaration_extension(file.name) {
            if self.has_implementation_sibling(file)? {
                qn = format!("{qn}{DOT}{}", declaration.trim_start_matches(DOT));
            }
        }
        Ok(qn)
    }

    /// `has_other_language_sibling`: whether the listing holds a same-stem
    /// module of another family the walk would index.
    fn has_other_language_sibling(
        &self,
        file: &FilePath<'_>,
        listing: &Listing,
    ) -> Result<bool, PatternError> {
        let naming = self.inputs.naming;
        let dot_suffix = self.inputs.dot_suffix;
        let Some(language) = naming.languages.get(suffix(file.name, dot_suffix)) else {
            return Ok(false);
        };
        if naming.package_files.contains(file.name) {
            return Ok(false);
        }
        let Some(names) = listing else {
            return Ok(false);
        };
        let stem = naming.module_stem(file.name, dot_suffix);
        let others = naming.other_family_extensions.get(language);
        for ext in others.into_iter().flatten() {
            let name = format!("{stem}{ext}");
            // `x.d` and `.ts` make `x.d.ts`, the declaration of `x`.
            if !names.contains(&OsString::from(&name))
                || naming.package_files.contains(&name)
                || naming.module_stem(&name, dot_suffix) != stem
            {
                continue;
            }
            if self.indexed(&file.sibling(&name))? {
                return Ok(true);
            }
        }
        Ok(false)
    }

    /// `has_implementation_sibling`: whether a same-stem implementation of
    /// a declaration is a file the walk would index.
    fn has_implementation_sibling(&self, file: &FilePath<'_>) -> Result<bool, PatternError> {
        let naming = self.inputs.naming;
        let stem = naming.module_stem(file.name, self.inputs.dot_suffix);
        for ext in &naming.implementation_extensions {
            if self.indexed(&file.sibling(&format!("{stem}{ext}")))? {
                return Ok(true);
            }
        }
        Ok(false)
    }

    /// Whether the file at `rel_path` is a regular file, no link, that
    /// `should_skip_path(..., is_file=True)` keeps: one that resolves
    /// outside the root is skipped.
    fn indexed(&self, rel_path: &str) -> Result<bool, PatternError> {
        let path: PathBuf = self.inputs.root.join(rel_path);
        let is_file = fs::metadata(&path).is_ok_and(|metadata| metadata.is_file());
        let is_link = lstat_kind(&path) == Some(Kind::Link);
        if !is_file || is_link || !resolve(&path).starts_with(self.resolved_root) {
            return Ok(false);
        }
        Ok(!self.inputs.rules.should_skip_rel_path(rel_path, true)?)
    }
}
