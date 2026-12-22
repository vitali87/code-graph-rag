//! JS/TS module resolution on the engine (docs/reports/PHASE4_JSTS.md,
//! section 4): what each specifier a JS/TS file imports names, as Python's
//! import processor resolves it (`_resolve_js_import_target` and the
//! helpers beside it in `codebase_rag/parsers/import_processor.py`), read
//! from the project's own manifests and tsconfigs on every run.
//!
//! - **A relative specifier** (`./x`, `../x`, any starting with `.`) is
//!   applied to the importing file's folder, its JS/TS extension dropped.
//!   Written without one it names the file `x` with a module extension, else
//!   the folder's `index` one (`_js_directory_index_qn`); written with one
//!   it names the file alone, and a folder holding only an `index` marks the
//!   module missing (`_js_missing_file_modules`). One inside the project
//!   naming nothing on disk is unresolved (`_note_unresolved_js_specifier`).
//! - **A bare specifier** is tried as a tsconfig `paths` alias, the longest
//!   prefix first, the first whose target is on disk winning
//!   (`_ts_alias_module_qn`); then under the `baseUrl` of the config that
//!   governs the importer's folder (`_js_base_url_module_qn`); then as a
//!   workspace package, its `exports` read with the importer's
//!   `customConditions` (`workspace`); else it is external, its name its
//!   specifier, a package unless its scheme is one of no known registry.
//! - **On disk** (`_js_module_rel_on_disk`): a file with a module extension,
//!   in `JS_TS_MODULE_EXTENSIONS`' order, else a folder holding an `index`
//!   one; a path holding a lone surrogate names none.
//!
//! The tsconfig rules (`tsconfig`) and the packages (`workspace`) are read
//! once when the resolver is made; every file they read is recorded with
//! the md5 of its bytes (`files`), and the project index hand-off's
//! `js_package` and `js_tsconfig` lines are written from them
//! (`index_lines`).

pub mod files;
pub mod jsonc;
pub mod paths;
#[cfg(test)]
mod tests;
pub mod tsconfig;
pub mod value;
pub mod workspace;

use std::collections::{BTreeSet, HashMap, HashSet};
use std::path::Path;

use files::Files;
use paths::{holds_surrogate, length, normpath, CURRENT, PARENT, SLASH};
use tsconfig::{Alias, Rules};
use workspace::{Package, Selecting};

use super::fold::Read;
use super::imports::{Request, Step, Target};
use crate::engine::Engine;

/// `cs.JS_TS_MODULE_EXTENSIONS`: what a module's file ends with, in the
/// order a path is tried with them, a declaration file's before the rest.
pub const MODULE_EXTENSIONS: [&str; 11] = [
    ".d.mts", ".d.cts", ".d.ts", ".tsx", ".mts", ".cts", ".ts", ".jsx", ".mjs", ".cjs", ".js",
];
/// `cs.JS_TS_ALL_EXTENSIONS`: what a relative specifier is written with
/// and resolution drops, in the order it is tried.
pub const ALL_EXTENSIONS: [&str; 8] =
    [".js", ".jsx", ".mjs", ".cjs", ".ts", ".mts", ".cts", ".tsx"];
/// `cs.JS_EXTERNAL_IMPORT_SCHEMES`: the schemes naming code outside the
/// project.
pub const EXTERNAL_SCHEMES: [&str; 9] = [
    "blob", "bun", "data", "file", "http", "https", "jsr", "node", "npm",
];
/// `cs.JS_INDEX_STEM`: a folder's entry file.
pub const INDEX_STEM: &str = "index";
/// Between a qualified name's parts (`cs.SEPARATOR_DOT`).
const DOT: char = '.';
/// What ends a specifier's scheme.
const SCHEME_END: char = ':';

/// Python's constants the resolver holds a copy of, each `(name in
/// codebase_rag/constants, its values)`, a set's sorted, which a test holds
/// to Python's.
pub fn names() -> Vec<(&'static str, Vec<&'static str>)> {
    vec![
        ("JS_TS_MODULE_EXTENSIONS", MODULE_EXTENSIONS.to_vec()),
        ("JS_TS_ALL_EXTENSIONS", ALL_EXTENSIONS.to_vec()),
        ("JS_EXTERNAL_IMPORT_SCHEMES", EXTERNAL_SCHEMES.to_vec()),
        ("JS_INDEX_STEM", vec![INDEX_STEM]),
        ("TSCONFIG_FILENAMES", tsconfig::TSCONFIG_FILENAMES.to_vec()),
        ("TS_ALIAS_SKIP_DIRS", tsconfig::TS_ALIAS_SKIP_DIRS.to_vec()),
        (
            "TS_COMPILER_OPTIONS_KEY",
            vec![tsconfig::TS_COMPILER_OPTIONS_KEY],
        ),
        ("TS_PATHS_KEY", vec![tsconfig::TS_PATHS_KEY]),
        ("TS_BASE_URL_KEY", vec![tsconfig::TS_BASE_URL_KEY]),
        ("TS_EXTENDS_KEY", vec![tsconfig::TS_EXTENDS_KEY]),
        (
            "TS_CUSTOM_CONDITIONS_KEY",
            vec![tsconfig::TS_CUSTOM_CONDITIONS_KEY],
        ),
        ("TSCONFIG_EXTENSION", vec![tsconfig::TSCONFIG_EXTENSION]),
        (
            "DEP_FILE_PACKAGE_JSON",
            vec![workspace::DEP_FILE_PACKAGE_JSON],
        ),
        ("JS_PACKAGE_NAME_KEY", vec![workspace::JS_PACKAGE_NAME_KEY]),
        (
            "JS_PACKAGE_EXPORTS_KEY",
            vec![workspace::JS_PACKAGE_EXPORTS_KEY],
        ),
        (
            "JS_PACKAGE_ENTRY_KEYS",
            workspace::JS_PACKAGE_ENTRY_KEYS.to_vec(),
        ),
        (
            "JS_EXPORT_CONDITIONS",
            workspace::JS_EXPORT_CONDITIONS.to_vec(),
        ),
        (
            "JS_REQUIRE_CONDITIONS",
            workspace::JS_REQUIRE_CONDITIONS.to_vec(),
        ),
        (
            "JS_BUILD_OUTPUT_DIRS",
            workspace::JS_BUILD_OUTPUT_DIRS.to_vec(),
        ),
        ("JS_SOURCE_DIR", vec![workspace::JS_SOURCE_DIR]),
    ]
}

/// What a specifier resolves to, and whether, written with an extension,
/// it names a folder that holds only an `index` (`_js_missing_file_modules`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Resolved {
    pub target: Target,
    pub missing: bool,
}

/// The project's module resolution, its rules read from under the root.
pub struct Resolver {
    files: Files,
    project_name: String,
    tsconfigs: Vec<Rules>,
    aliases: Vec<Alias>,
    /// Each governing config's folder and `baseUrl`, the deepest first.
    base_urls: Vec<(String, Option<String>)>,
    /// Each governing config's folder and `customConditions`, the deepest
    /// first.
    conditions: Vec<(String, BTreeSet<String>)>,
    packages: Vec<Package>,
}

/// The governing configs' `(folder, value)`, the deepest folder first, the
/// configs' own order kept between folders of one length
/// (`_ts_base_urls`, `_ts_custom_conditions`).
fn governing<T: Clone>(rules: &[Rules], value: impl Fn(&Rules) -> T) -> Vec<(String, T)> {
    let mut found: Vec<(String, T)> = rules
        .iter()
        .filter(|rule| rule.governs)
        .map(|rule| (rule.directory.clone(), value(rule)))
        .collect();
    found.sort_by_key(|(directory, _)| std::cmp::Reverse(length(directory)));
    found
}

impl Resolver {
    /// The resolver of the project at `root` named `project_name`, its
    /// tsconfigs and packages read now.
    pub fn load(root: &Path, project_name: &str) -> Resolver {
        let files = Files::new(root);
        let tsconfigs = tsconfig::load(&files);
        let packages = workspace::discover(&files);
        let aliases = tsconfigs
            .iter()
            .flat_map(|rules| rules.aliases.iter().cloned())
            .collect();
        let base_urls = governing(&tsconfigs, |rule| rule.base_url.clone());
        let conditions = governing(&tsconfigs, |rule| rule.custom_conditions.clone());
        Resolver {
            files,
            project_name: project_name.to_owned(),
            tsconfigs,
            aliases,
            base_urls,
            conditions,
            packages,
        }
    }

    /// Every tsconfig found, in the order found.
    pub fn tsconfigs(&self) -> &[Rules] {
        &self.tsconfigs
    }

    /// The workspace packages, in the order they are tried.
    pub fn packages(&self) -> &[Package] {
        &self.packages
    }

    /// Each manifest and tsconfig read (`Files::reads`).
    pub fn reads(&self) -> Vec<(String, Option<String>)> {
        self.files.reads()
    }

    /// What `specifier`, imported by the file at `importer` (its path from
    /// the root), names; `require` for a `require`, whose `exports` side is
    /// CommonJS's.
    pub fn resolve(&self, importer: &str, specifier: &str, require: bool) -> Resolved {
        let folder: Vec<&str> = importer
            .rsplit_once(SLASH)
            .map(|(folder, _)| folder.split(SLASH).collect())
            .unwrap_or_default();
        if specifier.starts_with(CURRENT) {
            return self.relative(&folder, specifier);
        }
        Resolved {
            target: self.bare(&folder, specifier, require),
            missing: false,
        }
    }

    /// `_resolve_js_import_target` for a relative specifier, with what
    /// `_note_unresolved_js_specifier` notes of it.
    fn relative(&self, folder: &[&str], specifier: &str) -> Resolved {
        let parts = self.relative_parts(folder, specifier);
        let module_qn = parts.join(&DOT.to_string());
        let in_project = parts.len() >= 2 && parts[0] == self.project_name;
        let rel = parts.get(1..).unwrap_or_default().join(&SLASH.to_string());
        let on_disk = in_project.then(|| self.module_rel_on_disk(&rel)).flatten();
        let unresolved = in_project && on_disk.is_none();
        // Only a file of its own, never a folder's `index`, has the name of
        // a specifier written with its extension.
        let index_only = on_disk.as_ref().is_some_and(|found| *found != rel);
        if strip_js_extension(specifier) == specifier {
            let module_qn = if index_only {
                format!("{module_qn}{DOT}{INDEX_STEM}")
            } else {
                module_qn
            };
            return Resolved {
                target: Target {
                    module_qn,
                    is_package: false,
                    unresolved,
                },
                missing: false,
            };
        }
        Resolved {
            target: Target {
                module_qn,
                is_package: false,
                unresolved,
            },
            missing: index_only,
        }
    }

    /// `_js_relative_target_parts`: the project's name and the importer's
    /// folders with the specifier applied; the first part is the project's
    /// name unless `..` climbed out of it.
    fn relative_parts(&self, folder: &[&str], specifier: &str) -> Vec<String> {
        let mut parts: Vec<String> = std::iter::once(self.project_name.as_str())
            .chain(folder.iter().copied())
            .map(str::to_owned)
            .collect();
        for part in strip_js_extension(specifier).split(SLASH) {
            if part == PARENT {
                parts.pop();
            } else if !part.is_empty() && part != CURRENT {
                parts.push(part.to_owned());
            }
        }
        parts
    }

    /// `_resolve_js_bare_import_target`.
    fn bare(&self, folder: &[&str], specifier: &str, require: bool) -> Target {
        let importer_dir: String = folder.iter().map(|part| format!("{part}{SLASH}")).collect();
        let project = |module_rel: &str| {
            format!(
                "{}{DOT}{}",
                self.project_name,
                module_rel.replace(SLASH, &DOT.to_string())
            )
        };
        let first_party = self
            .alias_module_rel(specifier)
            .or_else(|| self.base_url_module_rel(&importer_dir, specifier))
            .or_else(|| {
                let selecting = Selecting {
                    require,
                    conditions: self.governing_conditions(&importer_dir),
                };
                workspace::resolve(&self.packages, &self.files, specifier, &selecting)
            });
        match first_party {
            Some(module_rel) => Target {
                module_qn: project(&module_rel),
                is_package: false,
                unresolved: false,
            },
            None => Target {
                module_qn: specifier.replace(SLASH, &DOT.to_string()),
                is_package: !has_aliased_scheme(specifier),
                unresolved: self.rule_names_path(&importer_dir, specifier),
            },
        }
    }

    /// `_js_rule_names_path`: whether a `paths` alias, the importer's
    /// `baseUrl`, or a workspace package maps a bare specifier to a path in
    /// the repository, a file there or not (`JsImportTarget.awaits_file`).
    fn rule_names_path(&self, importer_dir: &str, specifier: &str) -> bool {
        !self.alias_paths(specifier).is_empty()
            || self.base_url_path(importer_dir, specifier).is_some()
            || workspace::names_package(&self.packages, specifier)
    }

    /// `_ts_alias_paths`: every normalized in-repo target a `paths` alias
    /// maps `specifier` to, longest matching prefix first.
    fn alias_paths(&self, specifier: &str) -> Vec<String> {
        let mut candidates: Vec<(usize, String)> = self
            .aliases
            .iter()
            .filter_map(|alias| {
                if alias.wildcard {
                    let rest = specifier.strip_prefix(alias.prefix.as_str())?;
                    Some((length(&alias.prefix), format!("{}{rest}", alias.target)))
                } else {
                    (specifier == alias.prefix)
                        .then(|| (length(&alias.prefix), alias.target.clone()))
                }
            })
            .collect();
        candidates.sort_by_key(|(prefix, _)| std::cmp::Reverse(*prefix));
        candidates
            .iter()
            .filter_map(|(_, raw)| alias_target(raw))
            .collect()
    }

    /// `_ts_alias_module_qn`, as a module path from the root: the target of
    /// the alias with the longest prefix, in the configs' order between
    /// prefixes of one length, that is on disk.
    fn alias_module_rel(&self, specifier: &str) -> Option<String> {
        self.alias_paths(specifier)
            .iter()
            .find_map(|normalized| self.module_rel_on_disk(normalized))
    }

    /// `_js_base_url_path`.
    fn base_url_path(&self, importer_dir: &str, specifier: &str) -> Option<String> {
        let base = self
            .base_urls
            .iter()
            .find(|(directory, _)| importer_dir.starts_with(directory.as_str()))
            .and_then(|(_, base)| base.as_deref())?;
        let joined = normpath(&format!("{base}{specifier}"));
        if joined == PARENT || joined.starts_with(&format!("{PARENT}{SLASH}")) {
            return None;
        }
        Some(joined)
    }

    /// `_js_base_url_module_qn`, as a module path from the root.
    fn base_url_module_rel(&self, importer_dir: &str, specifier: &str) -> Option<String> {
        let joined = self.base_url_path(importer_dir, specifier)?;
        self.module_rel_on_disk(&joined)
    }

    /// `_js_governing_custom_conditions`.
    fn governing_conditions(&self, importer_dir: &str) -> &BTreeSet<String> {
        static NONE: BTreeSet<String> = BTreeSet::new();
        self.conditions
            .iter()
            .find(|(directory, _)| importer_dir.starts_with(directory.as_str()))
            .map_or(&NONE, |(_, conditions)| conditions)
    }

    /// `_js_module_rel_on_disk`: the module path from the root `normalized`
    /// names on disk, itself or its folder's `index`.
    fn module_rel_on_disk(&self, normalized: &str) -> Option<String> {
        if holds_surrogate(normalized) {
            return None;
        }
        let root = self.files.root();
        if MODULE_EXTENSIONS.iter().any(|ext| {
            self.files
                .is_regular_file(&root.join(format!("{normalized}{ext}")))
        }) {
            return Some(normalized.to_owned());
        }
        let folder = root.join(normalized);
        let index = self.files.is_dir(&folder)
            && MODULE_EXTENSIONS.iter().any(|ext| {
                self.files
                    .is_regular_file(&folder.join(format!("{INDEX_STEM}{ext}")))
            });
        index.then(|| format!("{normalized}{SLASH}{INDEX_STEM}"))
    }
}

/// `_strip_js_extension`: a specifier without the JS/TS extension it ends
/// with, when more than the extension is written.
pub fn strip_js_extension(specifier: &str) -> &str {
    ALL_EXTENSIONS
        .iter()
        .find_map(|ext| specifier.strip_suffix(ext).filter(|stem| !stem.is_empty()))
        .unwrap_or(specifier)
}

/// `_ts_alias_target`: an alias target without its module extension,
/// normalised; None when it is empty or leaves the project.
fn alias_target(raw: &str) -> Option<String> {
    let stem = MODULE_EXTENSIONS
        .iter()
        .find_map(|ext| raw.strip_suffix(ext))
        .unwrap_or(raw);
    let normalized = normpath(stem);
    (normalized != CURRENT && !normalized.is_empty() && !normalized.starts_with(PARENT))
        .then_some(normalized)
}

/// `_has_aliased_scheme`: whether the specifier starts with a scheme no
/// known registry or protocol has (`ext:deno_node/x`), which names
/// first-party code under an alias.
pub fn has_aliased_scheme(specifier: &str) -> bool {
    let mut chars = specifier.char_indices();
    if !chars.next().is_some_and(|(_, c)| c.is_ascii_alphabetic()) {
        return false;
    }
    let end = chars
        .find(|(_, c)| !(c.is_ascii_alphanumeric() || matches!(c, '.' | '+' | '-')))
        .filter(|(_, c)| *c == SCHEME_END)
        .map(|(at, _)| at);
    end.is_some_and(|end| {
        !EXTERNAL_SCHEMES.contains(&specifier[..end].to_ascii_lowercase().as_str())
    })
}

/// What resolution gives the fold: each `(module, request)` the read files
/// make, resolved from the file's own folder, and the modules a specifier
/// written with its extension named a folder holding only an `index` in,
/// each module's last such answer in walk order standing, as the import
/// pass's marks stand.
pub struct FoldTargets {
    pub targets: HashMap<(String, Request), Target>,
    pub missing: HashSet<String>,
}

/// The modules the import pass leaves marked missing once it resolved each
/// of `in_order`, `(module, request)` in its order: it marks a module and
/// clears the mark at each relative specifier written with its extension
/// that names it, so the last one stands.
fn missing_marks(
    in_order: &[(&str, &Request)],
    resolved: &HashMap<(&str, &Request), Resolved>,
) -> HashSet<String> {
    let mut marks: HashMap<&str, bool> = HashMap::new();
    for key in in_order {
        let request = key.1;
        let written_whole = request.specifier.starts_with(CURRENT)
            && strip_js_extension(&request.specifier) != request.specifier;
        if let Some(found) = resolved.get(key).filter(|_| written_whole) {
            marks.insert(found.target.module_qn.as_str(), found.missing);
        }
    }
    marks
        .into_iter()
        .filter(|(_, missing)| *missing)
        .map(|(module_qn, _)| module_qn.to_owned())
        .collect()
}

/// Each request a file makes, in the order the import pass resolves them.
fn requests(file: &Read) -> impl Iterator<Item = &Request> {
    file.steps.iter().filter_map(Step::request).chain(
        file.exports
            .iter()
            .filter_map(|export| export.request.as_ref()),
    )
}

impl Engine {
    /// Every request `files` make, resolved by `resolver` on the pool.
    pub fn js_ts_fold_targets(&self, resolver: &Resolver, files: &[Read]) -> FoldTargets {
        let mut ordered: Vec<&Read> = files.iter().collect();
        ordered.sort_by_key(|file| file.walk_index);
        let mut asked: Vec<(&str, &str, &Request)> = Vec::new();
        let mut seen = HashSet::new();
        for file in &ordered {
            for request in requests(file) {
                if seen.insert((file.module_qn.as_str(), request)) {
                    asked.push((file.path.as_str(), file.module_qn.as_str(), request));
                }
            }
        }
        let answers = self.map_ordered(&asked, |(path, _, request)| {
            resolver.resolve(path, &request.specifier, request.require)
        });
        let resolved: HashMap<(&str, &Request), Resolved> = asked
            .iter()
            .map(|(_, module_qn, request)| (*module_qn, *request))
            .zip(answers)
            .collect();
        let in_order: Vec<(&str, &Request)> = ordered
            .iter()
            .flat_map(|file| requests(file).map(|request| (file.module_qn.as_str(), request)))
            .collect();
        let missing = missing_marks(&in_order, &resolved);
        let targets = resolved
            .iter()
            .map(|(&(module_qn, request), found)| {
                (
                    (module_qn.to_owned(), request.clone()),
                    found.target.clone(),
                )
            })
            .collect();
        FoldTargets { targets, missing }
    }
}

impl Engine {
    /// Every request the files `js_ts_read` read make, resolved by
    /// `resolver` on the pool from each file's own folder, by the file's
    /// path and the request.
    pub fn js_ts_read_targets(
        &self,
        resolver: &Resolver,
        read: &[Option<super::JsTsFile>],
    ) -> HashMap<(String, Request), Target> {
        let mut asked: Vec<(&str, &Request)> = Vec::new();
        let mut seen = HashSet::new();
        for file in read.iter().flatten() {
            for request in file.imports.iter().filter_map(Step::request) {
                if seen.insert((file.path.as_str(), request)) {
                    asked.push((file.path.as_str(), request));
                }
            }
        }
        let answers = self.map_ordered(&asked, |(path, request)| {
            resolver.resolve(path, &request.specifier, request.require)
        });
        asked
            .into_iter()
            .zip(answers)
            .map(|((path, request), found)| ((path.to_owned(), request.clone()), found.target))
            .collect()
    }
}
