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
//! - **A bare specifier** is read by the config that governs the importer's
//!   folder, the nearest one above it and no other
//!   (`_js_governing_config`): as one of its `paths` aliases, the longest
//!   prefix first, then under its `baseUrl`, then, for a Svelte component's
//!   `$lib/`, in the source folder's `lib` (`_js_rule_paths`), the first
//!   of these on disk winning; then as a
//!   workspace package, its `exports` read with the importer's
//!   `customConditions` (`workspace`); else it is external, its name its
//!   specifier, a package unless its scheme is one of no known registry.
//! - **On disk** (`_js_module_rel_on_disk`): a file with a module extension,
//!   in `JS_TS_MODULE_EXTENSIONS`' order, else a component's
//!   (`Card.vue`, which keeps its extension), else a folder holding an
//!   `index` one; a path holding a lone surrogate names none.
//!
//! The tsconfig rules (`tsconfig`), with the aliases Vite configs add to
//! them (`vite`), and the packages (`workspace`) are read
//! once when the resolver is made; every file they read is recorded with
//! the md5 of its bytes (`files`), and the project index hand-off's
//! `js_package` and `js_tsconfig` lines are written from them
//! (`index_lines`).
//!
//! What the TypeScript compiler resolved, when the run asked it, stands
//! before all of these (`Answered`, as `TsBindings.imported_module` hands
//! it): only whether a relative specifier names a file is still the disk's.

pub mod chains;
pub mod files;
pub mod jsonc;
pub mod paths;
#[cfg(test)]
mod tests;
pub mod tsconfig;
pub mod value;
pub mod vite;
pub mod workspace;

use std::collections::{BTreeSet, HashMap, HashSet};
use std::path::Path;

use files::Files;
use paths::{holds_surrogate, length, normpath, CURRENT, PARENT, SLASH};
use tsconfig::Rules;
use workspace::{Package, Selecting};

use super::fold::Read;
use super::imports::{Request, Step, Target};
use super::own_language;
use crate::engine::Engine;

/// `cs.JS_TS_MODULE_EXTENSIONS`: what a module's file ends with, in the
/// order a path is tried with them, a declaration file's before the rest.
pub const MODULE_EXTENSIONS: [&str; 11] = [
    ".d.mts", ".d.cts", ".d.ts", ".tsx", ".mts", ".cts", ".ts", ".jsx", ".mjs", ".cjs", ".js",
];
/// `cs.JS_TS_ALL_EXTENSIONS`: what a relative specifier is written with
/// and resolution drops, in the order it is tried.
/// (a component's, last, never dropped: `strip_js_extension`).
pub const ALL_EXTENSIONS: [&str; 11] = [
    ".js", ".jsx", ".mjs", ".cjs", ".ts", ".mts", ".cts", ".tsx", ".vue", ".svelte", ".astro",
];
/// `cs.COMPONENT_EXTENSIONS`: a component's module keeps its extension, so
/// `Card.vue` and `Card.ts` are two modules.
pub const COMPONENT_EXTENSIONS: [&str; 3] = [".vue", ".svelte", ".astro"];
/// `cs.JS_EXTERNAL_IMPORT_SCHEMES`: the schemes naming code outside the
/// project.
pub const EXTERNAL_SCHEMES: [&str; 9] = [
    "blob", "bun", "data", "file", "http", "https", "jsr", "node", "npm",
];
/// `cs.EXT_SVELTE`, `cs.SVELTE_LIB_PREFIX` and `cs.SVELTE_LIB_DIRECTORY`:
/// what an import of a Svelte project's library folder starts with, and that
/// folder's name in its source folder.
pub const EXT_SVELTE: &str = ".svelte";
pub const SVELTE_LIB_PREFIX: &str = "$lib/";
pub const SVELTE_LIB_DIRECTORY: &str = "lib/";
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
        ("COMPONENT_EXTENSIONS", COMPONENT_EXTENSIONS.to_vec()),
        (
            "VITE_CONFIG_FILENAMES",
            vite::VITE_CONFIG_FILENAMES.to_vec(),
        ),
        ("JS_EXTERNAL_IMPORT_SCHEMES", EXTERNAL_SCHEMES.to_vec()),
        ("EXT_SVELTE", vec![EXT_SVELTE]),
        ("SVELTE_LIB_PREFIX", vec![SVELTE_LIB_PREFIX]),
        ("SVELTE_LIB_DIRECTORY", vec![SVELTE_LIB_DIRECTORY]),
        ("JS_INDEX_STEM", vec![INDEX_STEM]),
        ("IMPORT_TARGET_UNREACHABLE", vec![own_language::UNREACHABLE]),
        (
            "MODULE_INDEX_FILE_STEMS",
            own_language::INDEX_STEMS.to_vec(),
        ),
        ("TSCONFIG_FILENAMES", tsconfig::TSCONFIG_FILENAMES.to_vec()),
        ("TS_ALIAS_SKIP_DIRS", tsconfig::TS_ALIAS_SKIP_DIRS.to_vec()),
        (
            "TS_COMPILER_OPTIONS_KEY",
            vec![tsconfig::TS_COMPILER_OPTIONS_KEY],
        ),
        ("TS_PATHS_KEY", vec![tsconfig::TS_PATHS_KEY]),
        ("TS_BASE_URL_KEY", vec![tsconfig::TS_BASE_URL_KEY]),
        ("TS_EXTENDS_KEY", vec![tsconfig::TS_EXTENDS_KEY]),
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

/// What a specifier resolves to, and, for a relative one written with an
/// extension, whether it names a folder that holds only an `index`: the
/// module is then marked missing, and its mark else cleared
/// (`_js_missing_file_modules`). None for any other, which does neither.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Resolved {
    pub target: Target,
    pub missing: Option<bool>,
}

/// The project's module resolution, its rules read from under the root.
pub struct Resolver {
    files: Files,
    project_name: String,
    tsconfigs: Vec<Rules>,
    /// The place among them of the config governing each folder that holds
    /// one, by `Rules::directory` (`TsconfigIndex.governing`).
    governing: HashMap<String, usize>,
    packages: Vec<Package>,
}

impl Resolver {
    /// The resolver of the project at `root` named `project_name`, its
    /// tsconfigs and packages read now.
    pub fn load(root: &Path, project_name: &str) -> Resolver {
        let files = Files::new(root);
        let packages = workspace::discover(&files);
        let tsconfigs = tsconfig::load(&files, &packages);
        let governing = tsconfigs
            .iter()
            .enumerate()
            .filter(|(_, rules)| rules.governs)
            .map(|(place, rules)| (rules.directory.clone(), place))
            .collect();
        Resolver {
            files,
            project_name: project_name.to_owned(),
            tsconfigs,
            governing,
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
        let folder = folder_of(importer);
        if specifier.starts_with(CURRENT) {
            return self.relative(&folder, specifier);
        }
        Resolved {
            target: self.bare(importer, specifier, require),
            missing: None,
        }
    }

    /// What the compiler's answer for `specifier` makes of it. Whether a
    /// relative one names a file is the disk's to say all the same
    /// (`_note_unresolved_js_specifier`).
    fn compiled(&self, importer: &str, specifier: &str, answer: &(String, bool)) -> Resolved {
        let (module_qn, is_package) = answer.clone();
        let unresolved = specifier.starts_with(CURRENT)
            && self
                .relative(&folder_of(importer), specifier)
                .target
                .unresolved;
        Resolved {
            target: Target {
                module_qn,
                is_package,
                unresolved,
            },
            missing: None,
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
        let elsewhere = on_disk.filter(|found| *found != rel);
        if strip_js_extension(specifier) == specifier {
            let module_qn = elsewhere.map_or(module_qn, |found| self.project_module(&found));
            return Resolved {
                target: Target {
                    module_qn,
                    is_package: false,
                    unresolved,
                },
                missing: None,
            };
        }
        Resolved {
            target: Target {
                module_qn,
                is_package: false,
                unresolved,
            },
            missing: Some(elsewhere.is_some()),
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
    fn bare(&self, importer: &str, specifier: &str, require: bool) -> Target {
        let rules = self.nearest(&folder_of(importer));
        let paths = mapped_paths(rules, importer, specifier);
        match self.first_party(&paths, rules, specifier, require) {
            Some(module_rel) => Target {
                module_qn: self.project_module(&module_rel),
                is_package: false,
                unresolved: false,
            },
            None => Target {
                module_qn: specifier.replace(SLASH, &DOT.to_string()),
                is_package: !has_aliased_scheme(specifier),
                // A rule maps it to a path of the repository, a file there or
                // not (`JsImportTarget.awaits_file`).
                unresolved: !paths.is_empty()
                    || workspace::names_package(&self.packages, specifier),
            },
        }
    }

    /// The module, by its path from the root, that a bare specifier names in
    /// the project: at the first of `paths` that holds one, else in a package
    /// of the project's. TypeScript tries `baseUrl` after `paths` and before
    /// node_modules, which the packages stand in for.
    fn first_party(
        &self,
        paths: &[String],
        rules: Option<&Rules>,
        specifier: &str,
        require: bool,
    ) -> Option<String> {
        static NONE: BTreeSet<String> = BTreeSet::new();
        paths
            .iter()
            .find_map(|path| self.module_rel_on_disk(path))
            .or_else(|| {
                let selecting = Selecting {
                    require,
                    conditions: rules.map_or(&NONE, |rules| &rules.custom_conditions),
                };
                workspace::resolve(&self.packages, &self.files, specifier, &selecting)
            })
    }

    /// Whether each file of `awaiting`, its path from the root with bare
    /// specifiers it writes that named no file when it was read, now names one
    /// of `modules`, paths from the root without extension. A specifier is
    /// tried under either module system's `exports` conditions, as nothing
    /// kept of it says which it was written for.
    pub fn awaiting(
        &self,
        engine: &Engine,
        awaiting: &[(String, Vec<String>)],
        modules: &HashSet<String>,
    ) -> Vec<bool> {
        let holding: Vec<&str> = self
            .packages
            .iter()
            .filter(|package| {
                let folder = &package.directory;
                folder.is_empty()
                    || modules.iter().any(|module| {
                        module
                            .strip_prefix(folder.as_str())
                            .is_some_and(|rest| rest.starts_with(SLASH))
                    })
            })
            .map(|package| package.name.as_str())
            .collect();
        engine.map_ordered(awaiting, |(importer, specifiers)| {
            specifiers
                .iter()
                .any(|specifier| self.names_one_of(importer, specifier, modules, &holding))
        })
    }

    /// The disk is read only where a rule can reach one of `modules`: a path
    /// the config maps the specifier to, the component of its name or the
    /// folder it is the `index` of, or a package of `holding`, whose folders
    /// hold one. A sync adds a few files, and a `baseUrl` leaves every bare
    /// specifier of the files it governs awaiting, so most are settled by
    /// their text.
    fn names_one_of(
        &self,
        importer: &str,
        specifier: &str,
        modules: &HashSet<String>,
        holding: &[&str],
    ) -> bool {
        let rules = self.nearest(&folder_of(importer));
        let paths = mapped_paths(rules, importer, specifier);
        let is_reached = |path: &String| {
            modules.contains(path)
                || modules.contains(&format!("{path}{SLASH}{INDEX_STEM}"))
                || COMPONENT_EXTENSIONS
                    .iter()
                    .any(|ext| modules.contains(&format!("{path}{ext}")))
        };
        let is_in_reach = paths.iter().any(is_reached)
            || holding
                .iter()
                .any(|package| workspace::is_named(package, specifier));
        is_in_reach
            && [false, true].into_iter().any(|require| {
                self.first_party(&paths, rules, specifier, require)
                    .is_some_and(|found| modules.contains(&found))
            })
    }

    /// The name of the module at `module_rel`, its path from the root.
    fn project_module(&self, module_rel: &str) -> String {
        format!(
            "{}{DOT}{}",
            self.project_name,
            module_rel.replace(SLASH, &DOT.to_string())
        )
    }

    /// `TsconfigIndex.nearest`: the config governing the files of `folder`,
    /// given as its path's parts from the root.
    fn nearest(&self, folder: &[&str]) -> Option<&Rules> {
        (0..=folder.len()).rev().find_map(|kept| {
            let directory: String = folder[..kept]
                .iter()
                .map(|part| format!("{part}{SLASH}"))
                .collect();
            self.governing
                .get(&directory)
                .map(|&place| &self.tsconfigs[place])
        })
    }

    /// `_js_module_rel_on_disk`: the module path from the root `normalized`
    /// names on disk, itself, the component of its name or its folder's
    /// `index`.
    fn module_rel_on_disk(&self, normalized: &str) -> Option<String> {
        if holds_surrogate(normalized) {
            return None;
        }
        let root = self.files.root();
        let is_file = |name: &str| self.files.is_regular_file(&root.join(name));
        if is_component(normalized) {
            return is_file(normalized).then(|| normalized.to_owned());
        }
        if MODULE_EXTENSIONS
            .iter()
            .any(|ext| is_file(&format!("{normalized}{ext}")))
        {
            return Some(normalized.to_owned());
        }
        let component = COMPONENT_EXTENSIONS
            .iter()
            .map(|ext| format!("{normalized}{ext}"))
            .find(|name| is_file(name));
        if component.is_some() {
            return component;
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

/// The folders of the file at `importer`, its path from the root.
fn folder_of(importer: &str) -> Vec<&str> {
    importer
        .rsplit_once(SLASH)
        .map(|(folder, _)| folder.split(SLASH).collect())
        .unwrap_or_default()
}

/// `_js_rule_paths`: every path from the root the project's rules map
/// `specifier` to where `importer` writes it, in the order they are tried.
fn mapped_paths(rules: Option<&Rules>, importer: &str, specifier: &str) -> Vec<String> {
    let mut paths = rules.map_or_else(Vec::new, |rules| rule_paths(rules, specifier));
    paths.extend(svelte_library_path(importer, specifier));
    paths
}

/// `_js_config_paths`: every path from the root `rules` map `specifier` to, its
/// aliases' normalised targets first, the longest matching prefix before the
/// rest and the config's order between prefixes of one length, then the one
/// its `baseUrl` gives.
fn rule_paths(rules: &Rules, specifier: &str) -> Vec<String> {
    let mut candidates: Vec<(usize, String)> = rules
        .aliases
        .iter()
        .filter_map(|alias| {
            if alias.wildcard {
                let rest = specifier.strip_prefix(alias.prefix.as_str())?;
                Some((length(&alias.prefix), format!("{}{rest}", alias.target)))
            } else {
                (specifier == alias.prefix).then(|| (length(&alias.prefix), alias.target.clone()))
            }
        })
        .collect();
    candidates.sort_by_key(|(prefix, _)| std::cmp::Reverse(*prefix));
    candidates
        .iter()
        .filter_map(|(_, raw)| alias_target(raw))
        .chain(base_url_path(rules, specifier))
        .collect()
}

/// The path from the root a `$lib/` specifier names: under the library folder
/// of the source folder `importer` is in, the innermost one, tried after the
/// config's (`_js_rule_paths`). Only an import written in a Svelte component,
/// or of one, is Svelte's.
fn svelte_library_path(importer: &str, specifier: &str) -> Option<String> {
    let rest = specifier.strip_prefix(SVELTE_LIB_PREFIX)?;
    if !importer.ends_with(EXT_SVELTE) && !specifier.ends_with(EXT_SVELTE) {
        return None;
    }
    let folder = folder_of(importer);
    let source = folder
        .iter()
        .rposition(|part| *part == workspace::JS_SOURCE_DIR)?;
    let base: String = folder[..=source]
        .iter()
        .map(|part| format!("{part}{SLASH}"))
        .collect();
    under_base(&format!("{base}{SVELTE_LIB_DIRECTORY}"), rest)
}

/// The path from the root a config's `baseUrl` gives `specifier`.
fn base_url_path(rules: &Rules, specifier: &str) -> Option<String> {
    under_base(rules.base_url.as_deref()?, specifier)
}

/// `_js_base_url_path`: the path from the root `specifier` names under the
/// folder `base`; None for one outside the project.
fn under_base(base: &str, specifier: &str) -> Option<String> {
    let joined = normpath(&format!("{base}{specifier}"));
    let outside = joined == PARENT || joined.starts_with(&format!("{PARENT}{SLASH}"));
    (!outside).then_some(joined)
}

/// Whether a specifier or a path names a component's file.
fn is_component(name: &str) -> bool {
    COMPONENT_EXTENSIONS.iter().any(|ext| name.ends_with(ext))
}

/// `_strip_js_extension`: a specifier without the JS/TS extension it ends
/// with, when more than the extension is written; a component's stays.
pub fn strip_js_extension(specifier: &str) -> &str {
    if is_component(specifier) {
        return specifier;
    }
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

/// What the TypeScript compiler resolved the project's imports to: by the
/// importing file's path from the root and the request, the module or
/// external name, and whether that is a package.
pub type Answered = HashMap<(String, Request), (String, bool)>;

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
/// of `in_order`, `(module, request)` in its order: it marks a module or
/// clears its mark at each specifier that names one so (`Resolved`), and
/// the last one stands.
fn missing_marks(
    in_order: &[(&str, &Request)],
    resolved: &HashMap<(&str, &Request), Resolved>,
) -> HashSet<String> {
    let mut marks: HashMap<&str, bool> = HashMap::new();
    for found in in_order.iter().filter_map(|key| resolved.get(key)) {
        if let Some(missing) = found.missing {
            marks.insert(found.target.module_qn.as_str(), missing);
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
    /// Every request `files` make, resolved by `resolver` on the pool, but
    /// for what the compiler `answered`.
    /// Keyed by importing file path (not `module_qn`) so colliding module
    /// names still resolve relative specifiers from each file's own directory.
    pub fn js_ts_fold_targets(
        &self,
        resolver: &Resolver,
        files: &[Read],
        answered: &Answered,
    ) -> FoldTargets {
        let mut ordered: Vec<&Read> = files.iter().collect();
        ordered.sort_by_key(|file| file.walk_index);
        let mut asked: Vec<(&str, &Request)> = Vec::new();
        let mut seen = HashSet::new();
        for file in &ordered {
            for request in requests(file) {
                if seen.insert((file.path.as_str(), request)) {
                    asked.push((file.path.as_str(), request));
                }
            }
        }
        let answers = self.map_ordered(&asked, |(path, request)| {
            match answered.get(&((*path).to_owned(), (*request).clone())) {
                Some(answer) => resolver.compiled(path, &request.specifier, answer),
                None => resolver.resolve(path, &request.specifier, request.require),
            }
        });
        let resolved: HashMap<(&str, &Request), Resolved> =
            asked.iter().copied().zip(answers).collect();
        let in_order: Vec<(&str, &Request)> = ordered
            .iter()
            .flat_map(|file| requests(file).map(|request| (file.path.as_str(), request)))
            .collect();
        let missing = missing_marks(&in_order, &resolved);
        let targets = resolved
            .iter()
            .map(|(&(path, request), found)| {
                ((path.to_owned(), request.clone()), found.target.clone())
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
