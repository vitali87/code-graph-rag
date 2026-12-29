//! Each JS/TS import pointed at a module JavaScript can load
//! (`point_imports_at_own_language_siblings` in
//! `codebase_rag/parsers/import_processor.py`), once every module of the run
//! is named and before stage 6 reads the import maps.
//!
//! An import is read as the name its specifier spells, `proj.util` for
//! `./util`, and other languages' files spell names too:
//!
//! - `util.py` beside `util.js` leaves no `proj.util`, as each keeps its
//!   extension (#2586), so the import is pointed at `proj.util.js`;
//! - `pkg.py` beside `pkg/index.js` holds `proj.pkg`, so the import is
//!   pointed at the folder's `proj.pkg.index`;
//! - a name only another language's module holds is one no file answers to
//!   (#2756), and the binding is `unresolved`.
//!
//! The longest part of the name a module of the family holds decides. Any
//! other binding stays as it is written.

use std::collections::{BTreeMap, HashMap, HashSet};

use super::imports::ImportSite;
use super::resolve::COMPONENT_EXTENSIONS;
use super::Grammar;
use crate::engine::merge::{Module, NamingInputs};

const DOT: char = '.';
/// What an import is pointed at when only other languages' modules hold its
/// name (`cs.IMPORT_TARGET_UNREACHABLE`).
pub const UNREACHABLE: &str = "unresolved";
/// The stems of the files that stand for their folder, sorted
/// (`cs.MODULE_INDEX_FILE_STEMS`).
pub const INDEX_STEMS: [&str; 4] = ["__init__", "index", "init", "mod"];
/// JavaScript's own among them (`cs.DIRECTORY_MODULE_STEM_BY_EXT`).
const JS_INDEX_STEM: &str = "index";

/// The run's modules as a JS/TS import reaches them.
pub struct OwnLanguage<'a> {
    modules: &'a BTreeMap<String, Module>,
    naming: &'a NamingInputs<'a>,
    /// `_js_missing_file_modules`.
    missing: &'a HashSet<String>,
    /// `stem_sibling_modules` for the JS/TS family: the module whose files
    /// share a stem with another language's, by the stem's bare name.
    siblings: HashMap<String, &'a str>,
}

/// Whether a name's part is a source or may be a member of one.
#[derive(Clone, Copy, PartialEq, Eq)]
enum Names {
    Module,
    Either,
}

impl<'a> OwnLanguage<'a> {
    pub fn new(
        modules: &'a BTreeMap<String, Module>,
        naming: &'a NamingInputs<'a>,
        missing: &'a HashSet<String>,
    ) -> OwnLanguage<'a> {
        // An implementation before a declaration, then the first by path.
        let mut found: HashMap<String, ((bool, &str), &str)> = HashMap::new();
        for (qn, module) in modules {
            if !is_js_ts(naming, &module.path) {
                continue;
            }
            let Some((base, declaration)) = naming.own_extension_base(qn, &module.path) else {
                continue;
            };
            let rank = (declaration, module.path.as_str());
            match found.get(&base) {
                Some((held, _)) if *held <= rank => {}
                _ => {
                    found.insert(base, (rank, qn));
                }
            }
        }
        OwnLanguage {
            modules,
            naming,
            missing,
            siblings: found
                .into_iter()
                .map(|(base, (_, qn))| (base, qn))
                .collect(),
        }
    }

    /// `point_module_imports_at_own_language_siblings`: `mapping`, the
    /// import map of the module the file at `path` is, pointed in place;
    /// `sites` says where each binding was written.
    pub fn point(
        &self,
        path: &str,
        mapping: &mut [(String, String)],
        sites: &[(String, ImportSite)],
    ) {
        // A script a shebang claims has no extension to read a family off.
        if mapping.is_empty() || !is_js_ts(self.naming, path) {
            return;
        }
        let sites: HashMap<&str, &ImportSite> = sites
            .iter()
            .map(|(local, site)| (local.as_str(), site))
            .collect();
        for (local, target) in mapping {
            if let Some(pointed) = self.pointed(target, sites.get(local.as_str()).copied()) {
                *target = pointed;
            }
        }
    }

    /// `_repoint_single_import_target`: where the binding goes instead, or
    /// None when it stays.
    fn pointed(&self, full_name: &str, site: Option<&ImportSite>) -> Option<String> {
        let (source, member) = binding_source(full_name, site);
        if self.missing.contains(source) && !self.modules.contains_key(source) {
            return None;
        }
        let Some(member) = member else {
            return self.target(full_name, Names::Either);
        };
        // The site says where the source ends, so a member is never read
        // as a folder, nor a folder as a member.
        let target = self.target(source, Names::Module)?;
        Some(if target == UNREACHABLE {
            target
        } else {
            format!("{target}{member}")
        })
    }

    /// `_own_language_target`: `name` under the module of the family its
    /// longest reachable part names; None when it stays as it is written.
    fn target(&self, name: &str, names: Names) -> Option<String> {
        let mut blocked = false;
        let mut through_index: Option<String> = None;
        for end in ends(name) {
            let prefix = &name[..end];
            let holder = self.modules.get(prefix);
            if holder.is_some_and(|module| self.reachable(&module.path)) {
                // A folder's index met on the way is an import's source. Any
                // other name may be what this module exports: `helper` of
                // `util.js` beside `util/helper/index.js`.
                return through_index.filter(|_| names == Names::Module);
            }
            let rest = &name[end..];
            if let Some(own) = self.siblings.get(prefix) {
                return Some(format!("{own}{rest}"));
            }
            // Not final: `util/helper.py` beside a `util.js` that exports
            // `helper` holds the whole name, and the shorter part reaches.
            blocked |= holder.is_some();
            if through_index.is_none() {
                through_index = self
                    .index_of(prefix, blocked)
                    .map(|index| format!("{index}{rest}"));
            }
        }
        through_index.or_else(|| blocked.then(|| UNREACHABLE.to_owned()))
    }

    /// `_own_language_index`: the family's index module in the folder
    /// `directory_qn` names; one under its bare name only when another
    /// language holds the folder's (`bare`), as every other import of it
    /// already names the index.
    fn index_of(&self, directory_qn: &str, bare: bool) -> Option<String> {
        INDEX_STEMS.iter().find_map(|stem| {
            let index = format!("{directory_qn}{DOT}{stem}");
            let own = match self.siblings.get(&index) {
                Some(own) => (*own).to_owned(),
                None if bare => index,
                None => return None,
            };
            let path = &self.modules.get(&own)?.path;
            // `pkg/init.js` is no entry point of `pkg`.
            let entry =
                !is_js_ts(self.naming, path) || is_component(path) || *stem == JS_INDEX_STEM;
            (self.reachable(path) && entry).then_some(own)
        })
    }

    /// `_reachable_module`: a file of the family, or of no known language.
    fn reachable(&self, path: &str) -> bool {
        is_component(path)
            || self
                .naming
                .language_of(path)
                .is_none_or(|language| Grammar::of(language).is_some())
    }
}

/// Where each part of a dotted name ends, the whole name first, its first
/// part, the project's, left out.
fn ends(name: &str) -> impl Iterator<Item = usize> + '_ {
    let dots = name.match_indices(DOT).map(|(at, _)| at);
    let first = name.find(DOT);
    std::iter::once(name.len())
        .filter(move |_| first.is_some())
        .chain(dots.skip(1).collect::<Vec<_>>().into_iter().rev())
}

/// `_js_binding_source`: a binding's source module and the member it takes
/// of it, `""` for the whole module; None where no site says.
fn binding_source<'n>(full_name: &'n str, site: Option<&ImportSite>) -> (&'n str, Option<&'n str>) {
    let Some(site) = site else {
        return (full_name, None);
    };
    if site.binds_whole_module() {
        return (full_name, Some(""));
    }
    let source = site
        .imported
        .as_deref()
        .and_then(|imported| full_name.strip_suffix(imported))
        .and_then(|source| source.strip_suffix(DOT));
    match source {
        Some(source) => (source, Some(&full_name[source.len()..])),
        None => (full_name, None),
    }
}

/// Whether a path is a component's (`Card.vue`), read as TSX under its whole
/// name.
fn is_component(path: &str) -> bool {
    COMPONENT_EXTENSIONS.iter().any(|ext| path.ends_with(ext))
}

/// Whether the file at `path` is JS/TS by its extension.
fn is_js_ts(naming: &NamingInputs<'_>, path: &str) -> bool {
    is_component(path)
        || naming
            .language_of(path)
            .is_some_and(|language| Grammar::of(language).is_some())
}

#[cfg(test)]
mod tests;
