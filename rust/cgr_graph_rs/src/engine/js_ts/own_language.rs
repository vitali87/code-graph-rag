//! Each JS/TS import pointed at a module JavaScript can load
//! (`point_imports_at_own_language_siblings` in
//! `codebase_rag/parsers/import_processor.py`), by the rule every language
//! shares (`engine::own_language`) and what JS/TS's own sites add to it: a
//! binding's site says where its source module ends, and a source that names
//! a missing file is left as it is written.

use std::collections::{BTreeMap, HashMap, HashSet};

use super::imports::ImportSite;
use super::Grammar;
use crate::engine::merge::{Module, NamingInputs};
use crate::engine::own_language::{self, is_component, Family, Names};
pub use crate::engine::own_language::{INDEX_STEMS, UNREACHABLE};

const DOT: char = '.';
/// JavaScript's own stem of a folder's entry point
/// (`cs.DIRECTORY_MODULE_STEM_BY_EXT`).
const JS_INDEX_STEM: &str = "index";
/// JavaScript, TypeScript and the components read as TSX. A component's
/// extension has no entry stem of its own.
const JS_TS: Family = Family {
    holds: is_js_ts,
    entry_stem: |path| (!is_component(path)).then_some(JS_INDEX_STEM),
};

/// The run's modules as a JS/TS import reaches them.
pub struct OwnLanguage<'a> {
    own: own_language::OwnLanguage<'a>,
    /// `_js_missing_file_modules`.
    missing: &'a HashSet<String>,
}

impl<'a> OwnLanguage<'a> {
    pub fn new(
        modules: &'a BTreeMap<String, Module>,
        naming: &'a NamingInputs<'a>,
        missing: &'a HashSet<String>,
    ) -> OwnLanguage<'a> {
        OwnLanguage {
            own: own_language::OwnLanguage::new(modules, naming, JS_TS),
            missing,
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
        if mapping.is_empty() || !self.own.holds(path) {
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
        if self.missing.contains(source) && !self.own.has_module(source) {
            return None;
        }
        let Some(member) = member else {
            return self.own.target(full_name, Names::Either);
        };
        // The site says where the source ends, so a member is never read
        // as a folder, nor a folder as a member.
        let target = self.own.target(source, Names::Module)?;
        Some(if target == UNREACHABLE {
            target
        } else {
            format!("{target}{member}")
        })
    }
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

/// Whether the file at `path` is JS/TS by its extension.
fn is_js_ts(naming: &NamingInputs<'_>, path: &str) -> bool {
    is_component(path)
        || naming
            .language_of(path)
            .is_some_and(|language| Grammar::of(language).is_some())
}

#[cfg(test)]
mod tests;
