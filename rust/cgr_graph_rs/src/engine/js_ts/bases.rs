//! A JS/TS class's bases as the class pass and stage 6 name them
//! (`resolve_class_name` and `resolve_deferred_inherits` in
//! `codebase_rag/parsers/class_ingest/`).
//!
//! The class pass names each base the module's imports do not bind by the
//! registry as the walk left it (`base_search`): the module and each package
//! around it, then the name search, by the kinds a JS/TS base can be (a type,
//! or an ES5 constructor function), the definitions outside JS/TS that Python
//! takes included from the files walked before; else the name under the
//! module. Stage 6 names each `extends` again against the whole
//! registry (`Deferred`): a registered base stays, one a barrel re-exports
//! is followed to its definition (`reexports`), an imported name the
//! project declares under another path is matched by its suffix, a
//! namespace import's member is followed, a module-anchored guess is
//! searched again, and one that resolves nowhere is the written name, a
//! global class's under `builtin.`. The answer replaces the guess at its
//! place in the class's parents.

use std::collections::{HashMap, HashSet};

use super::reexports::{Members, Tables, Walk};
use super::tables::ASSIGNED;
use crate::engine::base_search::{exposes, Search};

const DOT: char = '.';
/// A C++ or Rust path's separator (`cs.SEPARATOR_DOUBLE_COLON`).
const DOUBLE_COLON: &str = "::";
/// Where a global class's base is held (`cs.BUILTIN_PREFIX`).
pub const BUILTIN: &str = "builtin";
/// What a JS/TS base can be (`_TYPE_OR_CONSTRUCTOR_KINDS`): a type, or an
/// ES5 constructor function.
pub const BASE_LABELS: [&str; 6] = ["Class", "Interface", "Enum", "Type", "Union", "Function"];
/// The global classes a base written bare and found nowhere is
/// (`cs.JS_GLOBAL_CLASS_NAMES`).
pub const GLOBAL_CLASSES: [&str; 24] = [
    "Error",
    "TypeError",
    "RangeError",
    "SyntaxError",
    "ReferenceError",
    "EvalError",
    "URIError",
    "AggregateError",
    "Object",
    "Array",
    "Function",
    "Promise",
    "Map",
    "Set",
    "WeakMap",
    "WeakSet",
    "Date",
    "RegExp",
    "ArrayBuffer",
    "SharedArrayBuffer",
    "DataView",
    "EventTarget",
    "Event",
    "HTMLElement",
];

/// One `extends` or prototype link pass 2 deferred (`DeferredInherit`): the
/// class, its module, the name pass 2 gave the base, and the base's place
/// in the class's parents.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Deferred {
    pub child: String,
    pub module_qn: String,
    pub parent: String,
    /// The base as the class writes it (`written_ref`); empty for a
    /// prototype link's.
    pub written: String,
    pub base_index: usize,
    /// What the TypeScript compiler says the base names, None where it does
    /// not say; none of them for a base declared outside the project.
    pub compiler: Option<Vec<String>>,
}

/// What stage 6 reads besides the registry: the search over it, the
/// re-export walk's tables, the locals each module binds a whole module to
/// (`binds_js_whole_module`), the function each module's direct
/// `module.exports = function` exports, and the project's name.
pub struct Stage<'a> {
    pub search: Search<'a>,
    pub tables: &'a Tables<'a>,
    pub whole: &'a Members<'a>,
    pub direct_exports: HashMap<&'a str, &'a str>,
    pub project_name: &'a str,
}

impl Stage<'_> {
    /// `ImportProcessor.follow_js_reexports`.
    fn follow(
        &self,
        qualified_name: &str,
        member: bool,
    ) -> Result<String, super::reexports::WalkBudgetExceeded> {
        Walk::new(self.tables).try_follow(qualified_name, member)
    }

    fn binds_whole_module(&self, module_qn: &str, name: &str) -> bool {
        self.whole
            .get(module_qn)
            .is_some_and(|names| names.contains(name))
    }

    /// Whether a base written `Base` or `ns.Base` reads a property of a
    /// module's object (`_js_reexport_target`).
    fn reads_member(&self, entry: &Deferred) -> bool {
        let (head, dotted) = match entry.written.split_once(DOT) {
            Some((head, _)) => (head, true),
            None => (entry.written.as_str(), false),
        };
        self.tables.is_member_import(&entry.module_qn, head)
            || (dotted && self.binds_whole_module(&entry.module_qn, head))
    }

    fn mapped(&self, module_qn: &str, name: &str) -> Option<&String> {
        self.tables.imported(module_qn, name)
    }

    /// `_js_exported_base`: where a base's name leads through its module's
    /// exports.
    fn exported_base(
        &self,
        entry: &Deferred,
    ) -> Result<String, super::reexports::WalkBudgetExceeded> {
        let whole = self.whole_export(&entry.parent)?;
        let parent = whole.as_ref().unwrap_or(&entry.parent);
        self.follow(parent, self.reads_member(entry))
    }

    /// `_checker_bases`: the compiler's word for the base, the last of several
    /// (an intersection of mixins), as `class_inheritance` keeps it; None to
    /// name it from the source.
    fn compiled(
        &self,
        entry: &Deferred,
    ) -> Result<Option<String>, super::reexports::WalkBudgetExceeded> {
        let Some(names) = &entry.compiler else {
            return Ok(None);
        };
        if !names.is_empty() {
            return Ok(names.iter().rfind(|name| **name != entry.child).cloned());
        }
        let own = format!("{}{DOT}", entry.module_qn);
        let name = entry.parent.strip_prefix(&own).unwrap_or(&entry.parent);
        let project_prefix = format!("{}{DOT}", self.project_name);
        if !name.starts_with(&project_prefix) {
            return Ok(Some(externalized(name)));
        }
        // The class pass took it for the project's (`_externalize_deferred`).
        let exported = self.exported_base(entry)?;
        let outside = if exported.starts_with(&project_prefix) {
            &entry.written
        } else {
            &exported
        };
        Ok(Some(externalized(outside)))
    }

    /// The interfaces an `implements` names: all the compiler says, else the
    /// one its name resolves to.
    pub fn interfaces(
        &self,
        entry: &Deferred,
    ) -> Result<Vec<String>, super::reexports::WalkBudgetExceeded> {
        match &entry.compiler {
            Some(names) if !names.is_empty() => Ok(names
                .iter()
                .filter(|name| **name != entry.child)
                .cloned()
                .collect()),
            _ => Ok(self.resolve(entry)?.into_iter().collect()),
        }
    }

    /// The compiler's word for a JS/TS base (`compiled`), else
    /// `_resolve_deferred_parent_qn`'s: the name it takes, or None to keep the
    /// class pass's.
    pub fn resolve(
        &self,
        entry: &Deferred,
    ) -> Result<Option<String>, super::reexports::WalkBudgetExceeded> {
        if let Some(parent) = self.compiled(entry)? {
            return Ok(Some(parent));
        }
        if entry.parent == entry.child {
            return Ok(self.self_edge(entry));
        }
        let held = self.search.base_named(&entry.parent);
        if let Some(held) = held.filter(|held| *held != entry.child) {
            return self.visible_base(entry, held);
        }
        let followed = self.search.base_named(&self.exported_base(entry)?);
        if let Some(followed) = followed.filter(|base| *base != entry.child) {
            return Ok(Some(followed));
        }
        let project_prefix = format!("{}{DOT}", self.project_name);
        let Some(tail) = entry.parent.strip_prefix(&project_prefix) else {
            return Ok(Some(entry.parent.replace(DOUBLE_COLON, ".")));
        };
        let module_prefix = format!("{}{DOT}", entry.module_qn);
        let Some(raw) = entry.parent.strip_prefix(&module_prefix) else {
            return Ok(self.unanchored(entry, tail));
        };
        if let Some(member) = self.namespace_member(raw, entry)? {
            return Ok(Some(member));
        }
        let resolved = self
            .imported_class(&entry.module_qn, raw)
            .or_else(|| self.search.resolve(raw, &entry.module_qn))
            .and_then(|found| self.search.base_named(&found));
        if let Some(resolved) = resolved.filter(|found| *found != entry.child) {
            return Ok(Some(resolved));
        }
        Ok(Some(externalized(raw)))
    }

    /// `_js_visible_base`: the registered base `parent`, but for one another
    /// module keeps to itself, which is a base only under what that module
    /// publishes; None for one it does not.
    fn visible_base(
        &self,
        entry: &Deferred,
        parent: String,
    ) -> Result<Option<String>, super::reexports::WalkBudgetExceeded> {
        if !self.tables.private.contains(&parent)
            || self.tables.declaring_module(&parent) == Some(&entry.module_qn)
        {
            return Ok(Some(parent));
        }
        let published = Walk::exported(self.tables).try_follow_exported(&parent)?;
        Ok(published.and_then(|published| self.search.base_named(&published)))
    }

    /// `js_whole_export`: the binding a module's `module.exports = Base`
    /// names, as the export the walk follows, else the function written
    /// there.
    fn holds(&self, module_qn: &str) -> Option<String> {
        if self.tables.assigns_exports(module_qn) {
            return Some(format!("{module_qn}{DOT}{ASSIGNED}"));
        }
        self.direct_exports
            .get(module_qn)
            .map(|exported| (*exported).to_owned())
    }

    /// `follow_js_whole_export`: the definition a module is as a whole,
    /// through the modules that pass another one on whole.
    fn whole_export(
        &self,
        qualified_name: &str,
    ) -> Result<Option<String>, super::reexports::WalkBudgetExceeded> {
        let mut seen = HashSet::new();
        let mut current = qualified_name.to_owned();
        while let Some(module) = self.tables.js_ts_module(&current) {
            if !seen.insert(module.clone()) {
                break;
            }
            let Some(whole) = self.holds(&module) else {
                return Ok(None);
            };
            current = self.follow(&whole, false)?;
        }
        Ok(self.tables.registry.contains(&current).then_some(current))
    }

    /// `_import_mapped_class`: what a non-empty import map binds the name
    /// to.
    fn imported_class(&self, module_qn: &str, name: &str) -> Option<String> {
        self.mapped(module_qn, name).cloned()
    }

    /// `_resolve_self_edge_parent`: a base the class pass named the class
    /// itself is the written name, when it is one bare name.
    fn self_edge(&self, entry: &Deferred) -> Option<String> {
        let raw = entry
            .parent
            .strip_prefix(&format!("{}{DOT}", entry.module_qn))?;
        (!raw.is_empty() && !raw.contains(DOT)).then(|| externalized(raw))
    }

    /// `_js_ts_namespace_member`: `r.Base` with `r` an import binding is
    /// the member the module `r` names exports, when that is a base.
    fn namespace_member(
        &self,
        raw: &str,
        entry: &Deferred,
    ) -> Result<Option<String>, super::reexports::WalkBudgetExceeded> {
        let Some((head, tail)) = raw.split_once(DOT) else {
            return Ok(None);
        };
        let Some(bound) = self
            .mapped(&entry.module_qn, head)
            .filter(|bound| !bound.is_empty())
        else {
            return Ok(None);
        };
        let candidate = format!("{bound}{DOT}{tail}");
        let reads_member = self.tables.is_member_import(&entry.module_qn, head)
            || self.binds_whole_module(&entry.module_qn, head);
        let member = self.follow(&candidate, reads_member)?;
        let own = member == candidate;
        let base = self.search.base_named(&member);
        Ok(
            base.filter(|base| {
                *base != entry.child && !(own && self.tables.private.contains(base))
            }),
        )
    }

    /// `_resolve_unanchored_project_parent`, by what the packages' import maps
    /// bind.
    fn unanchored(&self, entry: &Deferred, tail: &str) -> Option<String> {
        let exposes = |package_qn: &str, simple: &str, class_qn: &str| {
            let imports = self.tables.imports.get(package_qn);
            imports.is_some_and(|imports| exposes(imports.iter(), simple, class_qn))
        };
        self.search
            .unanchored(&entry.parent, &entry.child, tail, exposes)
    }
}

/// `_externalize_written_base`: a global class's name under `builtin.`,
/// any other as written.
fn externalized(raw: &str) -> String {
    if GLOBAL_CLASSES.contains(&raw) {
        format!("{BUILTIN}{DOT}{raw}")
    } else {
        raw.replace(DOUBLE_COLON, ".")
    }
}
