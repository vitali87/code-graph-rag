//! A JS/TS class's bases as the class pass and stage 6 name them
//! (`resolve_class_name` and `resolve_deferred_inherits` in
//! `codebase_rag/parsers/class_ingest/`).
//!
//! The class pass names each base the module's imports do not bind by the
//! registry as the walk left it (`Search::resolve`): the module and each
//! package around it, then the name search, by the kinds a JS/TS base can
//! be (a type, or an ES5 constructor function), the definitions outside
//! JS/TS that Python takes included from the files walked before; else the name under
//! the module. Stage 6 names each `extends` again against the whole
//! registry (`Deferred`): a registered base stays, one a barrel re-exports
//! is followed to its definition (`reexports`), an imported name the
//! project declares under another path is matched by its suffix, a
//! namespace import's member is followed, a module-anchored guess is
//! searched again, and one that resolves nowhere is the written name, a
//! global class's under `builtin.`. The answer replaces the guess at its
//! place in the class's parents.

use std::collections::{BTreeSet, HashMap, HashSet};

use super::reexports::{Members, Tables, Walk};
use super::tables::ASSIGNED;
use crate::engine::merge::registry::last_part;
use crate::engine::merge::Registry;

const DOT: char = '.';
/// A C++ or Rust path's separator (`cs.SEPARATOR_DOUBLE_COLON`).
const DOUBLE_COLON: &str = "::";
/// What a module's star imports are held under (`cs.GLOB_ALL`).
const WILDCARD: char = '*';
/// Where a global class's base is held (`cs.BUILTIN_PREFIX`).
pub const BUILTIN: &str = "builtin";
/// What a JS/TS base can be (`_TYPE_OR_CONSTRUCTOR_KINDS`): a type, or an
/// ES5 constructor function.
pub const BASE_LABELS: [&str; 6] = ["Class", "Interface", "Enum", "Type", "Union", "Function"];
/// The type declarations a package's re-export can be
/// (`_resolve_unanchored_project_parent`).
const TYPE_DECLARATIONS: [&str; 3] = ["Class", "Interface", "Enum"];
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

/// A definition of another language a JS/TS base may name: its name, its
/// label as Python spells it, the walk index of its file, and the simple
/// names it is found by.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Other {
    pub qualified_name: String,
    pub label: String,
    pub walk_index: usize,
    pub names: Vec<String>,
}

/// Other languages' definitions a base may name, by simple name.
#[derive(Debug, Default)]
pub struct Others {
    by_name: HashMap<String, Vec<(usize, String)>>,
    found: HashMap<String, (usize, String)>,
}

impl Others {
    pub fn new(found: Vec<Other>) -> Others {
        let mut others = Others::default();
        for other in found {
            for name in other.names {
                others
                    .by_name
                    .entry(name)
                    .or_default()
                    .push((other.walk_index, other.qualified_name.clone()));
            }
            others
                .found
                .insert(other.qualified_name, (other.walk_index, other.label));
        }
        others
    }
}

/// The registry as a base is searched in: the JS/TS definitions registered
/// so far, and other languages' from the files walked before `walk_index`
/// (every one, at stage 6).
pub struct Search<'a> {
    pub registry: &'a Registry,
    pub others: &'a Others,
    pub walk_index: usize,
}

impl Search<'_> {
    /// `function_registry.get(qn)`, as Python spells it: a JS/TS
    /// definition's, a held name's at stage 6, another language's from a
    /// file walked before.
    fn label(&self, qualified_name: &str) -> Option<&str> {
        let label = if self.walk_index == usize::MAX {
            self.registry.entry(qualified_name)
        } else {
            self.registry.label(qualified_name)
        };
        if let Some(label) = label {
            return Some(label.name());
        }
        self.others
            .found
            .get(qualified_name)
            .filter(|(walked, _)| *walked < self.walk_index)
            .map(|(_, label)| label.as_str())
    }

    /// `function_registry.get(qn) in kinds`.
    fn is_base(&self, qualified_name: &str) -> bool {
        self.label(qualified_name)
            .is_some_and(|label| BASE_LABELS.contains(&label))
    }

    /// `_base_named`: the registered base `qualified_name` names in JS/TS. One
    /// that only another language's definition holds names the first JS/TS
    /// base that took its `@line` beside it, if any (issue #4322).
    fn base_named(&self, qualified_name: &str) -> Option<String> {
        let foreign = self.registry.is_held(qualified_name)
            && self.registry.label(qualified_name).is_none()
            && self.registry.twin(qualified_name).is_none()
            && !self.others.found.contains_key(qualified_name);
        if !foreign {
            return self
                .is_base(qualified_name)
                .then(|| qualified_name.to_owned());
        }
        self.registry
            .js_ts_variants(qualified_name)
            .into_iter()
            .find(|own| self.is_base(own))
            .map(str::to_owned)
    }

    /// `is_base` for a name found around the module, not written for it: one
    /// another language only holds (`Registry::held`) is no JS/TS base, and
    /// `others` has those Python's `is_nameable` lets through.
    fn is_nameable_base(&self, qualified_name: &str) -> bool {
        (self.registry.label(qualified_name).is_some()
            || self.others.found.contains_key(qualified_name))
            && self.is_base(qualified_name)
    }

    /// `simple_name_lookup[name]`, sorted; None when no one has the key.
    fn named(&self, name: &str) -> Option<BTreeSet<&str>> {
        let mut found: BTreeSet<&str> = self.registry.named(name).map(String::as_str).collect();
        if let Some(others) = self.others.by_name.get(name) {
            found.extend(
                others
                    .iter()
                    .filter(|(walked, _)| *walked < self.walk_index)
                    .map(|(_, qn)| qn.as_str()),
            );
        }
        (!found.is_empty()).then_some(found)
    }

    /// `find_ending_with(suffix)`.
    fn ending_with(&self, suffix: &str) -> Vec<&str> {
        if let Some(found) = self.named(suffix) {
            return found.into_iter().collect();
        }
        let Some(at) = suffix.rfind(DOT) else {
            return Vec::new();
        };
        let pattern = format!("{DOT}{suffix}");
        self.named(&suffix[at + 1..])
            .into_iter()
            .flatten()
            .filter(|qn| self.label(qn).is_some() && qn.ends_with(&pattern))
            .collect()
    }

    /// `resolve_class_name`'s registry tiers, by the kinds a JS/TS base can
    /// be: the module and each package around it, then the name search.
    pub fn resolve(&self, name: &str, module_qn: &str) -> Option<String> {
        let same_module = format!("{module_qn}{DOT}{name}");
        if self.is_nameable_base(&same_module) {
            return Some(same_module);
        }
        let parts: Vec<&str> = module_qn.split(DOT).collect();
        for end in (1..parts.len()).rev() {
            let candidate = format!("{}{DOT}{name}", parts[..end].join("."));
            if self.is_nameable_base(&candidate) {
                return Some(candidate);
            }
        }
        self.by_simple_name(name, module_qn)
    }

    /// `_class_by_simple_name`.
    fn by_simple_name(&self, name: &str, module_qn: &str) -> Option<String> {
        let matches: Vec<&str> = self
            .ending_with(name)
            .into_iter()
            .filter(|qn| self.is_base(qn))
            .collect();
        let wanted: Vec<&str> = name.split(DOT).collect();
        let prefix = format!("{module_qn}{DOT}");
        let same_module = matches
            .iter()
            .filter(|qn| qn.starts_with(&prefix) && ends_with_segments(qn, &wanted))
            .min_by_key(|qn| qn.chars().count());
        if let Some(found) = same_module {
            return Some((*found).to_owned());
        }
        matches
            .into_iter()
            .find(|qn| ends_with_segments(qn, &wanted))
            .map(str::to_owned)
    }
}

/// `_ends_with_segments`.
fn ends_with_segments(qualified_name: &str, wanted: &[&str]) -> bool {
    let parts: Vec<&str> = qualified_name.split(DOT).collect();
    parts.len() >= wanted.len() && parts[parts.len() - wanted.len()..] == *wanted
}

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

    /// `_resolve_unanchored_project_parent`: a project name its import
    /// spells by another path, matched by its unique suffix, or by a unique
    /// type its package exposes.
    fn unanchored(&self, entry: &Deferred, tail: &str) -> Option<String> {
        let simple = last_part(tail);
        let suffix = format!("{DOT}{tail}");
        let candidates = self.search.ending_with(simple);
        let matches: HashSet<&str> = candidates
            .iter()
            .copied()
            .filter(|qn| qn.ends_with(&suffix) && *qn != entry.child && self.search.is_base(qn))
            .collect();
        if matches.len() == 1 {
            return matches.into_iter().next().map(str::to_owned);
        }
        let package_qn = entry
            .parent
            .rfind(DOT)
            .map_or(entry.parent.as_str(), |at| &entry.parent[..at]);
        let package_prefix = format!("{package_qn}{DOT}");
        let exposed: HashSet<&str> = candidates
            .into_iter()
            .filter(|qn| {
                qn.starts_with(&package_prefix)
                    && *qn != entry.child
                    && self
                        .search
                        .label(qn)
                        .is_some_and(|label| TYPE_DECLARATIONS.contains(&label))
                    && self.exposes(package_qn, simple, qn)
            })
            .collect();
        if exposed.len() == 1 {
            return exposed.into_iter().next().map(str::to_owned);
        }
        None
    }

    /// `_package_exposes`.
    fn exposes(&self, package_qn: &str, simple: &str, class_qn: &str) -> bool {
        let Some(imports) = self
            .tables
            .imports
            .get(package_qn)
            .filter(|imports| !imports.is_empty())
        else {
            return false;
        };
        let member = format!("{DOT}{simple}");
        imports.iter().any(|(key, target)| {
            (key == simple && target == class_qn)
                || (key.starts_with(WILDCARD) && class_qn == format!("{target}{member}"))
        })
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
