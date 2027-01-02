//! How a base a class writes is searched among the types of the project, for
//! every language that names one by the packages around it
//! (`resolve_class_name` in `codebase_rag/parsers/py/utils.py` and the
//! registry's half of `resolve_deferred_inherits` in
//! `codebase_rag/parsers/class_ingest/mixin.py`): the module and each package
//! around it, then by its simple name, and a name whose path the project
//! spells otherwise by its unique suffix.

use std::collections::{BTreeSet, HashMap, HashSet};

use super::merge::registry::{container_of, last_part};
use super::merge::Registry;

const DOT: char = '.';
/// What a module's star imports are held under (`cs.GLOB_ALL`).
const WILDCARD: char = '*';
/// The type declarations a package's re-export can be
/// (`_resolve_unanchored_project_parent`).
const TYPE_DECLARATIONS: [&str; 3] = ["Class", "Interface", "Enum"];

/// A definition of another language a base may name: its name, its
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

/// The registry as a base is searched in: the language's own definitions
/// registered so far, and other languages' from the files walked before
/// `walk_index` (every one, at stage 6).
pub struct Search<'a> {
    pub registry: &'a Registry,
    pub others: &'a Others,
    pub walk_index: usize,
    /// What a base of the language can be (`base_target_kinds`), as Python
    /// spells the labels; None for a search that takes any definition.
    pub kinds: Option<&'a [&'a str]>,
}

impl Search<'_> {
    /// `function_registry.get(qn)`, as Python spells it: a definition of the
    /// language's, a held name's at stage 6, another language's from a file
    /// walked before.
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

    /// `kinds is None or function_registry.get(qn) in kinds`.
    pub fn is_base(&self, qualified_name: &str) -> bool {
        self.kinds.is_none_or(|kinds| {
            self.label(qualified_name)
                .is_some_and(|label| kinds.contains(&label))
        })
    }

    /// `_base_named`: the registered base `qualified_name` names in the
    /// language. One that only another language's definition holds names the
    /// first base of the language's own that took its `@line` beside it, if
    /// any (issue #4322).
    pub fn base_named(&self, qualified_name: &str) -> Option<String> {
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
            .variants(qualified_name)
            .into_iter()
            .find(|own| self.is_base(own))
            .map(str::to_owned)
    }

    /// `is_base` for a name found around the module, not written for it: one
    /// another language only holds (`Registry::held`) is no base here, and
    /// `others` has those Python's `is_nameable` lets through.
    pub fn is_nameable_base(&self, qualified_name: &str) -> bool {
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

    /// `resolve_class_name`'s registry tiers, by the kinds a base can be: the
    /// module and each package around it, then the name search.
    pub fn resolve(&self, name: &str, module_qn: &str) -> Option<String> {
        self.around(name, module_qn)
            .or_else(|| self.by_simple_name(name, module_qn, false))
    }

    /// `_class_in_module_or_enclosing_package`.
    pub fn around(&self, name: &str, module_qn: &str) -> Option<String> {
        let containers = std::iter::successors(Some(module_qn), |container| {
            let outer = container_of(container);
            (outer != *container).then_some(outer)
        });
        containers
            .map(|container| format!("{container}{DOT}{name}"))
            .find(|candidate| self.is_nameable_base(candidate))
    }

    /// `_class_by_simple_name`.
    pub fn by_simple_name(
        &self,
        name: &str,
        module_qn: &str,
        same_module_only: bool,
    ) -> Option<String> {
        let wanted: Vec<&str> = name.split(DOT).collect();
        let matches: Vec<&str> = self
            .ending_with(name)
            .into_iter()
            .filter(|qn| self.is_base(qn) && ends_with_segments(qn, &wanted))
            .collect();
        let prefix = format!("{module_qn}{DOT}");
        let same_module = matches
            .iter()
            .filter(|qn| qn.starts_with(&prefix))
            .min_by_key(|qn| qn.chars().count());
        let first = matches.first().filter(|_| !same_module_only);
        same_module.or(first).map(|qn| (*qn).to_owned())
    }

    /// `_resolve_unanchored_project_parent`: the base `parent`, `tail` below
    /// the project's name, of the class `child`, when its import spells it by
    /// another path than the project: matched by its unique suffix, or by a
    /// unique type under its package that `exposes(package, simple name,
    /// type)` says the package has.
    pub fn unanchored(
        &self,
        parent: &str,
        child: &str,
        tail: &str,
        exposes: impl Fn(&str, &str, &str) -> bool,
    ) -> Option<String> {
        let simple = last_part(tail);
        let suffix = format!("{DOT}{tail}");
        let candidates = self.ending_with(simple);
        let matches: HashSet<&str> = candidates
            .iter()
            .copied()
            .filter(|qn| qn.ends_with(&suffix) && *qn != child && self.is_base(qn))
            .collect();
        if matches.len() == 1 {
            return matches.into_iter().next().map(str::to_owned);
        }
        let package_qn = container_of(parent);
        let package_prefix = format!("{package_qn}{DOT}");
        let exposed: HashSet<&str> = candidates
            .into_iter()
            .filter(|qn| {
                qn.starts_with(&package_prefix)
                    && *qn != child
                    && self
                        .label(qn)
                        .is_some_and(|label| TYPE_DECLARATIONS.contains(&label))
                    && exposes(package_qn, simple, qn)
            })
            .collect();
        if exposed.len() == 1 {
            return exposed.into_iter().next().map(str::to_owned);
        }
        None
    }
}

/// `_package_exposes`, by the import map of the package, `imports`: whether it
/// binds `simple` to `class_qn`, or star-imports the module that has it.
pub fn exposes<'i>(
    imports: impl IntoIterator<Item = &'i (String, String)>,
    simple: &str,
    class_qn: &str,
) -> bool {
    let member = format!("{DOT}{simple}");
    let module_qn = class_qn.strip_suffix(&member);
    imports.into_iter().any(|(key, target)| {
        (key == simple && target == class_qn)
            || (key.starts_with(WILDCARD) && module_qn == Some(target.as_str()))
    })
}

/// `_ends_with_segments`.
fn ends_with_segments(qualified_name: &str, wanted: &[&str]) -> bool {
    let parts: Vec<&str> = qualified_name.split(DOT).collect();
    parts.len() >= wanted.len() && parts[parts.len() - wanted.len()..] == *wanted
}
