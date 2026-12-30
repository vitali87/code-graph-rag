//! The class a type's text names and the member a class holds, as the
//! getter reads ask them of the resolver (`call_resolver.py`:
//! `_resolve_class_qn_from_type`, `_try_resolve_method`,
//! `_resolve_inherited_method`), and the accessors among a member's
//! definitions (`FunctionRegistryTrie.variants` and its marks).

use std::collections::{HashSet, VecDeque};

use super::nodes::DOT;
use super::types::{member_of, Typer};
use super::view::{Marks, View};
use crate::engine::ignore::python_str::strip;
use crate::engine::merge::registry::last_part;

/// Between a union's members, and the member that says a value may be none
/// (`cs.PY_UNION_SEPARATOR`, `cs.PY_NONE`): the resolver reads every
/// language's types by one rule.
const UNION: char = '|';
const NONE: &str = "None";

/// `_strip_optional`: `X | None` as `X`, any other union as it is written.
fn without_none(written: &str) -> &str {
    if !written.contains(UNION) {
        return written;
    }
    let mut members = written
        .split(UNION)
        .map(strip)
        .filter(|member| !member.is_empty() && *member != NONE);
    match (members.next(), members.next()) {
        (Some(only), None) => only,
        _ => written,
    }
}

impl<'a> View<'a> {
    /// `resolve_class_name` for a name the module does not import: the
    /// definition of the name in the module or a package around it, else
    /// one found by the name alone, the module's own before another's. Of
    /// any kind, and of the family's languages alone (`is_nameable`).
    fn nearest_definition(&self, name: &str, module_qn: &str) -> Option<String> {
        let registry = &self.index.registry;
        let is_own = |qualified_name: &str| registry.label(qualified_name).is_some();
        let mut around = Some(module_qn);
        while let Some(package) = around {
            let candidate = member_of(package, name);
            if is_own(&candidate) {
                return Some(candidate);
            }
            around = package.rfind(DOT).map(|at| &package[..at]);
        }
        let found = || {
            registry
                .named(name)
                .filter(|found| last_part(found) == name && is_own(found))
        };
        let within = member_of(module_qn, "");
        found()
            .filter(|found| found.starts_with(&within))
            .min_by_key(|found| found.chars().count())
            .or_else(|| found().next())
            .cloned()
    }

    /// The accessors and the static members among the definitions that share
    /// a member's natural name, in the order `variants` gives them. A name
    /// only another language's definition holds has no mark here.
    pub fn variants(&self, natural: &'a str) -> Vec<(&'a str, Marks)> {
        let registry = &self.index.registry;
        let own = registry.label(natural).map(|_| natural);
        let mut found: Vec<&str> = own
            .into_iter()
            .chain(registry.js_ts_variants(natural))
            .collect();
        if found.is_empty() {
            found.push(natural);
        }
        found
            .into_iter()
            .map(|name| (name, self.marks.get(name).copied().unwrap_or_default()))
            .collect()
    }
}

impl Typer<'_, '_> {
    /// `_resolve_class_qn_from_type`: what a type's text names in the file's
    /// module, of any kind.
    pub fn type_named(self, written: &str) -> Option<String> {
        let written = without_none(written);
        let (view, module_qn) = (self.view, self.module_qn());
        let found = if written.contains(DOT) {
            self.reexported(written, false)
        } else if let Some(target) = view.imported(module_qn, written) {
            self.reexported(target, view.is_member_import(module_qn, written))
        } else {
            view.nearest_definition(written, module_qn)
        };
        found.filter(|found| !found.is_empty())
    }

    /// `_follow_reexports`: the definition of the name, or where the modules
    /// that pass it on lead.
    fn reexported(self, qualified_name: &str, member: bool) -> Option<String> {
        if self.view.is_registered(qualified_name) {
            return Some(qualified_name.to_owned());
        }
        self.followed(qualified_name, member, false)
    }

    /// `_try_resolve_method`: the class's member of the name, or the nearest
    /// one it inherits.
    pub fn member(self, class_qn: &str, name: &str) -> Option<String> {
        Some(member_of(class_qn, name))
            .filter(|own| self.view.is_registered(own))
            .or_else(|| self.inherited_member(class_qn, name))
    }

    /// `_resolve_inherited_method`: the member of the name of the nearest
    /// class above, each class's bases in the order it names them.
    pub fn inherited_member(self, class_qn: &str, name: &str) -> Option<String> {
        let parents = &self.view.index.parents;
        let mut waiting: VecDeque<&str> =
            parents.get(class_qn)?.iter().map(String::as_str).collect();
        let mut seen: HashSet<&str> = waiting.iter().copied().collect();
        while let Some(parent) = waiting.pop_front() {
            let parent = self.reexported(parent, false)?;
            let member = member_of(&parent, name);
            if self.view.is_registered(&member) {
                return Some(member);
            }
            for above in parents.get(&parent).into_iter().flatten() {
                if seen.insert(above) {
                    waiting.push_back(above);
                }
            }
        }
        None
    }
}
