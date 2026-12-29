//! The class a type's text names and the member a class holds, as the
//! getter reads ask them of the resolver (`call_resolver.py`:
//! `_resolve_class_qn_from_type`, `_try_resolve_method`,
//! `_resolve_inherited_method`), and the accessors among a member's
//! definitions (`FunctionRegistryTrie.variants` and its marks).

use std::collections::{HashSet, VecDeque};

use super::nodes::DOT;
use super::types::{member_of, Typer, RECEIVER_CLASS, RECEIVER_INSTANCE};
use super::view::{Marks, View};
use crate::engine::ignore::python_str::strip;
use crate::engine::merge::registry::last_part;
use crate::engine::merge::Label;

/// Between a union's members, and the member that says a value may be none
/// (`cs.PY_UNION_SEPARATOR`, `cs.PY_NONE`): the resolver reads every
/// language's types by one rule.
const UNION: char = '|';
const NONE: &str = "None";
const PATH: &str = "::";

/// The first segment of a qualified name, a project's.
pub fn project_of(qualified_name: &str) -> &str {
    qualified_name
        .split_once(DOT)
        .map_or(qualified_name, |(project, _)| project)
}

/// `_strip_optional`: `X | None` as `X`, any other union as it is written.
pub fn without_none(written: &str) -> &str {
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
    pub fn nearest_definition(&self, name: &str, module_qn: &str) -> Option<String> {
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
        let ending = member_of("", name);
        let found = || {
            registry
                .named(last_part(name))
                .filter(|found| found.ends_with(&ending) && is_own(found))
        };
        let within = member_of(module_qn, "");
        found()
            .filter(|found| found.starts_with(&within))
            .min_by_key(|found| found.chars().count())
            .or_else(|| found().next())
            .cloned()
    }

    /// `resolve_class_name`: what the module imports as the name when that is
    /// a definition, else `nearest_definition`.
    pub fn definition_named(&self, name: &str, module_qn: &str) -> Option<String> {
        self.imported(module_qn, name)
            .filter(|target| self.is_registered(target))
            .cloned()
            .or_else(|| self.nearest_definition(name, module_qn))
    }

    /// `_follow_reexports`: the definition of the name, or where the JS/TS
    /// module it is a name of leads, any other name as it is; None when the
    /// lookup gives up.
    pub fn reexported(&self, qualified_name: &str, member: bool) -> Option<String> {
        let is_export = !self.is_registered(qualified_name)
            && qualified_name
                .rfind(DOT)
                .is_some_and(|at| self.js_ts_module(&qualified_name[..at]).is_some());
        if is_export {
            self.followed(qualified_name, member, false)
        } else {
            Some(qualified_name.to_owned())
        }
    }

    /// The accessors and the static members among the definitions that share
    /// a member's natural name, in the order `variants` gives them. A name
    /// only another language's definition holds has no mark here.
    pub fn variants<'q>(&self, natural: &'q str) -> Vec<(&'q str, Marks)>
    where
        'a: 'q,
    {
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
            .map(|name| (name, self.marks_of(name)))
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

    /// `View::reexported`; None costs the caller its answer.
    pub fn reexported(self, qualified_name: &str, member: bool) -> Option<String> {
        self.noted(self.view.reexported(qualified_name, member))
    }

    /// `follow_js_whole_export`: the definition a module is as a whole,
    /// through the modules that pass another one on whole.
    pub fn whole_export(self, target: &str) -> Option<String> {
        let mut seen = HashSet::new();
        let mut current = target.to_owned();
        while let Some(module) = self.view.js_ts_module(&current) {
            if !seen.insert(module.clone()) {
                break;
            }
            let whole = self.view.whole_export(&module)?;
            current = self.followed(&whole, false, false)?;
        }
        Some(current).filter(|found| self.view.is_registered(found))
    }

    /// `_is_external_import`: whether the file imports the name from outside
    /// the project.
    pub fn names_external(self, name: &str) -> bool {
        let (view, module_qn) = (self.view, self.module_qn());
        let Some(target) = view.imported(module_qn, name) else {
            return false;
        };
        let project = project_of(module_qn);
        !target.is_empty()
            && !view.is_bare_import(module_qn, name)
            && !target.contains(PATH)
            && project_of(target) != project
            && !view.is_registered(&member_of(project, target))
    }

    /// `_js_return_class`: the registered class a callable hands back, or the
    /// marker of the receiver.
    pub fn result_class(self, callable: &str, is_static: bool, awaited: bool) -> Option<String> {
        self.returned_class(self.callable_result(callable, is_static, awaited)?)
    }

    /// `js_returned_class`: the same of what a callable was found to return.
    pub fn returned_class(self, returned: String) -> Option<String> {
        if [RECEIVER_INSTANCE, RECEIVER_CLASS].contains(&returned.as_str()) {
            return Some(returned);
        }
        if !returned.contains(DOT) {
            return None;
        }
        self.reexported(&returned, false)
            .filter(|class| self.view.label(class) == Some(Label::Class))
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
