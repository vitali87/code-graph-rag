//! What a call's receiver is, by which an answer is turned down, or a search
//! by the name alone not made: a module or a class outside the project, a
//! value of a builtin, a class that lacks the member.

use std::collections::HashSet;

use super::callers::RECEIVERS;
use super::classes::Hit;
use super::resolver::{Resolver, Site};
use super::text::{joined, own_name, without_none, DOT};
use crate::engine::merge::registry::last_part;
use crate::engine::merge::Label;
use crate::engine::py::types::annotations::is_identifier;
use crate::engine::py::types::lookups::head_of;

/// What a list's type starts with, with its element's
/// (`cs.PY_LIST_TYPE_PREFIX`).
const LIST_OF: &str = "list[";
const ARGUMENTS: char = '[';
/// The types no class of the project has the members of
/// (`cs.PY_BUILTIN_VALUE_TYPES`).
const BUILTINS: [&str; 8] = [
    "str", "dict", "list", "set", "tuple", "int", "float", "bytes",
];
/// What an instance is reached by in any language (`cs.SELF_RECEIVER_KEYWORDS`).
const INSTANCES: [&str; 3] = ["self", "cls", "this"];
const PATH: &str = "::";

impl<'f> Resolver<'f> {
    fn is_name(&self, text: &str) -> bool {
        is_identifier(text, self.view().interpreter)
    }

    /// `_registered_class_qn`: a name as it is registered, with the project's
    /// before it if it has to be.
    fn registered(&self, name: &str, module_qn: &str) -> Option<String> {
        let inside = || joined(head_of(module_qn), name);
        let names = [name.to_owned(), inside()];
        names.into_iter().find(|name| self.view().contains(name))
    }

    // Before the search by imports.

    /// `_typed_receiver_lacks_method`: whether the class its receiver has for
    /// sure has no such method.
    pub fn lacks_method(&self, site: &Site<'_>) -> bool {
        let Some((found, method)) = site.typed_receiver() else {
            return false;
        };
        let class = self.class_of_type(found, site.module_qn);
        let class = class.and_then(|class| self.registered(&class, site.module_qn));
        let Some(class) = class.filter(|class| self.view().is_class(class)) else {
            return false;
        };
        if self.classes().member(&class, method).is_some() {
            return false;
        }
        let named = last_part(without_none(found));
        let methods = self.names().methods_named(named, method);
        let mut methods = methods.into_iter();
        !methods.any(|method| self.is_class_method_in(method, site.module_qn))
    }

    /// `_is_class_method_defined_in`: whether a method is of a class that the
    /// module itself holds.
    fn is_class_method_in(&self, method_qn: &str, module_qn: &str) -> bool {
        let view = self.view();
        let Some((owner, _)) = method_qn.rsplit_once(DOT) else {
            return false;
        };
        let inside = owner.strip_prefix(module_qn);
        let inside = inside.is_some_and(|inside| inside.starts_with(DOT));
        let mut around = std::iter::successors(Some(owner), |name| {
            name.rsplit_once(DOT).map(|(outer, _)| outer)
        });
        around.next();
        let mut between = around.take_while(|outer| outer.len() > module_qn.len());
        inside
            && view.is_class(owner)
            && between.all(|outer| !view.has_module(outer) && view.contains(outer))
    }

    /// Everything an import binds `name` to in the module.
    fn bound_to<'s>(&'s self, module_qn: &str, name: &str) -> Vec<&'s str> {
        let Some(target) = self.view().imported(module_qn, name) else {
            return Vec::new();
        };
        let rebound = self.view().linked.tables.rebound(module_qn);
        let rebound = rebound.and_then(|rebound| rebound.get(name));
        let others = rebound.into_iter().flatten().map(String::as_str);
        std::iter::once(target).chain(others).collect()
    }

    /// `_receiver_is_external_python_module`.
    pub fn is_foreign_module(&self, site: &Site<'_>) -> bool {
        let head = head_of(site.name);
        if !site.name.contains(DOT) || site.types.contains_key(head) {
            return false;
        }
        let bound = self.bound_to(site.module_qn, head);
        let is_outside = |target: &&str| self.is_outside(target, site);
        !bound.is_empty() && bound.iter().all(is_outside)
    }

    /// `_import_target_is_external`.
    fn is_outside(&self, target: &str, site: &Site<'_>) -> bool {
        let project = head_of(site.module_qn);
        if head_of(target) == project
            || self.registered(target, site.module_qn).is_some()
            || self.names().is_namespace(&joined(project, target))
        {
            return false;
        }
        let member = site.name.split_once(DOT).map_or("", |(_, member)| member);
        let written = joined(last_part(target), member);
        !self.names().any_ends_with(own_name(site.name), &written)
    }

    /// `_receiver_is_python_builtin_value`.
    pub fn is_builtin_value(&self, site: &Site<'_>) -> bool {
        let receiver = site.name.rsplit_once(DOT).map(|(receiver, _)| receiver);
        let receiver = receiver.filter(|receiver| !receiver.is_empty() && !site.constructs);
        let Some(receiver) = receiver else {
            return false;
        };
        let Some(found) = site.types.get(receiver) else {
            return self.infer.is_literal(receiver);
        };
        if found.starts_with(LIST_OF) {
            return true;
        }
        let found = found.split(ARGUMENTS).next().unwrap_or(found);
        // `module_binds_name`: `dict` may be a name of the module's own.
        let is_rebound = self.view().target(site.module_qn, found).is_some()
            || self.view().contains(&joined(site.module_qn, found));
        BUILTINS.contains(&found) && !is_rebound
    }

    // Before the search by the name alone.

    /// `_resolve_external_target`: whether the name is that of something the
    /// project does not hold.
    pub fn leads_outside(&self, site: &Site<'_>) -> bool {
        let module_qn = site.module_qn;
        let project = head_of(module_qn);
        if !site.name.contains(DOT) {
            // `_is_external_import`.
            let target = self.view().imported(module_qn, site.name);
            return target.is_some_and(|target| {
                target.contains(DOT)
                    && !target.contains(PATH)
                    && head_of(target) != project
                    && !self.view().contains(&joined(project, target))
            });
        }
        // `_receiver_type_is_external`.
        let Some((found, _)) = site.typed_receiver() else {
            return false;
        };
        let class = self.class_of_type(found, module_qn);
        class.is_none_or(|class| {
            head_of(&class) != project && self.registered(&class, module_qn).is_none()
        })
    }

    /// `_untyped_receiver_guess_is_ambiguous`: whether nothing says what the
    /// receiver is and several definitions have the name.
    pub fn is_ambiguous(&self, site: &Site<'_>) -> bool {
        let Some((receiver, _)) = site.name.rsplit_once(DOT) else {
            return false;
        };
        let head = head_of(site.name);
        let is_own = RECEIVERS.contains(&head);
        if site.constructs || !self.is_name(head) || is_own && receiver == head {
            return false;
        }
        // `_receiver_is_bound`.
        let is_bound = site.types.contains_key(receiver)
            || !is_own
                && (site.types.contains_key(head)
                    || self.view().target(site.module_qn, head).is_some());
        !is_bound
            && self.names().candidates(site.name).len() > 1
            && (is_own || self.namespace(head, site.module_qn).is_none())
    }

    /// `_python_imported_functions`: the functions `module.name` may be.
    pub fn imported_functions(&self, site: &Site<'_>) -> HashSet<String> {
        let Some((head, member)) = site.name.split_once(DOT) else {
            return HashSet::new();
        };
        if !self.is_name(member) || site.types.contains_key(head) {
            return HashSet::new();
        }
        let module_qn = site.module_qn;
        let package = module_qn
            .rsplit_once(DOT)
            .map_or(module_qn, |(package, _)| package);
        let module = |bound: &str| {
            // `_python_imported_module`.
            let inside = [package, head_of(module_qn)].map(|around| joined(around, bound));
            let names = std::iter::once(bound.to_owned()).chain(inside);
            names.into_iter().find(|name| self.view().has_module(name))
        };
        let bound = self.bound_to(module_qn, head).into_iter();
        let found = bound
            .filter_map(module)
            .filter_map(|owner| self.callees.imports.follow(&joined(&owner, member)));
        found
            .filter(|function| self.view().is(function, Label::Function))
            .collect()
    }

    // After it.

    /// `_reject_class_via_value_receiver`: a class that is found as a member
    /// of a value is none of its, unless the value is a class or a module that
    /// has one of the name.
    pub fn through_its_receiver(&self, hit: Hit<'f>, site: &Site<'_>) -> Option<Hit<'f>> {
        let receiver = site.name.rsplit_once(DOT);
        let receiver = receiver.filter(|(receiver, _)| !receiver.contains(PATH));
        let Some((receiver, member)) = receiver.filter(|_| hit.is(Label::Class)) else {
            return Some(hit);
        };
        if self.names_its_owner(receiver, &hit.qualified_name, site) {
            return Some(hit);
        }
        // `_nested_class_under_receiver`.
        let owner = self.full_name(receiver, site.module_qn)?;
        let is_class = self.view().is_class(&owner);
        is_class
            .then(|| self.classes().nested_class(&owner, member))
            .flatten()
    }

    /// A dotted receiver from the class or the namespace its first name is.
    fn full_name(&self, receiver: &str, module_qn: &str) -> Option<String> {
        let head = head_of(receiver);
        let base = self.is_name(head).then(|| self.namespace(head, module_qn));
        Some(base.flatten()? + &receiver[head.len()..])
    }

    /// `_receiver_names_a_type_or_module`.
    fn names_its_owner(&self, receiver: &str, class_qn: &str, site: &Site<'_>) -> bool {
        if self.is_name(receiver) && self.is_class_of(receiver, class_qn, site) {
            return true;
        }
        let Some(owner) = self.full_name(receiver, site.module_qn) else {
            return false;
        };
        if self.view().is_class(&owner) {
            return self.classes().is_nested_in(class_qn, &owner);
        }
        self.names().is_namespace(&owner)
    }

    /// `_receiver_owns_nested_class`: whether the class is in that of the
    /// instance `name` holds.
    fn is_class_of(&self, name: &str, class_qn: &str, site: &Site<'_>) -> bool {
        let classes = self.classes();
        let around = site.class.filter(|_| INSTANCES.contains(&name));
        if around.is_some_and(|around| classes.is_nested_in(class_qn, around)) {
            return true;
        }
        let held = site.types.get(name).filter(|held| !held.is_empty());
        let held = held.and_then(|held| {
            let view = self.view();
            view.registered_class_named(without_none(held), site.module_qn)
        });
        held.is_some_and(|held| {
            self.view().is_class(&held) && classes.is_nested_in(class_qn, &held)
        })
    }

    /// `_receiver_base_qn`: the class or the namespace that `name` is in the
    /// module.
    fn namespace(&self, name: &str, module_qn: &str) -> Option<String> {
        let view = self.view();
        let class = view.registered_class_named(name, module_qn);
        if let Some(class) = class.filter(|class| view.is_class(class)) {
            return Some(class);
        }
        let Some(imported) = view.target(module_qn, name) else {
            return self.aliased_class(name, module_qn);
        };
        if self.names().is_namespace(imported) {
            return Some(imported.to_owned());
        }
        let (owner, name) = imported.rsplit_once(DOT)?;
        self.aliased_class(name, owner)
    }

    /// `_class_bound_by_module_alias`: the class `name = Other` makes `name`
    /// another name of.
    fn aliased_class(&self, name: &str, module_qn: &str) -> Option<String> {
        let aliases = self.aliases_in(module_qn);
        let target = aliases.get(name)?.as_deref()?;
        let class = self.view().registered_class_named(target, module_qn);
        class.filter(|class| self.view().is_class(class))
    }
}
