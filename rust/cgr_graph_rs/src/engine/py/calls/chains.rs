//! Calls of what another call, an operator or `super` gives.

use super::classes::Hit;
use super::resolver::{Resolver, Said, Site};
use super::text::{called, chain, is_method_chain, joined, last_member, CLOSE, DOT, OPEN};
use crate::engine::ignore::python_str::strip;
use crate::engine::js_ts::extras::natural_qn;
use crate::engine::merge::Label;
use crate::engine::py::types::infer::Work;

const SUPER: &str = "super";
/// What `super` on its own is taken to call (`cs.KEYWORD_CONSTRUCTOR`).
const CONSTRUCTOR: &str = "constructor";
/// What a callee ends before.
const ARGUMENTS: [char; 2] = ['<', OPEN];
const PATH: &str = "::";
/// What a name of a module is taken to make an instance of
/// (`_CONSTRUCTIBLE_NODE_TYPES`).
const CONSTRUCTIBLE: [&str; 4] = ["Class", "Enum", "Type", "Interface"];

impl<'f> Resolver<'f> {
    /// `_resolve_inline_receiver_call`: `(a / b).run()`, by the type of the
    /// operator.
    pub fn on_inline_receiver(&self, site: &Site<'_>) -> Said<'f> {
        if !site.name.starts_with(OPEN) {
            return None;
        }
        let parts = chain(site.name)?;
        let (method, receiver) = parts.split_last()?;
        if receiver.is_empty() {
            return None;
        }
        let receiver = receiver.join(&DOT.to_string());
        let found = self
            .infer
            .inline_type(&receiver, site.module_qn, site.types);
        let found = found.ok().flatten().filter(|found| !found.is_empty())?;
        let class = self.class_of_type(&found, site.module_qn);
        Some(class.and_then(|class| self.classes().member(&class, called(method))))
    }

    /// `_resolve_structural_call`.
    pub fn by_structure(&self, site: &Site<'_>) -> Said<'f> {
        if let Some(rest) = site.name.strip_prefix(SUPER) {
            if rest.starts_with(OPEN) {
                return Some(self.on_super(site));
            }
            if rest.is_empty() || rest.starts_with(DOT) {
                return Some(self.on_bare_super(rest, site));
            }
        }
        let is_chain = site.name.contains(DOT) && is_method_chain(site.name);
        is_chain.then(|| self.chained(site))
    }

    /// `_resolve_super_call`, of `super` that is not called.
    fn on_bare_super(&self, rest: &str, site: &Site<'_>) -> Option<Hit<'f>> {
        let name = rest.strip_prefix(DOT).unwrap_or(CONSTRUCTOR);
        self.classes().inherited_only(site.class?, name)
    }

    /// `_python_super_member`.
    fn on_super(&self, site: &Site<'_>) -> Option<Hit<'f>> {
        let parts = chain(site.name)?;
        let [proxy, member] = parts[..] else {
            return None;
        };
        let classes = self.classes();
        let arguments = proxy.split_once(OPEN)?.1;
        let arguments = strip(arguments.strip_suffix(CLOSE).unwrap_or(arguments));
        let (start, owner) = if arguments.is_empty() {
            (site.class.map(str::to_owned), site.class.map(str::to_owned))
        } else {
            let (class, receiver) = arguments.split_once(',')?;
            let receiver = strip(receiver);
            if receiver.is_empty() {
                return None;
            }
            let start = self.super_start(strip(class), site.module_qn);
            (start, self.super_owner(receiver, site))
        };
        let start = start.filter(|start| !start.is_empty())?;
        let Some(owner) = owner.filter(|owner| !owner.is_empty()) else {
            return classes.agreed_above(&start, &start, member);
        };
        let mut order = classes.order(&owner);
        if !order.contains(&start) {
            order = classes.order(&start);
        }
        let from = order.iter().position(|class| *class == start)?;
        let above = &order[from..];
        if let Some(found) = classes.above(above, member) {
            return Some(found);
        }
        let mut others = above.iter().skip(1);
        if others.any(|class| classes.view.binds_non_method(class, member)) {
            return None;
        }
        classes.agreed_above(&start, &order[0], member)
    }

    /// `_python_super_start`: the class `super(name, ...)` starts above.
    fn super_start(&self, name: &str, module_qn: &str) -> Option<String> {
        if name.contains(DOT) {
            return self.infer.dotted_class(name, module_qn, false);
        }
        let view = self.view();
        let imported = view.target(module_qn, name);
        let written = imported.map_or_else(|| joined(module_qn, name), str::to_owned);
        Some(view.follow(&written)).filter(|class| view.is_class(class))
    }

    /// `_python_super_owner`: the class whose order `super(..., receiver)`
    /// goes up in.
    fn super_owner(&self, receiver: &str, site: &Site<'_>) -> Option<String> {
        let held = site.types.get(receiver).filter(|held| !held.is_empty());
        if let Some(held) = held {
            return self.class_of_type(held, site.module_qn);
        }
        let is_own = super::callers::RECEIVERS.contains(&receiver);
        site.class.filter(|_| is_own).map(str::to_owned)
    }

    /// `_resolve_chained_call`: the member of what the receiver gives.
    fn chained(&self, site: &Site<'_>) -> Option<Hit<'f>> {
        let (receiver, method) = last_member(site.name)?;
        let inferred = self
            .infer
            .receiver_type(receiver, site.module_qn, site.types);
        let found = inferred.ok().flatten().filter(|found| !found.is_empty());
        let found = found.or_else(|| self.type_of_chain(receiver, site))?;
        // `_resolve_chained_member`.
        let class = if found.contains(DOT) {
            found
        } else {
            self.class_or_itself(found, site.module_qn)
        };
        let classes = self.classes();
        let own = classes.hit(joined(&class, method));
        own.or_else(|| classes.inherited(&class, method))
    }

    /// `_chain_class_qn`.
    fn class_or_itself(&self, found: String, module_qn: &str) -> String {
        self.class_of_type(&found, module_qn).unwrap_or(found)
    }

    /// `_infer_chained_object_type`: the type of a chain of members and calls,
    /// link by link.
    fn type_of_chain(&self, receiver: &str, site: &Site<'_>) -> Option<String> {
        let parts = chain(receiver)?;
        let (mut found, links) = self.start_of_chain(&parts, site)?;
        for link in links {
            let held = found.filter(|found| !found.is_empty())?;
            let class = self.class_or_itself(held, site.module_qn);
            found = if link.contains(OPEN) {
                let method = joined(&class, called(link));
                self.infer.method_return(&method).ok().flatten()
            } else {
                let members = self.infer.types_of(Work::Members(class)).ok()?;
                members.get(*link).cloned()
            };
        }
        found.filter(|found| !found.is_empty())
    }

    /// `_chain_base_type`: the type a chain starts with, and its links after
    /// that.
    fn start_of_chain<'p>(
        &self,
        parts: &'p [&'p str],
        site: &Site<'_>,
    ) -> Option<(Option<String>, &'p [&'p str])> {
        let (base, rest) = parts.split_first()?;
        if base.is_empty() {
            return None;
        }
        if base.contains(OPEN) {
            return Some((self.made_by_call(base, site), rest));
        }
        if let Some(found) = self.made_by_module(base, rest, site) {
            return Some((Some(found), &rest[1..]));
        }
        // `_chain_local_type`.
        if site.types.is_empty() {
            return None;
        }
        if let Some((member, rest)) = rest.split_first() {
            let held = site.types.get(&joined(base, member));
            if let Some(held) = held.filter(|held| !held.is_empty()) {
                return Some((Some(held.clone()), rest));
            }
        }
        Some((site.types.get(*base).cloned(), rest))
    }

    /// `_fold_import_prefix_hop`: `module.Class()`, which starts at the class.
    fn made_by_module(&self, module: &str, rest: &[&str], site: &Site<'_>) -> Option<String> {
        let made = rest.first().filter(|made| made.contains(OPEN))?;
        if site.types.contains_key(module) {
            return None;
        }
        let target = self.view().imported(site.module_qn, module)?;
        let name = called(made);
        if name.is_empty() {
            return None;
        }
        let hit = self.classes().hit(joined(target, name))?;
        CONSTRUCTIBLE
            .contains(&hit.label)
            .then_some(hit.qualified_name)
    }

    /// `_infer_call_base_type`: the class a call makes an instance of.
    fn made_by_call(&self, base: &str, site: &Site<'_>) -> Option<String> {
        let callee = base.split(ARGUMENTS).next()?;
        if callee.is_empty() || callee.contains(PATH) {
            return None;
        }
        let call = Site {
            name: callee,
            constructs: false,
            ..*site
        };
        let class = self.resolve(&call, false);
        let class = class.filter(|hit| hit.is(Label::Class))?.qualified_name;
        // A def of the same name may be what runs.
        let name = natural_qn(&class);
        match self.infer.class_and_def_twins(name) {
            Some(twins) => self.infer.live_binding_type(name, &twins).ok().flatten(),
            None => Some(class),
        }
    }
}
