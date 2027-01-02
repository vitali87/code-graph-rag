//! The rules a call's name is resolved by, in their order.

use std::cell::{Cell, OnceCell, RefCell};
use std::collections::{HashMap, HashSet};
use std::sync::Arc;

use super::callers::{Caller, RECEIVERS};
use super::classes::{Classes, Hit};
use super::dispatch::Conformers;
use super::elements::{field_type, field_types, FieldTypes};
use super::generics::module_shapes;
use super::module_names::{module_aliases, module_names, Holds};
use super::names::{Names, SCOPING};
use super::receivers::instance_attributes;
use super::text::{head_and_rest, joined, own_name, without_none, DOT, OPEN};
use super::{Callees, Receiver, Verdict};
use crate::engine::generics::Shapes;
use crate::engine::js_ts::extras::natural_qn;
use crate::engine::merge::Label;
use crate::engine::py::syntax as py;
use crate::engine::py::types::infer::Infer;
use crate::engine::py::types::lookups::head_of;
use crate::engine::py::types::syntax_node::Syn;
use crate::engine::py::types::view::View;
use crate::engine::py::types::Types;
use crate::engine::py::visible::{keep, kept, Asked, Kept, Meaning};

/// What a name that only its class may use starts with (`cs.PY_NAME_DUNDER`).
const DUNDER: &str = "__";

/// What is read of a module once for every call of the project.
#[derive(Default)]
pub struct Held {
    names: Kept<String, Arc<HashMap<String, Holds>>>,
    aliases: Kept<String, Arc<HashMap<String, Option<String>>>>,
    /// The attributes the methods of each class write, by the class's own
    /// name.
    attributes: Kept<String, Arc<HashMap<String, HashSet<String>>>>,
    shapes: Kept<String, Arc<Shapes>>,
}

/// A call where it stands (`_CallSite`).
#[derive(Clone, Copy)]
pub struct Site<'s> {
    pub name: &'s str,
    pub module_qn: &'s str,
    pub types: &'s Types,
    pub class: Option<&'s str>,
    pub caller: Option<&'s str>,
    pub point: Option<usize>,
    pub constructs: bool,
    pub receiver: Receiver,
}

impl<'s> Site<'s> {
    /// The type its receiver has, when that is one name
    /// (`_two_part_receiver_type`), and the member called.
    pub fn typed_receiver(&self) -> Option<(&'s str, &'s str)> {
        let (head, member) = self.name.split_once(DOT)?;
        let found = self.types.get(head)?;
        (!member.contains(DOT)).then_some((found, member))
    }
}

/// What a rule says of a call: None where it has nothing to say and the next
/// one is asked, `Some(None)` where the call leads nowhere.
pub type Said<'f> = Option<Option<Hit<'f>>>;

/// A call's name, whether it makes an instance, and who it is made on.
type Key = (String, bool, Receiver);

/// The calls of one module.
pub struct Resolver<'f> {
    pub callees: &'f Callees<'f>,
    pub infer: &'f Infer<'f>,
    module_qn: &'f str,
    /// What each caller seen so far binds itself, by its name.
    callers: HashMap<String, Caller>,
    /// The answers that hold anywhere in the module, each with how sure it is
    /// (`_simple_resolution_cache`).
    known: RefCell<HashMap<Key, (Option<Hit<'f>>, Verdict)>>,
    /// How sure the last answer is (`last_verdict`).
    verdict: RefCell<Verdict>,
    /// Whether the module calls an instance of a class without `__call__`,
    /// which the class's file may add.
    pub awaits_call: Cell<bool>,
    /// The types the module's classes write their attributes with.
    fields: OnceCell<FieldTypes>,
}

impl<'f> Resolver<'f> {
    pub fn new(callees: &'f Callees<'f>, infer: &'f Infer<'f>, module_qn: &'f str) -> Self {
        Resolver {
            callees,
            infer,
            module_qn,
            callers: HashMap::new(),
            known: RefCell::default(),
            verdict: RefCell::new(Verdict::Exact),
            awaits_call: Cell::default(),
            fields: OnceCell::new(),
        }
    }

    pub fn conformers(&self) -> &'f Conformers<'f> {
        self.callees.conformers
    }

    pub fn names(&self) -> &'f Names<'f> {
        self.callees.names
    }

    pub fn classes(&self) -> &'f Classes<'f> {
        self.callees.names.classes
    }

    pub fn view(&self) -> &'f View<'f> {
        self.callees.names.classes.view
    }

    /// `_record_python_shadowed_imports`: read what `node` binds, the caller
    /// `name` from now on.
    pub fn enter(&mut self, name: &str, node: Syn<'f>) {
        let caller = Caller::new(node, self.module_qn, self.infer);
        self.callers.insert(name.to_owned(), caller);
    }

    pub fn verdict(&self) -> Verdict {
        self.verdict.borrow().clone()
    }

    pub fn is(&self, verdict: Verdict) {
        self.verdict.replace(verdict);
    }

    /// Whether the caller `name` binds the variable.
    pub fn binds(&self, name: Option<&str>, variable: &str) -> bool {
        let caller = self.entered(name);
        caller.is_some_and(|caller| caller.binds(variable))
    }

    fn caller(&self, site: &Site<'_>) -> Option<&Caller> {
        self.callers.get(site.caller?)
    }

    /// What the caller `name` binds, if it was entered.
    pub fn entered(&self, name: Option<&str>) -> Option<&Caller> {
        self.callers.get(name?)
    }

    /// `_field_type`: the type that a class of the module writes its attribute
    /// `name` with.
    pub fn attribute_type(&self, class_qn: &str, name: &str) -> Option<&str> {
        let fields = self.fields.get_or_init(|| {
            let file = self.infer.file(self.module_qn);
            file.map(|file| field_types(file.root()))
                .unwrap_or_default()
        });
        field_type(fields, class_qn, name)
    }

    /// `resolve_function_call`; how sure the answer is stands in `verdict`.
    pub fn resolve(&self, site: &Site<'_>, bound_only: bool) -> Option<Hit<'f>> {
        self.is(Verdict::Exact);
        let found = self.looked_up(site, bound_only);
        let found = found.map(|hit| self.classes().implementation(hit));
        let found = found.and_then(|hit| self.through_its_receiver(hit, site));
        if found.is_some() && self.is_guessed(site) {
            self.is(Verdict::ReceiverName);
        }
        found
    }

    /// `_receiver_typed_by_name`.
    pub fn is_guessed(&self, site: &Site<'_>) -> bool {
        let (head, rest) = head_and_rest(site.name);
        let caller = self.caller(site).filter(|_| rest.is_some());
        caller.is_some_and(|caller| caller.guesses(head))
    }

    /// `_resolve_function_call`.
    fn looked_up(&self, site: &Site<'_>, bound_only: bool) -> Option<Hit<'f>> {
        let in_body = || {
            let caller = self.caller(site);
            caller.is_some_and(|caller| caller.has_in_body(site.point))
        };
        let site = &if !site.name.contains(DOT) && in_body() {
            Site {
                receiver: Receiver::Nobody,
                ..*site
            }
        } else {
            *site
        };
        if let Some(said) = self.by_caller(site) {
            return said;
        }
        let key = (!bound_only && self.holds_anywhere(site)).then(|| {
            let name = site.name.to_owned();
            (name, site.constructs, site.receiver)
        });
        if let Some(key) = &key {
            if let Some((found, verdict)) = self.known.borrow().get(key) {
                self.is(verdict.clone());
                return found.clone();
            }
        }
        if let Some(said) = self.by_structure(site) {
            return said;
        }
        if self.lacks_method(site) {
            return None;
        }
        if self.is_foreign_module(site) || self.is_builtin_value(site) {
            return self.remember(key, None);
        }
        let found = self.imported(site);
        if let Some(found) = found.or_else(|| self.classes().hit(joined(site.module_qn, site.name)))
        {
            return self.remember(key, Some(found));
        }
        // What the classes below have is a caller's own answer.
        if let Some(found) = self.of_classes_below(site) {
            return Some(found);
        }
        if let Some(found) = self.held_by_variable(site) {
            return self.remember(key, Some(found));
        }
        if bound_only {
            return None;
        }
        if self.leads_outside(site) || self.is_ambiguous(site) {
            return self.remember(key, None);
        }
        let found = self.by_name(site);
        self.remember(key, found)
    }

    /// `_resolution_cache_key`: whether the answer is the same wherever in the
    /// module the call stands.
    fn holds_anywhere(&self, site: &Site<'_>) -> bool {
        let imports = self.callees.imports;
        site.types.is_empty() && !imports.depends_on_place(site.module_qn, site.caller, site.name)
    }

    fn remember(&self, key: Option<Key>, found: Option<Hit<'f>>) -> Option<Hit<'f>> {
        if let Some(key) = key {
            let answer = (found.clone(), self.verdict());
            self.known.borrow_mut().insert(key, answer);
        }
        found
    }

    // By what the caller binds.

    /// `_resolve_caller_scoped_stages`.
    fn by_caller(&self, site: &Site<'_>) -> Said<'f> {
        if let Some(said) = self.on_inline_receiver(site) {
            return Some(said);
        }
        let head = head_of(site.name);
        let caller = self.caller(site);
        let is_member = site.name.contains(DOT);
        let shadows = caller.is_some_and(|caller| caller.shadows(head));
        if is_member && shadows && !site.types.contains_key(head) {
            return Some(None);
        }
        if let Some(said) = self.by_own_alias(site) {
            return Some(said);
        }
        let around = self.in_scopes_around(site);
        if let Some(found) = around.filter(|hit| !site.constructs || hit.is(Label::Class)) {
            return Some(Some(found));
        }
        if self.is_own_variable(site) {
            return Some(None);
        }
        let own = self.own_method(site)?;
        self.is(Verdict::Exact);
        Some(Some(own))
    }

    /// The receiver of `self.name` or `cls.name`, and the name.
    fn on_receiver<'s>(&self, site: &Site<'s>) -> Option<(&'s str, &'s str)> {
        let (receiver, name) = site.name.split_once(DOT)?;
        let is_one = !name.is_empty() && !name.contains(DOT);
        let is_own = RECEIVERS.contains(&receiver) && !site.types.contains_key(receiver);
        (is_one && is_own).then_some((receiver, name))
    }

    /// `_resolve_self_member_alias`: what another name of a method in the
    /// class's body, or in one above, stands for.
    fn by_own_alias(&self, site: &Site<'_>) -> Said<'f> {
        let (_, name) = self.on_receiver(site)?;
        let classes = self.classes();
        let mut is_hidden = false;
        for owner in classes.order(site.class?).iter() {
            if let Some(alias) = classes.alias(owner, name) {
                return Some((!is_hidden).then_some(alias));
            }
            if classes.view.contains(&joined(owner, name)) {
                break;
            }
            is_hidden |= classes.view.binds_non_method(owner, name);
        }
        is_hidden.then_some(None)
    }

    /// `_resolve_enclosing_scope`: a definition in the caller, or in one
    /// around it.
    pub fn in_scopes_around(&self, site: &Site<'_>) -> Option<Hit<'f>> {
        if site.name.contains(DOT) {
            return None;
        }
        let classes = self.classes();
        let is_bare = site.receiver == Receiver::Nobody;
        let mut scope = site.caller;
        while let Some(around) = scope {
            let is_function = || SCOPING.iter().any(|label| classes.view.is(around, *label));
            if Some(around) == site.caller || !is_bare || is_function() {
                let found = classes.hit(joined(around, site.name));
                let natural = natural_qn(around);
                let found = found.or_else(|| {
                    let natural = (natural != around).then(|| joined(natural, site.name));
                    natural.and_then(|name| classes.hit(name))
                });
                if found.is_some() {
                    return found;
                }
            }
            let facts = self.callers.get(around);
            if is_bare && facts.is_some_and(|facts| facts.settles(site.name)) {
                return None;
            }
            let outer = around.rsplit_once(DOT).map(|(outer, _)| outer);
            scope = outer.filter(|outer| *outer != site.module_qn && classes.view.contains(outer));
        }
        None
    }

    /// `_is_python_local_name`: whether the name is a variable of the caller,
    /// and no import of it.
    fn is_own_variable(&self, site: &Site<'_>) -> bool {
        let caller = self.caller(site).filter(|_| !site.name.contains(DOT));
        if !caller.is_some_and(|caller| caller.binds(site.name)) {
            return false;
        }
        let statements = self.callees.imports.statements(site.module_qn);
        let is_imported = statements.is_some_and(|made| made.is_local_name(made.asked(site.name)));
        !(is_imported && matches!(self.meaning(site), Meaning::Local(_)))
    }

    /// `_py_scope_visible_import` of a call's name.
    pub fn meaning(&self, site: &Site<'_>) -> Meaning {
        let caller = self.caller(site);
        self.callees.imports.meaning(&Asked {
            module_qn: site.module_qn.to_owned(),
            name: site.name.to_owned(),
            caller: site.caller.map(str::to_owned),
            point: site.point,
            is_local: caller.is_some_and(|caller| caller.binds(site.name)),
        })
    }

    /// `_resolve_python_self_method`: the method an instance of the caller's
    /// class has for sure.
    fn own_method(&self, site: &Site<'_>) -> Option<Hit<'f>> {
        let (receiver, name) = self.on_receiver(site).filter(|_| !site.constructs)?;
        let (class, caller) = (site.class?, self.caller(site)?);
        if !caller.reaches_class_by(receiver, site.point) {
            return None;
        }
        let classes = self.classes();
        let found = if name.starts_with(DUNDER) && !name.ends_with(DUNDER) {
            // `self.__run()` is `_Class__run`, which no other class has.
            classes.hit(joined(class, name))
        } else {
            classes.method(class, name)
        };
        let found = found.filter(|hit| !classes.is_abstract(&hit.qualified_name))?;
        let is_sure =
            !classes.may_come_from_outside(class, name) && !self.writes_attribute(class, name);
        is_sure.then_some(found)
    }

    /// `python_instance_method`: the method `name` that an instance of the
    /// class has for sure.
    pub fn instance_method(&self, class: &str, name: &str) -> Option<Hit<'f>> {
        let classes = self.classes();
        let is_sure =
            !classes.may_come_from_outside(class, name) && !self.writes_attribute(class, name);
        is_sure.then(|| classes.method(class, name)).flatten()
    }

    /// `_instance_attribute_shadows`: whether a method of the class, or of one
    /// above, writes the attribute `name`.
    fn writes_attribute(&self, class_qn: &str, name: &str) -> bool {
        let order = self.classes().order(class_qn);
        let mut owners = order.iter();
        owners.any(|owner| {
            let Some(module_qn) = self.view().module_of(owner) else {
                return false;
            };
            let classes = self.attributes_in(module_qn);
            let own = owner.rsplit(DOT).next().and_then(|own| classes.get(own));
            own.is_some_and(|written| written.contains(name))
        })
    }

    /// What `read` makes of a module's tree, read once for the project;
    /// nothing for a module of another language.
    fn of_module<T>(
        &self,
        held: &Kept<String, Arc<HashMap<String, T>>>,
        module_qn: &str,
        read: impl FnOnce(Syn<'f>) -> HashMap<String, T>,
    ) -> Arc<HashMap<String, T>> {
        let key = module_qn.to_owned();
        if let Some(known) = kept(held, &key) {
            return known;
        }
        let root = self.infer.file(module_qn).map(|file| file.root());
        let found = Arc::new(root.map(read).unwrap_or_default());
        keep(held, key, Arc::clone(&found));
        found
    }

    fn attributes_in(&self, module_qn: &str) -> Arc<HashMap<String, HashSet<String>>> {
        self.of_module(&self.callees.held.attributes, module_qn, |root| {
            let mut written: HashMap<String, HashSet<String>> = HashMap::new();
            let mut pending = vec![root];
            while let Some(node) = pending.pop() {
                if let Some(name) = node.is(py::CLASS_DEFINITION).then(|| node.name()).flatten() {
                    let attributes = written.entry(name.into_owned()).or_default();
                    attributes.extend(instance_attributes(node));
                }
                pending.extend(node.children());
            }
            written
        })
    }

    /// `python_module_names`.
    pub fn names_in(&self, module_qn: &str) -> Arc<HashMap<String, Holds>> {
        self.of_module(&self.callees.held.names, module_qn, module_names)
    }

    pub fn aliases_in(&self, module_qn: &str) -> Arc<HashMap<String, Option<String>>> {
        self.of_module(&self.callees.held.aliases, module_qn, module_aliases)
    }

    /// The classes of a module that are generic, or extend one that is.
    pub fn shapes_in(&self, module_qn: &str) -> Arc<Shapes> {
        self.of_module(&self.callees.held.shapes, module_qn, module_shapes)
    }

    // By the classes and the names of the project.

    /// `_resolve_self_sibling_method`: the one method the classes below have,
    /// where the class itself has none.
    fn of_classes_below(&self, site: &Site<'_>) -> Option<Hit<'f>> {
        let name = site.name.strip_prefix(RECEIVERS[0])?.strip_prefix(DOT)?;
        let class = site.class.filter(|_| !name.contains(DOT))?;
        self.classes().of_those_below(class, name)
    }

    /// `_resolve_class_qn_from_type`: the class a type names in the module,
    /// what a `type[...]` holds for one; None for an empty one.
    pub fn class_of_type(&self, found: &str, module_qn: &str) -> Option<String> {
        let held = self.class_held(found, module_qn);
        self.instance_of_type(held.as_deref().unwrap_or(found), module_qn)
    }

    /// What a `type[...]` holds (`class_object_target`).
    pub fn class_held(&self, found: &str, module_qn: &str) -> Option<String> {
        const ARGUMENTS: char = '[';
        let found = without_none(found);
        let may_hold = found.contains(ARGUMENTS);
        may_hold
            .then(|| self.infer.factory_result(found, module_qn, true))
            .flatten()
    }

    /// The same where a `type[...]` is no instance of what it holds
    /// (`allow_class_object=False`).
    pub fn instance_of_type(&self, found: &str, module_qn: &str) -> Option<String> {
        const PATH: &str = "::";
        let found = without_none(found);
        let view = self.view();
        let class = if found.contains(PATH) {
            Some(found.to_owned())
        } else if found.contains(DOT) {
            Some(view.follow(found))
        } else if let Some(target) = view.target(module_qn, found) {
            Some(view.follow(target))
        } else {
            view.registered_class_named(found, module_qn)
        };
        class.filter(|class| !class.is_empty())
    }

    /// `_resolve_via_trie_last`: the nearest definition of the name that the
    /// call can mean.
    fn by_name(&self, site: &Site<'_>) -> Option<Hit<'f>> {
        let names = self.names();
        let view = self.view();
        let own = own_name(site.name);
        let found = names.nameable(own);
        let mut found: Vec<&str> = found.iter().map(String::as_str).collect();
        if site.constructs {
            found.retain(|name| view.is_class(name));
        }
        let is_bare = own == site.name;
        if !is_bare {
            let imported = self.imported_functions(site);
            if found.iter().any(|name| imported.contains(*name)) {
                found.retain(|name| imported.contains(*name));
            } else {
                found.retain(|name| !view.is(name, Label::Function));
            }
        }
        if site.receiver == Receiver::Nobody && !site.name.contains(OPEN) {
            found.retain(|name| !view.is(name, Label::Method));
        }
        if is_bare {
            names.retain_reachable(&mut found, site.name, site.module_qn);
        }
        let best = names.best(&found, site.module_qn)?;
        self.is(Verdict::NameMatch {
            nearest: best.qualified_name.clone(),
            count: found.len(),
        });
        Some(best)
    }
}
