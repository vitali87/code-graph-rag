//! What the classes of a project have and in which order their members are
//! looked up, as `codebase_rag/parsers/call_resolver.py` asks it.

use std::collections::{HashMap, HashSet, VecDeque};
use std::sync::{Arc, OnceLock};

use super::text::joined;
use crate::engine::js_ts::calls::mro::linearized;
use crate::engine::merge::registry::{container_of, last_part};
use crate::engine::merge::Label;
use crate::engine::py::types::view::View;
use crate::engine::py::visible::{keep, kept, Kept};
use crate::engine::py::PYTHON_LANGUAGE;

/// The classes read to tell what `super(M, obj)` reaches for an `obj` nothing
/// gives a type (`_MAX_SUPER_SUBCLASSES`).
const MAX_BELOW: usize = 256;
/// What a structural type extends, and its own name's ending
/// (`cs.PY_PROTOCOL`).
pub const PROTOCOL: &str = "Protocol";

/// What a call leads to.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Hit<'a> {
    pub label: &'a str,
    pub qualified_name: String,
}

impl Hit<'_> {
    pub fn is(&self, label: Label) -> bool {
        self.label == label.name()
    }
}

/// The classes each class of another language extends
/// (`class_inheritance`), which that language's passes know.
pub type ForeignBases = HashMap<String, Vec<String>>;

/// The classes right below each, and the class each `XProtocol` stands for.
type Below = HashMap<String, Vec<String>>;
type Implementations = HashMap<String, String>;

pub struct Classes<'a> {
    pub view: &'a View<'a>,
    foreign_bases: &'a ForeignBases,
    orders: Kept<String, Arc<Vec<String>>>,
    below: OnceLock<Below>,
    implementations: OnceLock<Implementations>,
    /// What `super` reaches from a class for instances of another, by its
    /// name (`_py_super_members`).
    agreed: Kept<(String, String, String), Option<String>>,
}

impl<'a> Classes<'a> {
    pub fn new(view: &'a View<'a>, foreign_bases: &'a ForeignBases) -> Self {
        Classes {
            view,
            foreign_bases,
            orders: Kept::default(),
            below: OnceLock::new(),
            implementations: OnceLock::new(),
            agreed: Kept::default(),
        }
    }

    /// `function_registry.variants`: the definitions of a name, or the name
    /// itself where the project's Python has none.
    pub fn variants(&self, qualified_name: &str) -> Vec<String> {
        let found = self.view.variants(qualified_name);
        if found.is_empty() {
            return vec![qualified_name.to_owned()];
        }
        found.into_iter().map(str::to_owned).collect()
    }

    /// `function_registry.get(qn)`.
    pub fn label(&self, qualified_name: &str) -> Option<&'a str> {
        let linked = self.view.linked;
        match linked.index.registry.label(qualified_name) {
            Some(own) => Some(own.name()),
            None => linked.foreign.get(qualified_name).map(String::as_str),
        }
    }

    pub fn hit(&self, qualified_name: String) -> Option<Hit<'a>> {
        self.label(&qualified_name).map(|label| Hit {
            label,
            qualified_name,
        })
    }

    /// The classes `class_qn` extends, as they are written
    /// (`class_inheritance`).
    pub fn bases(&self, class_qn: &str) -> Vec<&str> {
        let own = self.view.parents(class_qn);
        if !own.is_empty() {
            return own.to_vec();
        }
        let foreign = self.foreign_bases.get(class_qn).into_iter().flatten();
        foreign.map(String::as_str).collect()
    }

    pub fn has_bases(&self, class_qn: &str) -> bool {
        !self.bases(class_qn).is_empty()
    }

    /// The classes `class_qn` extends, each where its name leads.
    fn followed_bases(&self, class_qn: &str) -> Vec<String> {
        let bases = self.bases(class_qn).into_iter();
        bases.map(|base| self.view.follow(base)).collect()
    }

    /// Every class with its bases: each of Python's, and each another
    /// language's passes know the bases of.
    pub fn each(&self) -> impl Iterator<Item = (&str, Vec<&str>)> {
        let labels = self.view.linked.index.registry.labels().iter();
        let own = labels.filter(|(_, label)| **label == Label::Class);
        let own = own.map(|(name, _)| name);
        let classes = own.chain(self.foreign_bases.keys());
        classes.map(|class| (class.as_str(), self.bases(class)))
    }

    /// `bfs_mro`: the class and those above it by their written names, as they
    /// are met.
    fn as_met(&self, class_qn: &str) -> Vec<String> {
        let mut order = Vec::new();
        let mut seen: HashSet<String> = HashSet::new();
        let mut pending = VecDeque::from([class_qn.to_owned()]);
        while let Some(class) = pending.pop_front() {
            if seen.insert(class.clone()) {
                pending.extend(self.bases(&class).into_iter().map(str::to_owned));
                order.push(class);
            }
        }
        order
    }

    /// `_c3_mro`: the class and those above it, in the order an instance's
    /// members are looked up in; as they are met where they have no such
    /// order.
    pub fn order(&self, class_qn: &str) -> Arc<Vec<String>> {
        let key = class_qn.to_owned();
        if let Some(known) = kept(&self.orders, &key) {
            return known;
        }
        let order = linearized(class_qn, |class| self.followed_bases(class));
        let order = order.unwrap_or_else(|| {
            let met = self.as_met(class_qn).into_iter();
            met.map(|class| self.view.follow(&class)).collect()
        });
        let order = Arc::new(order);
        keep(&self.orders, key, Arc::clone(&order));
        order
    }

    fn is_python(&self, qualified_name: &str) -> bool {
        self.view.language(qualified_name) == Some(PYTHON_LANGUAGE)
    }

    /// `_mro`.
    fn language_order(&self, class_qn: &str) -> Arc<Vec<String>> {
        if self.is_python(class_qn) {
            return self.order(class_qn);
        }
        Arc::new(self.as_met(class_qn))
    }

    /// `_member_alias`: the method another name of a class's body stands for.
    pub fn alias(&self, class_qn: &str, member: &str) -> Option<Hit<'a>> {
        let targets = self
            .view
            .linked
            .member_aliases
            .get(&joined(class_qn, member));
        let mut targets = targets.into_iter().flatten();
        targets.find_map(|target| self.hit(target.clone()))
    }

    /// `_resolve_inherited_along_mro`: the member `name` of the first class
    /// after `order`'s own that has one, unless that one is no method.
    pub fn above(&self, order: &[String], name: &str) -> Option<Hit<'a>> {
        for owner in order.iter().skip(1) {
            let found = self.alias(owner, name);
            let found = found.or_else(|| self.hit(joined(owner, name)));
            if found.is_some() {
                return found;
            }
            if self.view.binds_non_method(owner, name) {
                return None;
            }
        }
        None
    }

    /// `_method_by_mro`.
    pub fn method(&self, class_qn: &str, name: &str) -> Option<Hit<'a>> {
        let own = self.alias(class_qn, name);
        let own = own.or_else(|| self.hit(joined(class_qn, name)));
        if own.is_some() || self.view.binds_non_method(class_qn, name) {
            return own;
        }
        self.above(&self.order(class_qn), name)
    }

    /// `_resolve_inherited_method`.
    pub fn inherited(&self, class_qn: &str, name: &str) -> Option<Hit<'a>> {
        if let Some(alias) = self.alias(class_qn, name) {
            return Some(alias);
        }
        if self.view.binds_non_method(class_qn, name) {
            return None;
        }
        self.inherited_only(class_qn, name)
    }

    /// `_resolve_inherited_method` without the class's own members.
    pub fn inherited_only(&self, class_qn: &str, name: &str) -> Option<Hit<'a>> {
        if !self.has_bases(class_qn) {
            return None;
        }
        if self.is_python(class_qn) {
            return self.above(&self.order(class_qn), name);
        }
        // `_resolve_inherited_breadth_first`.
        let mut pending: VecDeque<String> = VecDeque::new();
        let mut seen: HashSet<String> = HashSet::new();
        let mut class = class_qn.to_owned();
        loop {
            for base in self.bases(&class) {
                if seen.insert(base.to_owned()) {
                    pending.push_back(base.to_owned());
                }
            }
            class = self.view.follow(&pending.pop_front()?);
            let found = self.alias(&class, name);
            let found = found.or_else(|| self.hit(joined(&class, name)));
            if found.is_some() {
                return found;
            }
        }
    }

    /// `_try_resolve_method`.
    pub fn member(&self, class_qn: &str, name: &str) -> Option<Hit<'a>> {
        let own = self.alias(class_qn, name);
        let own = own.or_else(|| self.hit(joined(class_qn, name)));
        own.or_else(|| self.inherited(class_qn, name))
    }

    /// `_unknown_base_may_bind_first`: whether a class the project does not
    /// hold may have the member before any that does.
    pub fn may_come_from_outside(&self, class_qn: &str, name: &str) -> bool {
        for owner in self.order(class_qn).iter() {
            if self.label(owner).is_none() {
                if self.view.library.may_bind(owner, name) {
                    return true;
                }
            } else if self.view.contains(&joined(owner, name))
                || self.alias(owner, name).is_some()
                || self.view.binds_non_method(owner, name)
            {
                return false;
            }
        }
        false
    }

    pub fn is_abstract(&self, method_qn: &str) -> bool {
        self.view.linked.abstract_methods.contains(method_qn)
    }

    /// `_class_is_nested_in`: whether a class is in `owner_qn` or in one that
    /// extends.
    pub fn is_nested_in(&self, class_qn: &str, owner_qn: &str) -> bool {
        let order = self.language_order(owner_qn);
        let mut outer = order.iter();
        outer.any(|outer| {
            let inside = class_qn.strip_prefix(outer.as_str());
            inside.is_some_and(|inside| inside.starts_with('.'))
        })
    }

    /// The class `name` in `owner_qn` or in one that extends.
    pub fn nested_class(&self, owner_qn: &str, name: &str) -> Option<Hit<'a>> {
        let order = self.language_order(owner_qn);
        let mut nested = order.iter().map(|outer| self.hit(joined(outer, name)));
        nested.find_map(|hit| hit.filter(|hit| hit.is(Label::Class)))
    }

    /// `_subclass_map`.
    fn below(&self) -> &Below {
        self.below.get_or_init(|| {
            let mut below = Below::new();
            for (class, bases) in self.each() {
                for base in bases {
                    let below = below.entry(self.view.follow(base)).or_default();
                    below.push(class.to_owned());
                }
            }
            below
        })
    }

    /// `_concrete_subclasses`: every class below `class_qn`.
    pub fn all_below(&self, class_qn: &str) -> HashSet<&str> {
        let below = self.below();
        let right_below = |class: &str| below.get(class).into_iter().flatten().map(String::as_str);
        let mut found = HashSet::new();
        let mut pending: Vec<&str> = right_below(class_qn).collect();
        while let Some(class) = pending.pop() {
            if found.insert(class) {
                pending.extend(right_below(class));
            }
        }
        found
    }

    /// `_mro_method_qns`: the methods a call of `name` may run on an instance
    /// of `class_qn`.
    fn methods(&self, class_qn: &str, name: &str) -> Vec<Hit<'a>> {
        if self.is_python(class_qn) {
            return self.method(class_qn, name).into_iter().collect();
        }
        let mut found = Vec::new();
        let mut seen: HashSet<String> = HashSet::new();
        let mut pending = VecDeque::from([class_qn.to_owned()]);
        while let Some(class) = pending.pop_front() {
            let class = self.view.follow(&class);
            if seen.contains(&class) {
                continue;
            }
            found.extend(self.hit(joined(&class, name)));
            pending.extend(self.bases(&class).into_iter().map(str::to_owned));
            seen.insert(class);
        }
        found
    }

    /// `_resolve_self_sibling_method`: the one method `name` that the classes
    /// below have, those that only say what one has left out.
    pub fn of_those_below(&self, class_qn: &str, name: &str) -> Option<Hit<'a>> {
        let mut found: Vec<Hit<'a>> = Vec::new();
        for class in self.all_below(class_qn) {
            for hit in self.methods(class, name) {
                if !found.contains(&hit) {
                    found.push(hit);
                }
            }
        }
        if found
            .iter()
            .any(|hit| !self.is_abstract(&hit.qualified_name))
        {
            found.retain(|hit| !self.is_abstract(&hit.qualified_name));
        }
        let only = found.pop();
        only.filter(|_| found.is_empty())
    }

    /// `_agreed_super_member`: the one member `name` that `super` reaches from
    /// `start` in every class from `root` down.
    pub fn agreed_above(&self, start: &str, root: &str, name: &str) -> Option<Hit<'a>> {
        let key = (start.to_owned(), root.to_owned(), name.to_owned());
        let found = kept(&self.agreed, &key).unwrap_or_else(|| {
            let found = self.read_agreed(start, root, name);
            let found = found.map(|hit| hit.qualified_name);
            keep(&self.agreed, key, found.clone());
            found
        });
        found.and_then(|name| self.hit(name))
    }

    /// `_read_agreed_super_member`.
    fn read_agreed(&self, start: &str, root: &str, name: &str) -> Option<Hit<'a>> {
        let mut classes = self.all_below(root);
        classes.insert(root);
        if classes.len() > MAX_BELOW {
            return None;
        }
        let mut agreed = None;
        for class in classes {
            let order = self.order(class);
            let from = order.iter().position(|above| above == start);
            let found = from.and_then(|from| self.above(&order[from..], name));
            if found.is_some() {
                if agreed.is_some() && agreed != found {
                    return None;
                }
                agreed = found;
            }
        }
        agreed
    }

    /// `_protocol_impl_map`: for each `XProtocol` the one class `X` that is no
    /// protocol itself.
    fn implementations(&self) -> &Implementations {
        self.implementations.get_or_init(|| {
            let is_protocol = |bases: &[&str]| bases.iter().any(|base| last_part(base) == PROTOCOL);
            let mut protocols: Vec<&str> = Vec::new();
            let mut others: HashMap<&str, Vec<&str>> = HashMap::new();
            for (class, bases) in self.each() {
                if is_protocol(&bases) {
                    protocols.push(class);
                } else {
                    others.entry(last_part(class)).or_default().push(class);
                }
            }
            let implementation = |protocol: &&str| {
                let name = last_part(protocol).strip_suffix(PROTOCOL)?;
                match others.get(name)?[..] {
                    [only] if !name.is_empty() => Some(((*protocol).to_owned(), only.to_owned())),
                    _ => None,
                }
            };
            protocols.iter().filter_map(implementation).collect()
        })
    }

    /// The class that the protocol `class_qn` stands for by its name.
    pub fn implementation_of(&self, class_qn: &str) -> Option<&str> {
        self.implementations().get(class_qn).map(String::as_str)
    }

    /// `_redirect_protocol_method`: the method of the class a protocol's
    /// stands for.
    pub fn implementation(&self, hit: Hit<'a>) -> Hit<'a> {
        let owner = container_of(&hit.qualified_name);
        let Some(class) = self.implementation_of(owner) else {
            return hit;
        };
        let method = last_part(&hit.qualified_name);
        self.hit(joined(class, method)).unwrap_or(hit)
    }
}
