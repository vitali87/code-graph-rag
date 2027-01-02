//! The methods that a call on an instance can run beside the one its name
//! leads to: those of the classes below (`self_dispatch_targets` in
//! `codebase_rag/parsers/call_resolver.py`), and of every class that has what
//! a `Protocol` asks for (`protocol_dispatch_targets`).

use std::collections::{HashMap, HashSet};
use std::sync::{Arc, OnceLock};

use super::classes::{Classes, Hit, PROTOCOL};
use super::names::{Names, INTERNAL, SCOPING};
use super::text::joined;
use crate::engine::js_ts::extras::natural_qn;
use crate::engine::merge::registry::{container_of, last_part};
use crate::engine::merge::Label;
use crate::engine::py::visible::{keep, kept, Kept};
use crate::engine::py::PYTHON_LANGUAGE;

pub const INIT: &str = "__init__";

/// The classes that extend `Protocol` (`_protocol_classes`) and what each
/// asks for.
pub struct Protocols {
    /// The methods of each by their names, without those that start with `__`:
    /// no search by a prefix looks into them.
    methods: HashMap<String, HashSet<String>>,
    /// The classes that are none.
    others: Vec<String>,
}

impl Protocols {
    pub fn new(classes: &Classes<'_>) -> Self {
        let mut methods: HashMap<String, HashSet<String>> = HashMap::new();
        let mut others = Vec::new();
        for (class, bases) in classes.each() {
            if bases.iter().any(|base| last_part(base) == PROTOCOL) {
                methods.insert(class.to_owned(), HashSet::new());
            } else {
                others.push(class.to_owned());
            }
        }
        let linked = classes.view.linked;
        let own = linked.index.registry.labels().iter();
        let own = own.map(|(name, label)| (name, label.name()));
        let foreign = linked
            .foreign
            .iter()
            .map(|(name, label)| (name, label.as_str()));
        for (name, label) in own.chain(foreign) {
            if label != Label::Method.name() || last_part(name).starts_with(INTERNAL) {
                continue;
            }
            if let Some(held) = methods.get_mut(container_of(name)) {
                held.insert(last_part(natural_qn(name)).to_owned());
            }
        }
        Protocols { methods, others }
    }

    fn has(&self, class_qn: &str) -> bool {
        self.methods.contains_key(class_qn)
    }
}

impl<'a> Classes<'a> {
    /// `self_dispatch_targets`: each method `name` that a call on an instance
    /// of `class_qn` can run, of the class itself and of those below, in the
    /// order of their labels and names; none that only says what a class
    /// below has.
    pub fn dispatched(&self, class_qn: &str, name: &str) -> Vec<Hit<'a>> {
        if class_qn.is_empty() || name.is_empty() {
            return Vec::new();
        }
        let below = self.all_below(class_qn).into_iter().filter_map(|class| {
            if name == INIT {
                self.method(class, name)
            } else {
                self.hit(joined(class, name))
            }
        });
        let found = self.method(class_qn, name).into_iter().chain(below);
        let is_run = |hit: &Hit<'_>| !self.is_abstract(&hit.qualified_name);
        let found = found.filter(|hit| is_run(hit) && !hit.is(Label::Class));
        in_order(found.collect())
    }
}

/// Each of `hits` once, in the order of their labels and names.
fn in_order(mut hits: Vec<Hit<'_>>) -> Vec<Hit<'_>> {
    hits.sort_by(|one, other| {
        let key = (one.label, &one.qualified_name);
        key.cmp(&(other.label, &other.qualified_name))
    });
    hits.dedup();
    hits
}

/// What the methods of protocols stand for.
pub struct Conformers<'a> {
    names: &'a Names<'a>,
    protocols: OnceLock<Protocols>,
    /// The classes that have all a protocol asks for, by the protocol
    /// (`_struct_impl_cache`).
    classes: Kept<String, Arc<Vec<String>>>,
    found: Kept<String, Arc<Vec<String>>>,
}

impl<'a> Conformers<'a> {
    pub fn new(names: &'a Names<'a>) -> Self {
        Conformers {
            names,
            protocols: OnceLock::new(),
            classes: Kept::default(),
            found: Kept::default(),
        }
    }

    fn protocols(&self) -> &Protocols {
        self.protocols
            .get_or_init(|| Protocols::new(self.names.classes))
    }

    /// `_protocol_method_names`: what the protocol asks for, with the
    /// protocols it extends.
    fn required(&self, protocol: &str) -> HashSet<&str> {
        let protocols = self.protocols();
        let mut names = HashSet::new();
        let mut seen = HashSet::new();
        let mut pending = vec![protocol];
        while let Some(current) = pending.pop() {
            let Some(methods) = protocols.methods.get(current) else {
                continue;
            };
            if seen.insert(current) {
                names.extend(methods.iter().map(String::as_str));
                pending.extend(self.names.classes.bases(current));
            }
        }
        names
    }

    fn has_all(&self, class: &str, required: &HashSet<&str>) -> bool {
        let classes = self.names.classes;
        required
            .iter()
            .all(|method| classes.member(class, method).is_some())
    }

    /// `_protocol_structural_implementers`.
    fn implementers(&self, protocol: &str, required: &HashSet<&str>) -> Arc<Vec<String>> {
        let key = protocol.to_owned();
        if let Some(known) = kept(&self.classes, &key) {
            return known;
        }
        let others = self.protocols().others.iter();
        let found = others.filter(|class| !required.is_empty() && self.has_all(class, required));
        let found = Arc::new(found.cloned().collect::<Vec<_>>());
        keep(&self.classes, key, Arc::clone(&found));
        found
    }

    /// The classes whose instance may stand where one of `class_qn` is asked
    /// for: those that have all a protocol asks for, else the class itself.
    pub fn standing_for(&self, class_qn: &str) -> Vec<String> {
        if !self.protocols().has(class_qn) {
            return vec![class_qn.to_owned()];
        }
        let required = self.required(class_qn);
        let mut classes = self.implementers(class_qn, &required).to_vec();
        let named = self.names.classes.implementation_of(class_qn);
        let named = named.filter(|named| !classes.iter().any(|class| class == named));
        classes.extend(named.map(str::to_owned));
        classes
    }

    /// `protocol_dispatch_targets`: the methods that run where `callee_qn`, a
    /// protocol's own, is called.
    pub fn of(&self, callee_qn: &str) -> Vec<Hit<'a>> {
        let class = container_of(callee_qn);
        if class.is_empty() || !self.protocols().has(class) {
            return Vec::new();
        }
        let key = callee_qn.to_owned();
        let found = kept(&self.found, &key).unwrap_or_else(|| {
            let found = Arc::new(self.read(class, last_part(callee_qn)));
            keep(&self.found, key, Arc::clone(&found));
            found
        });
        let hits = found.iter().cloned();
        in_order(
            hits.filter_map(|name| self.names.classes.hit(name))
                .collect(),
        )
    }

    /// The names of those methods.
    fn read(&self, protocol: &str, method: &str) -> Vec<String> {
        let classes = self.names.classes;
        let required = self.required(protocol);
        let implementers = self.implementers(protocol, &required);
        let named = classes.implementation_of(protocol).map(str::to_owned);
        let found = implementers.iter().chain(&named);
        let found = found.filter_map(|class| classes.member(class, method));
        let mut methods: HashSet<String> = found.map(|hit| hit.qualified_name).collect();
        let is_protocol = |class: &str| self.protocols().has(class);
        // Classes no list of bases holds have the method too.
        let definers: Vec<(&str, &str)> = self
            .names
            .named(method)
            .filter(|name| last_part(name) == method)
            .map(|name| (container_of(name), name))
            .filter(|(definer, _)| !definer.is_empty() && !is_protocol(definer))
            .collect();
        let stem = last_part(protocol).strip_suffix(PROTOCOL);
        let stem = stem.filter(|stem| !stem.is_empty());
        let mut of_stem = definers
            .iter()
            .filter(|(definer, _)| Some(last_part(definer)) == stem);
        let only = of_stem.next().filter(|_| of_stem.next().is_none());
        let only = only.map(|(definer, _)| *definer);
        for (definer, name) in definers {
            if only == Some(definer) || self.has_all(definer, &required) {
                methods.insert(name.to_owned());
            }
        }
        let mut found = self.reachable(methods);
        found.retain(|name| last_part(name) == method && !is_protocol(container_of(name)));
        found
    }

    /// `_nameable_candidates`: those a Python call can mean, before what is
    /// another function's own.
    fn reachable(&self, candidates: HashSet<String>) -> Vec<String> {
        let view = self.names.classes.view;
        let is_python = |name: &String| {
            let language = view.language(name);
            language.is_none_or(|language| language == PYTHON_LANGUAGE)
        };
        let is_scoped = |name: &String| {
            let around = container_of(name);
            SCOPING.iter().any(|label| view.is(around, *label))
        };
        let (scoped, free): (Vec<String>, Vec<String>) = candidates
            .into_iter()
            .filter(is_python)
            .partition(is_scoped);
        if free.is_empty() {
            scoped
        } else {
            free
        }
    }
}
