//! The definitions of a project by their names alone, which a call that no
//! binding explains is matched by (`_try_resolve_via_trie` and the methods it
//! asks in `codebase_rag/parsers/call_resolver.py`).

use std::collections::{HashMap, HashSet, VecDeque};
use std::sync::{Arc, OnceLock};

use super::classes::{Classes, Hit};
use super::text::{joined, own_name, DOT};
use crate::engine::js_ts::extras::natural_qn;
use crate::engine::merge::registry::{container_of, last_part};
use crate::engine::merge::Label;
use crate::engine::py::types::syntax_node::Syn;
use crate::engine::py::visible::{keep, kept, Kept};
use crate::engine::py::PYTHON_LANGUAGE;

/// What every star import's key starts with (`cs.GLOB_ALL`).
const STAR: char = '*';
/// What the parts of a name that no search by a prefix looks into start with
/// (`cs.TRIE_INTERNAL_PREFIX`).
pub const INTERNAL: &str = "__";
/// The definitions whose own are seen only inside them
/// (`_SCOPING_PARENT_TYPES`).
pub const SCOPING: [Label; 2] = [Label::Function, Label::Method];

pub struct Names<'a> {
    pub classes: &'a Classes<'a>,
    /// The definitions of other languages by the last part of their names.
    foreign: HashMap<&'a str, Vec<&'a str>>,
    /// Every name that a definition is under (`has_prefix`).
    namespaces: HashSet<&'a str>,
    /// What a Python call can mean by each name (`_nameable_candidates`).
    nameable: Kept<String, Arc<Vec<String>>>,
    /// The definitions by the line from 1 and the byte column they start at,
    /// each as its place among the registered.
    located: OnceLock<HashMap<(usize, usize), Vec<usize>>>,
}

/// Whether `name` is `module` or is in it, which may be written without the
/// packages around it (`_qn_within`).
fn is_within(name: &str, module: &str) -> bool {
    let inside = name.strip_prefix(module);
    !module.is_empty()
        && (inside.is_some_and(|inside| inside.starts_with(DOT))
            || name.contains(&format!("{DOT}{module}{DOT}")))
}

/// `_place_may_bind`.
fn may_bind(name: &str, called: &str, place: &str) -> bool {
    let (owner, own) = place.rsplit_once(DOT).unwrap_or(("", place));
    name == place || ends_with(name, place) || own == called && is_within(name, owner)
}

/// Whether the last parts of `name` are `parts`, and there are more.
fn ends_with(name: &str, parts: &str) -> bool {
    let before = name.strip_suffix(parts);
    before.is_some_and(|before| before.ends_with(DOT))
}

/// `_import_distance_fast`.
fn distance(name: &str, module_qn: &str) -> isize {
    let (names, modules) = (name.split(DOT), module_qn.split(DOT));
    let longest = names.clone().count().max(modules.clone().count());
    let shared = names.zip(modules).take_while(|(one, other)| one == other);
    let apart = longest - shared.count();
    let package = module_qn.rsplit_once(DOT).map(|(package, _)| package);
    let inside = package.and_then(|package| name.strip_prefix(package));
    let is_beside = inside.is_some_and(|inside| inside.starts_with(DOT));
    isize::try_from(apart).unwrap_or(isize::MAX) - isize::from(is_beside)
}

impl<'a> Names<'a> {
    pub fn new(classes: &'a Classes<'a>) -> Self {
        let linked = classes.view.linked;
        let mut foreign: HashMap<&str, Vec<&str>> = HashMap::new();
        for name in linked.foreign.keys() {
            let (written, natural) = (last_part(name), last_part(natural_qn(name)));
            foreign.entry(written).or_default().push(name);
            if natural != written {
                foreign.entry(natural).or_default().push(name);
            }
        }
        let own = linked.index.registry.labels().keys();
        let mut namespaces = HashSet::new();
        for name in own.chain(linked.foreign.keys()) {
            let mut namespace = name.as_str();
            while namespaces.insert(namespace) {
                match namespace.rsplit_once(DOT) {
                    Some((around, last)) if !last.starts_with(INTERNAL) => namespace = around,
                    _ => break,
                }
            }
        }
        Names {
            classes,
            foreign,
            namespaces,
            nameable: Kept::default(),
            located: OnceLock::new(),
        }
    }

    /// `_recorded_caller`: the definition of the module that `node` is.
    pub fn defined_at(&self, module_qn: &str, node: Syn<'_>) -> Option<&'a str> {
        let view = self.classes.view;
        let registered = view.linked.index.registry.registered();
        let located = self.located.get_or_init(|| {
            let mut located: HashMap<_, Vec<usize>> = HashMap::new();
            for (number, made) in registered.iter().enumerate() {
                let place = (made.line, made.column);
                located.entry(place).or_default().push(number);
            }
            located
        });
        let (name, start) = (node.name()?, node.node.start_position());
        let found = located.get(&(start.row + 1, start.column))?;
        let mut found = found.iter().map(|number| &registered[*number]);
        let found = found.find(|made| {
            made.name == name && view.module_of(&made.qualified_name) == Some(module_qn)
        });
        found.map(|made| made.qualified_name.as_str())
    }

    /// `_import_target_is_a_namespace`: whether `name` is a class, or no
    /// definition and has some under it.
    pub fn is_namespace(&self, name: &str) -> bool {
        match self.classes.label(name) {
            Some(label) => label == Label::Class.name(),
            None => self.namespaces.contains(name),
        }
    }

    /// `function_registry.find_ending_with(name)`, for a name without a dot,
    /// in no order.
    pub fn named(&self, name: &str) -> impl Iterator<Item = &str> {
        let registry = &self.classes.view.linked.index.registry;
        let own = registry.named(name).map(String::as_str);
        own.chain(self.foreign.get(name).into_iter().flatten().copied())
    }

    /// Whether a definition's last parts are `parts`, found by the last of
    /// them.
    pub fn any_ends_with(&self, name: &str, parts: &str) -> bool {
        self.named(name).any(|found| ends_with(found, parts))
    }

    /// The methods `class.method` by their last two parts.
    pub fn methods_named(&self, class: &str, method: &str) -> Vec<&str> {
        let parts = joined(class, method);
        let found = self.named(method);
        found.filter(|found| ends_with(found, &parts)).collect()
    }

    /// `_nameable_candidates`: what a Python call can mean by `name`, of any
    /// module, before what is another function's own.
    pub fn nameable(&self, name: &str) -> Arc<Vec<String>> {
        let key = name.to_owned();
        if let Some(known) = kept(&self.nameable, &key) {
            return known;
        }
        let view = self.classes.view;
        let is_reachable = |found: &&str| {
            let language = view.language(found);
            language.is_none_or(|language| language == PYTHON_LANGUAGE)
        };
        let reachable: Vec<&str> = self.named(name).filter(is_reachable).collect();
        let is_scoped = |found: &str| {
            let around = container_of(found);
            SCOPING.iter().any(|label| view.is(around, *label))
        };
        let mut found: Vec<&str> = reachable
            .iter()
            .copied()
            .filter(|found| !is_scoped(found))
            .collect();
        if found.is_empty() {
            found = reachable;
        }
        let found = Arc::new(found.into_iter().map(str::to_owned).collect::<Vec<_>>());
        keep(&self.nameable, key, Arc::clone(&found));
        found
    }

    /// `_in_python_module`: whether a definition is the module's own, not that
    /// of a module in it.
    fn is_in(&self, name: &str, module_qn: &str) -> bool {
        let inside = name.strip_prefix(module_qn);
        if !inside.is_some_and(|inside| inside.starts_with(DOT)) {
            return false;
        }
        let mut around = std::iter::successors(Some(name), |name| {
            name.rsplit_once(DOT).map(|(outer, _)| outer)
        });
        around.next();
        let mut between = around.take_while(|outer| outer.len() > module_qn.len());
        !between.any(|outer| self.classes.view.has_module(outer))
    }

    /// `_python_import_sources`: what an import of `module_qn` binds `name`
    /// to, or may by a star.
    fn sources(&self, module_qn: &str, name: &str) -> Vec<String> {
        let tables = &self.classes.view.linked.tables;
        if let Some(target) = tables.target(module_qn, name) {
            return vec![target.to_owned()];
        }
        let imports = tables.imports(module_qn).iter();
        let stars = imports.filter(|(key, _)| key.starts_with(STAR));
        stars.map(|(_, source)| joined(source, name)).collect()
    }

    /// `_python_binding_places`: every name that `name` may stand for in the
    /// module, from import to import.
    fn places(&self, name: &str, module_qn: &str) -> HashSet<String> {
        let mut places = HashSet::new();
        let mut pending: VecDeque<String> = self.sources(module_qn, name).into();
        while let Some(place) = pending.pop_front() {
            if places.contains(&place) {
                continue;
            }
            if self.classes.label(&place).is_none() {
                let (owner, own) = place.rsplit_once(DOT).unwrap_or(("", &place));
                pending.extend(self.sources(owner, own));
            }
            places.insert(place);
        }
        places
    }

    /// `_drop_unreachable_bare_names`, for a name that no receiver goes before:
    /// the module's own definitions, and those an import may bring.
    pub fn retain_reachable(&self, found: &mut Vec<&str>, name: &str, module_qn: &str) {
        let places = self.places(name, module_qn);
        let is_reachable = |found: &str| {
            !self.classes.view.is(found, Label::Method)
                && places.iter().any(|place| may_bind(found, name, place))
        };
        found.retain(|found| self.is_in(found, module_qn) || is_reachable(found));
    }

    /// `_best_trie_candidate`: the nearest one that runs itself.
    pub fn best(&self, found: &[&str], module_qn: &str) -> Option<Hit<'a>> {
        let best = match found {
            [only] => *only,
            _ => found.iter().copied().min_by_key(|name| {
                let is_abstract = self.classes.is_abstract(name);
                (is_abstract, distance(name, module_qn), *name)
            })?,
        };
        self.classes.hit(best.to_owned())
    }

    /// The definitions a call may mean by the last part of its name alone.
    pub fn candidates(&self, call_name: &str) -> Arc<Vec<String>> {
        self.nameable(own_name(call_name))
    }
}
