//! What the types are read from once every file is read: the definitions and
//! what each class extends, what the modules import, the standard library's
//! classes, and the files themselves.

use std::collections::{HashMap, HashSet, VecDeque};
use std::sync::{Arc, Mutex, PoisonError};

use super::answers::Kept;
use super::files::Store;
use super::fixtures::FixtureScope;
use crate::engine::base_search::Search;
use crate::engine::js_ts::calls::mro::linearized;
use crate::engine::merge::registry::last_part;
use crate::engine::merge::Label;
use crate::engine::py::bases::ClassSearch;
use crate::engine::py::facts::ENUM_BASES;
use crate::engine::py::linked::Linked;
use crate::engine::py::methods::Descriptors;
use crate::engine::py::reexports::Rules;
use crate::engine::py::stdlib::Library;
use crate::engine::py::{Claim, Interpreter, PYTHON_LANGUAGE};

const DOT: char = '.';
/// Before the line of a name several definitions share.
const LINE_MARKER: char = '@';
/// The file pytest reads a folder's fixtures from (`cs.PYTEST_CONFTEST`).
pub const CONFTEST: &str = "conftest.py";
/// How far up the linearisation goes (`_MAX_ALIAS_DEPTH`).
const MAX_BASES: usize = 32;

/// The project as every worker reads it.
pub struct View<'a> {
    pub linked: &'a Linked,
    pub store: Store<'a>,
    pub library: &'a Library<'a>,
    pub interpreter: &'a dyn Interpreter,
    pub kept: Kept,
    /// The fixtures of each class and module asked for so far, and whether it
    /// was read through a circle of imports.
    fixtures: Mutex<HashMap<String, (Arc<FixtureScope>, bool)>>,
    classes: ClassSearch<'a>,
    /// Each Python module that was read.
    claims: HashMap<&'a str, &'a Claim>,
    /// The decorators that make properties, and each class's bases by their
    /// last names (`class_inheritance`).
    descriptors: Descriptors<'a>,
    /// The classes directly in each module or class, by their own names.
    classes_in: HashMap<&'a str, Vec<&'a str>>,
    /// The `conftest.py` of each folder that has one.
    conftests: HashMap<&'a str, &'a str>,
    /// The classes of other languages by their own names.
    foreign: HashMap<&'a str, Vec<&'a str>>,
}

impl<'a> View<'a> {
    /// `library` is that of `linked`, read.
    pub fn new(
        linked: &'a Linked,
        library: &'a Library<'a>,
        interpreter: &'a dyn Interpreter,
    ) -> Self {
        let registry = &linked.index.registry;
        let own = registry.labels().iter();
        let own = own.filter(|(_, label)| **label == Label::Class);
        let others = linked.foreign.iter();
        let foreign_ = others.filter(|(_, label)| *label == Label::Class.name());
        let classes = own
            .map(|(name, _)| name)
            .chain(foreign_.map(|(name, _)| name));
        let mut classes_in: HashMap<&str, Vec<&str>> = HashMap::new();
        for (container, name) in classes.filter_map(|class| class.rsplit_once(DOT)) {
            classes_in.entry(container).or_default().push(name);
        }
        let conftests = linked.claims.iter().filter_map(|claim| {
            let (folder, name) = claim.path.rsplit_once('/').unwrap_or(("", &claim.path));
            (name == CONFTEST).then_some((folder, claim.module_qn.as_str()))
        });
        let mut foreign: HashMap<&str, Vec<&str>> = HashMap::new();
        let classes = linked.foreign.iter();
        for (name, _) in classes.filter(|(_, label)| *label == Label::Class.name()) {
            let natural = name
                .rsplit_once(LINE_MARKER)
                .map_or(name.as_str(), |(natural, _)| natural);
            foreign.entry(last_part(natural)).or_default().push(name);
        }
        let claims = linked.claims.iter();
        View {
            linked,
            store: Store::new(&linked.root, &linked.sources, interpreter),
            library,
            interpreter,
            kept: Kept::default(),
            fixtures: Mutex::default(),
            classes: ClassSearch {
                search: Search {
                    registry,
                    others: &linked.others,
                    walk_index: usize::MAX,
                    kinds: None,
                },
                tables: &linked.tables,
                foreign_types: &linked.foreign_types,
            },
            claims: claims
                .map(|claim| (claim.module_qn.as_str(), claim))
                .collect(),
            descriptors: Descriptors::new(registry, &linked.tables, &linked.bases),
            classes_in,
            conftests: conftests.collect(),
            foreign,
        }
    }

    /// The fixtures of the class or module `owner`, if they are known, and
    /// whether they were read through a circle of imports.
    pub fn fixture_scope(&self, owner: &str) -> Option<(Arc<FixtureScope>, bool)> {
        let known = self.fixtures.lock().unwrap_or_else(PoisonError::into_inner);
        known.get(owner).cloned()
    }

    pub fn keep_fixture_scopes(
        &self,
        scopes: HashMap<String, Arc<FixtureScope>>,
        is_circular: bool,
    ) {
        let mut known = self.fixtures.lock().unwrap_or_else(PoisonError::into_inner);
        let scopes = scopes.into_iter();
        known.extend(scopes.map(|(owner, scope)| (owner, (scope, is_circular))));
    }

    /// `function_registry.get(qn) == label`.
    pub fn is(&self, qualified_name: &str, label: Label) -> bool {
        match self.linked.index.registry.label(qualified_name) {
            Some(own) => own == label,
            None => {
                let foreign = self.linked.foreign.get(qualified_name);
                foreign.is_some_and(|held| held == label.name())
            }
        }
    }

    pub fn is_class(&self, qualified_name: &str) -> bool {
        self.is(qualified_name, Label::Class)
    }

    /// `qn in function_registry`.
    pub fn contains(&self, qualified_name: &str) -> bool {
        self.linked.index.registry.contains(qualified_name)
    }

    /// `function_registry.variants(qn)`: every definition of the natural name,
    /// the natural first.
    pub fn variants(&self, qualified_name: &str) -> Vec<&str> {
        let registry = &self.linked.index.registry;
        let natural = registry.labels().get_key_value(qualified_name);
        let natural = natural.map(|(name, _)| name.as_str());
        natural
            .into_iter()
            .chain(registry.variants(qualified_name))
            .collect()
    }

    /// What `module_qn` imports as `name` (`import_mapping`).
    pub fn target(&self, module_qn: &str, name: &str) -> Option<&str> {
        self.linked.tables.target(module_qn, name)
    }

    /// `target`, unless it is empty.
    pub fn imported(&self, module_qn: &str, name: &str) -> Option<&str> {
        let target = self.target(module_qn, name);
        target.filter(|target| !target.is_empty())
    }

    /// Whether `module_qn` is the name of a module, of any language.
    pub fn has_module(&self, module_qn: &str) -> bool {
        self.linked.index.modules.contains_key(module_qn)
    }

    pub fn is_python(&self, module_qn: &str) -> bool {
        let module = self.linked.index.modules.get(module_qn);
        module.is_some_and(|module| module.language == PYTHON_LANGUAGE)
    }

    /// The Python file of the module `module_qn`, if it was read.
    pub fn claim(&self, module_qn: &str) -> Option<&Claim> {
        self.claims.get(module_qn).copied()
    }

    /// `module_qn_for_entity`: the module a qualified name is in.
    pub fn module_of<'n>(&self, qualified_name: &'n str) -> Option<&'n str> {
        let mut around = std::iter::successors(Some(qualified_name), |name| {
            name.rsplit_once(DOT).map(|(outer, _)| outer)
        });
        around.next();
        around.find(|outer| self.has_module(outer))
    }

    /// `follow_reexports` by `python_star_rules`.
    pub fn follow(&self, qualified_name: &str) -> String {
        let registry = &self.linked.index.registry;
        let tables = &self.linked.tables;
        tables.follow(qualified_name, registry, Rules::Imports)
    }

    /// `_resolve_class_name`.
    pub fn class_named(&self, name: &str, module_qn: &str) -> Option<String> {
        self.classes.named(name, module_qn, false)
    }

    /// `_resolve_class_name` of the call resolver: an import of `name` that
    /// leads to no definition of the project does not count.
    pub fn registered_class_named(&self, name: &str, module_qn: &str) -> Option<String> {
        self.classes.named(name, module_qn, true)
    }

    /// `_module_language`: the language of the module a name is, or is in.
    pub fn language(&self, qualified_name: &str) -> Option<&'a str> {
        let mut around = std::iter::successors(Some(qualified_name), |name| {
            name.rsplit_once(DOT).map(|(outer, _)| outer)
        });
        let modules = &self.linked.index.modules;
        let module = around.find_map(|name| modules.get(name));
        module.map(|module| module.language.as_str())
    }

    /// The classes found by their own name alone (`simple_name_lookup`),
    /// sorted.
    pub fn classes_by_name(&self, name: &str) -> Vec<&str> {
        let registry = &self.linked.index.registry;
        let own = registry.named(name).map(String::as_str);
        let mut found: Vec<&str> = own.filter(|found| self.is_class(found)).collect();
        if let Some(foreign) = self.foreign.get(name) {
            found.extend(foreign);
            found.sort_unstable();
        }
        found
    }

    /// `function_registry.binds_non_method`.
    pub fn binds_non_method(&self, class_qn: &str, member: &str) -> bool {
        let members = self.linked.non_methods.get(class_qn);
        members.is_some_and(|members| members.contains(member))
    }

    pub fn parents(&self, class_qn: &str) -> &[&'a str] {
        self.descriptors.parents(class_qn)
    }

    /// `property_decorator`: whether a decorator of the module, as it is
    /// written, makes a property.
    pub fn makes_property(&self, decorator: &str, module_qn: &str) -> bool {
        self.descriptors.makes_property(decorator, module_qn)
    }

    /// The names of the classes directly in a module, but for those that start
    /// with two underscores, which `find_with_prefix` passes over.
    pub fn own_classes(&self, module_qn: &str) -> Vec<&str> {
        let own = self.classes_in.get(module_qn).into_iter().flatten();
        own.copied()
            .filter(|name| !name.starts_with("__"))
            .collect()
    }

    /// The modules of the `conftest.py` files beside the module and above it,
    /// the nearest first.
    pub fn conftests_above(&self, module_qn: &str) -> Vec<&str> {
        let path = self.claim(module_qn).map_or("", |claim| &claim.path);
        let parent = |path: &str| path.rfind('/').unwrap_or(0);
        let folders = std::iter::successors(Some(&path[..parent(path)]), |folder| {
            (!folder.is_empty()).then(|| &folder[..parent(folder)])
        });
        folders
            .filter_map(|folder| self.conftests.get(folder).copied())
            .filter(|conftest| *conftest != module_qn)
            .collect()
    }

    /// Whether one of the ways up from the class passes more than `MAX_BASES`
    /// bases, as each way round a circle does.
    fn is_too_high(&self, class_qn: &str) -> bool {
        let mut level = HashSet::from([class_qn]);
        for _ in 0..=MAX_BASES {
            let above = level.iter().flat_map(|class| self.parents(class));
            level = above.copied().collect();
        }
        !level.is_empty()
    }

    /// `_get_mro`: the class and those above it, in the order their members
    /// are looked up in; as they are met where they have no such order.
    pub fn order(&self, class_qn: &str) -> Vec<String> {
        let bases_of = |class: &str| -> Vec<String> {
            let parents = self.parents(class).iter();
            parents.map(|parent| (*parent).to_owned()).collect()
        };
        let order = (!self.is_too_high(class_qn))
            .then(|| linearized(class_qn, bases_of))
            .flatten();
        order.unwrap_or_else(|| {
            let mut order: Vec<String> = Vec::new();
            let mut seen: HashSet<&str> = HashSet::new();
            let mut pending: VecDeque<&str> = VecDeque::from([class_qn]);
            while let Some(class) = pending.pop_front() {
                if seen.insert(class) {
                    order.push(class.to_owned());
                    pending.extend(self.parents(class));
                }
            }
            order
        })
    }

    /// `is_python_enum(self._get_mro(qn))`.
    pub fn is_enum(&self, class_qn: &str) -> bool {
        let order = self.order(class_qn);
        order
            .iter()
            .any(|class| ENUM_BASES.contains(&class.as_str()))
    }
}
