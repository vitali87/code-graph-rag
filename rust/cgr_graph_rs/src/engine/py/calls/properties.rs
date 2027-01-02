//! The methods that reading, writing and deleting an attribute run
//! (`_ingest_property_accesses` in `codebase_rag/parsers/call_processor.py`):
//! the getter, the setter and the deleter of a property.

use std::collections::{HashMap, HashSet};

use super::body::Body;
use super::edges::{Edge, Writing};
use super::text::{without_none, DOT};
use super::Verdict;
use crate::engine::go::calls::walk::CALLS;
use crate::engine::js_ts::extras::natural_qn;
use crate::engine::merge::registry::last_part;
use crate::engine::merge::Label;
use crate::engine::py::syntax as py;
use crate::engine::py::types::expressions::marked_place;
use crate::engine::py::types::receivers::{has_decorator, receiver, receiver_is_the_class};
use crate::engine::py::types::scopes::parameter_names;
use crate::engine::py::types::syntax_node::Syn;
use crate::engine::py::types::Types;

/// What a property of a class itself is decorated with
/// (`cs.PY_CLASS_PROPERTY_DECORATORS`).
const CLASS_PROPERTY: &str = "classproperty";
/// The annotations of a parameter that takes a class
/// (`cs.PY_CLASS_OBJECT_TYPES`).
const CLASS_OBJECTS: [&str; 2] = ["type", "Type"];
/// What unpacks the value of an assignment into several targets
/// (`_PY_PROPERTY_TARGETS`).
const UNPACKING: [&str; 8] = [
    py::PATTERN_LIST,
    py::TUPLE_PATTERN,
    py::LIST_PATTERN,
    py::LIST_SPLAT_PATTERN,
    py::PARENTHESIZED_EXPRESSION,
    py::EXPRESSION_LIST,
    py::TUPLE,
    py::LIST,
];

/// What a place does to an attribute.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum Role {
    Getter,
    Setter,
    Deleter,
}

impl Role {
    const EACH: [(&'static str, Role); 3] = [
        ("getter", Role::Getter),
        ("setter", Role::Setter),
        ("deleter", Role::Deleter),
    ];
}

/// The properties of the project's Python classes.
#[derive(Debug, Default)]
pub struct Properties {
    /// Each by its qualified name, with what its own decorator says it does
    /// (`mark_property`, `mark_python_accessor`).
    methods: HashMap<String, Option<Role>>,
    /// Their names without the classes'.
    names: HashSet<String>,
}

impl Properties {
    /// Note the method `name`, where it is a property or an accessor of one:
    /// `@size.setter` of a method `size`.
    pub fn mark(&mut self, name: &str, is_property: bool, decorators: &[String]) {
        let leaf = last_part(natural_qn(name));
        let role = decorators.iter().find_map(|decorator| {
            let decorator = decorator.strip_prefix('@').unwrap_or(decorator);
            let (owner, attribute) = decorator.rsplit_once(DOT)?;
            let role = Role::EACH.iter().find(|(spelled, _)| *spelled == attribute);
            role.filter(|_| last_part(owner) == leaf)
                .map(|(_, role)| *role)
        });
        if is_property || role.is_some() {
            self.methods.insert(name.to_owned(), role);
            self.names.insert(leaf.to_owned());
        }
    }

    pub fn has(&self, qualified_name: &str) -> bool {
        self.methods.contains_key(qualified_name)
    }

    /// `python_property_target`: which of `variants`, the definitions of one
    /// property's name, does `role`.
    fn target(&self, mut variants: Vec<String>, role: Role) -> Option<String> {
        variants.sort_by_cached_key(|name| marked_place(name).unwrap_or((0, 0)));
        let mut found = None;
        for variant in variants {
            let accessor = self.methods.get(&variant).copied();
            // A new `@property`, or a plain def, starts again.
            if accessor.flatten().is_none() {
                found = None;
            }
            if accessor.is_some_and(|accessor| accessor.unwrap_or(Role::Getter) == role) {
                found = Some(variant);
            }
        }
        found
    }
}

/// `_python_target_roles`: what `target` runs as a target of `parent`; None
/// where that neither writes nor deletes it.
fn written_by<'f>(parent: Syn<'f>, target: Syn<'f>) -> Option<&'static [Role]> {
    const WRITES: &[Role] = &[Role::Setter];
    match parent.kind() {
        py::DELETE_STATEMENT => return Some(&[Role::Deleter]),
        py::AS_PATTERN_TARGET => return Some(WRITES),
        _ => {}
    }
    if parent.field(py::FIELD_LEFT) != Some(target) {
        return None;
    }
    match parent.kind() {
        py::AUGMENTED_ASSIGNMENT => Some(&[Role::Getter, Role::Setter]),
        // `self.size: int` gives it no value.
        py::ASSIGNMENT if parent.field(py::FIELD_RIGHT).is_none() => Some(&[]),
        py::ASSIGNMENT | py::FOR_STATEMENT | py::FOR_IN_CLAUSE => Some(WRITES),
        _ => None,
    }
}

/// `_python_property_roles`: what the place of `read` does to it.
fn roles_of(read: Syn<'_>) -> &'static [Role] {
    let mut current = read;
    for parent in read.around() {
        if let Some(roles) = written_by(parent, current) {
            return roles;
        }
        if !parent.one_of(&UNPACKING) {
            break;
        }
        current = parent;
    }
    &[Role::Getter]
}

fn is_called(read: Syn<'_>) -> bool {
    let parent = read.parent().filter(|parent| parent.is(py::CALL));
    parent.and_then(|call| call.field(py::FIELD_FUNCTION)) == Some(read)
}

impl<'f> Body<'f, '_> {
    /// The edges to the properties that the caller's own attributes run.
    pub fn properties(&self) -> Vec<Edge> {
        let properties = &self.resolver.view().linked.properties;
        let mut edges = Vec::new();
        if properties.names.is_empty() {
            return edges;
        }
        let mut pending = self.node.children();
        while let Some(node) = pending.pop() {
            if node.one_of(&[py::FUNCTION_DEFINITION, py::CLASS_DEFINITION]) {
                continue;
            }
            if node.is(py::ATTRIBUTE) && !is_called(node) {
                let text = node.text();
                if properties.names.contains(last_part(&text)) {
                    self.access(&mut edges, node, &text);
                }
            }
            pending.extend(node.children());
        }
        edges
    }

    /// The edges of the attribute `read` for each type its object may have.
    fn access(&self, edges: &mut Vec<Edge>, read: Syn<'f>, text: &str) {
        let object = read.field(py::FIELD_OBJECT);
        let views = object.and_then(|object| {
            let found = self.read_types(object, self.types)?;
            let name = object.text();
            let view = |held| {
                let mut types = self.types.clone();
                types.insert(name.clone().into_owned(), held);
                types
            };
            Some(found.into_iter().map(view).collect::<Vec<Types>>())
        });
        match views {
            Some(views) => {
                for types in views {
                    self.access_as(edges, read, text, &types);
                }
            }
            None => self.access_as(edges, read, text, self.types),
        }
    }

    /// `_emit_property_access`.
    fn access_as(&self, edges: &mut Vec<Edge>, read: Syn<'f>, text: &str, types: &Types) {
        let Some(property) = self.property(read, text, types) else {
            return;
        };
        let properties = &self.resolver.view().linked.properties;
        let mut writing = Writing::new(self, read);
        for role in roles_of(read) {
            let target = properties.target(writing.variants(&property), *role);
            if let Some(target) = target.filter(|target| Some(target.as_str()) != self.name) {
                writing.write(CALLS, (Label::Method.name().to_owned(), target));
            }
        }
        edges.extend(writing.edges());
    }

    /// `_resolve_python_property`: the property that `read` names.
    fn property(&self, read: Syn<'f>, text: &str, types: &Types) -> Option<String> {
        let mut object = read.field(py::FIELD_OBJECT)?;
        while object.is(py::PARENTHESIZED_EXPRESSION) {
            object = object.first()?;
        }
        let spelled = object.text();
        if object.is(py::CALL) {
            let found = self.resolved(text, types, Some(read.start()))?;
            let is_exact = matches!(self.resolver.verdict(), Verdict::Exact);
            return is_exact.then_some(found.qualified_name);
        }
        let of_class = self.class.filter(|_| {
            receiver(self.node).is_some_and(|name| name == spelled)
                && !self.is_argument_around(read, &spelled)
        });
        let (owner, through_class) = match of_class {
            Some(class) => (class.to_owned(), self.holds_the_class(types.get(&*spelled))),
            None if self.resolver.is_guessed(&self.site(text, types, None)) => return None,
            None => self.object_class(object, &spelled, types)?,
        };
        let found = self.resolver.classes().method(&owner, last_part(text))?;
        let name = found.qualified_name;
        (self.is_run(&name, through_class)).then_some(name)
    }

    /// `_python_lambda_rebinds`: whether `read` stands in a lambda of the
    /// caller that takes `name`.
    fn is_argument_around(&self, read: Syn<'f>, name: &str) -> bool {
        let mut inner = read;
        for around in read.around() {
            if around == self.node {
                break;
            }
            let is_body = || around.field(py::FIELD_BODY) == Some(inner);
            if around.is(py::LAMBDA)
                && is_body()
                && parameter_names(around).iter().any(|held| held == name)
            {
                return true;
            }
            inner = around;
        }
        false
    }

    /// `_python_receiver_is_class`: whether the method's receiver, of the type
    /// `held`, is the class itself.
    fn holds_the_class(&self, held: Option<&String>) -> bool {
        receiver_is_the_class(self.node)
            || held.is_some_and(|held| self.resolver.class_held(held, self.module_qn).is_some())
    }

    /// `_python_property_receiver`: the class whose member an attribute of
    /// `object` is, and whether `object` is the class itself.
    fn object_class(
        &self,
        object: Syn<'f>,
        spelled: &str,
        types: &Types,
    ) -> Option<(String, bool)> {
        let held = types.get(spelled).filter(|held| !held.is_empty()).cloned();
        let held = held.or_else(|| {
            let infer = self.resolver.infer;
            let found = infer.inline_type(spelled, self.module_qn, types);
            found.ok().flatten()
        });
        let named = held.as_deref().filter(|held| !held.is_empty());
        let owner = self.owner_named(named.unwrap_or(spelled))?;
        let is_class = held.is_none() || object.is(py::IDENTIFIER) && self.takes_a_class(spelled);
        Some((owner, is_class))
    }

    /// `_python_class_parameter`: whether `name` is a parameter that takes a
    /// class, `type[Box]`.
    fn takes_a_class(&self, name: &str) -> bool {
        let annotated = self.resolver.infer.annotated_parameters(self.node);
        let Some((wrapper, arguments)) = annotated.get(name).and_then(|held| held.split_once('['))
        else {
            return false;
        };
        let target = self.resolver.view().target(self.module_qn, wrapper);
        !arguments.is_empty() && CLASS_OBJECTS.contains(&last_part(target.unwrap_or(wrapper)))
    }

    /// `_python_property_owner`: the class that `name` is in the module, or in
    /// a definition around the caller.
    fn owner_named(&self, name: &str) -> Option<String> {
        let (resolver, module_qn) = (self.resolver, self.module_qn);
        let view = resolver.view();
        let name = without_none(name);
        if name.contains(DOT) {
            let followed = view.follow(name);
            if view.is_class(&followed) {
                return Some(followed);
            }
            return resolver.infer.dotted_class(name, module_qn, false);
        }
        let around = resolver.in_scopes_around(&self.site(name, self.types, None));
        if let Some(found) = around.filter(|hit| hit.is(Label::Class)) {
            return Some(found.qualified_name);
        }
        let imported = view
            .target(module_qn, name)
            .filter(|target| !target.is_empty());
        let own = || format!("{module_qn}{DOT}{name}");
        let owner = view.follow(&imported.map_or_else(own, str::to_owned));
        view.is_class(&owner).then_some(owner)
    }

    /// `_python_property_runs`: whether the method `name` is a property that
    /// runs on an instance, or `through_class` on the class.
    fn is_run(&self, name: &str, through_class: bool) -> bool {
        if !self.resolver.view().linked.properties.has(name) {
            return false;
        }
        let method = || self.resolver.infer.method_node(name);
        !through_class || method().is_some_and(|method| has_decorator(method, CLASS_PROPERTY))
    }
}
