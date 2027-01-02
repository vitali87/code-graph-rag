//! What a test, a cast or an item of a container says a receiver is where it
//! is read (`codebase_rag/parsers/py/receiver_types.py`): `isinstance(x,
//! Store)`, `cast(Store, x)`, `items[0]`, `for name, store in by_name.items()`.
//! The type map has one type for the variable in the whole caller, or none.

use super::body::Body;
use super::flow::{Binding, Kind, ISINSTANCE};
use super::module_names::Holds;
use super::text::{head_and_rest, DOT};
use crate::engine::ignore::python_str::strip;
use crate::engine::py::syntax as py;
use crate::engine::py::types::annotations::{is_dotted_name, reduce_optional};
use crate::engine::py::types::around::binds_around;
use crate::engine::py::types::lookups::head_of;
use crate::engine::py::types::syntax_node::Syn;
use crate::engine::py::types::Types;

pub const ENUMERATE: &str = "enumerate";
pub const ZIP: &str = "zip";
pub const NEXT: &str = "next";
const ITER: &str = "iter";
/// The methods of a mapping that give its values, with their keys or without.
pub const ITEMS: &str = "items";
pub const VALUES: &str = "values";
pub const CAST: &str = "cast";
pub const CAST_MODULES: [&str; 2] = ["typing", "typing_extensions"];
/// The mappings whose annotation says what they hold
/// (`cs.PY_MAPPING_ANNOTATIONS`).
const MAPPINGS: [&str; 4] = ["dict", "Dict", "Mapping", "MutableMapping"];
/// The containers an index gives an item of (`cs.PY_INDEXABLE_ANNOTATIONS`).
const INDEXABLE: [&str; 8] = [
    "list",
    "List",
    "Sequence",
    "MutableSequence",
    "tuple",
    "Tuple",
    "deque",
    "Deque",
];
const UNPACKED: [&str; 3] = [py::PATTERN_LIST, py::TUPLE_PATTERN, py::LIST_PATTERN];
const INT: &str = "int";
const COMMA: char = ',';
/// How many copies (`rows = items`) a container is followed through
/// (`_MAX_COPIES`).
const MOST_COPIES: usize = 8;

/// Whether `target` is `cast` of `typing` (`cs.PY_CAST_FUNCTIONS`).
pub fn is_cast(target: &str) -> bool {
    let (module, name) = target.rsplit_once(DOT).unwrap_or(("", target));
    name == CAST && CAST_MODULES.contains(&module)
}

/// Where an expression is read: the types of the variables there, and the
/// comprehensions' clauses and the lambdas around it.
#[derive(Clone, Copy)]
pub struct Place<'p, 'f> {
    pub types: &'p Types,
    pub binders: &'p [Syn<'f>],
}

impl Place<'_, '_> {
    fn binds(&self, name: &str) -> bool {
        self.binders
            .iter()
            .any(|binder| binds_around(*binder, name))
    }

    fn type_of(&self, name: &str) -> String {
        self.types.get(name).cloned().unwrap_or_default()
    }
}

/// `_arguments`.
fn arguments(call: Syn<'_>) -> Vec<Syn<'_>> {
    let arguments = call.field(py::FIELD_ARGUMENTS);
    arguments.map(Syn::named).unwrap_or_default()
}

/// `_target_index`: which of the values a target takes `name` gets.
fn place_in(target: Syn<'_>, name: &str) -> Option<usize> {
    if target.is(py::IDENTIFIER) {
        return target.spells(name).then_some(0);
    }
    if !target.one_of(&UNPACKED) {
        return None;
    }
    let parts = target.named();
    let at = parts.iter().position(|part| part.spells(name))?;
    let is_star = |part: &Syn<'_>| part.is(py::LIST_SPLAT_PATTERN);
    (!parts[..=at].iter().any(is_star)).then_some(at)
}

/// `_written_annotation`: how the assignment of `value` annotates its target.
fn written_type(value: Syn<'_>) -> String {
    let assignment = value.parent().filter(|parent| parent.is(py::ASSIGNMENT));
    let annotation = assignment.and_then(|parent| parent.field(py::FIELD_TYPE));
    strip(&annotation.map(Syn::text).unwrap_or_default()).to_owned()
}

/// The last name of an annotation without its arguments, and those with the
/// bracket that closes them.
fn container(annotation: &str) -> (&str, &str, &str) {
    let (base, arguments) = annotation.split_once('[').unwrap_or((annotation, ""));
    (base, base.rsplit(DOT).next().unwrap_or(base), arguments)
}

/// Both of two arguments; None for any other number (`_split_top_level`).
fn two_of(arguments: &str) -> Option<(&str, &str)> {
    let mut depth = 0_usize;
    let mut comma = None;
    for (at, character) in arguments.char_indices() {
        match character {
            '[' | '(' => depth += 1,
            ']' | ')' => depth = depth.saturating_sub(1),
            COMMA if depth == 0 => {
                if comma.replace(at).is_some() {
                    return None;
                }
            }
            _ => {}
        }
    }
    let at = comma?;
    Some((strip(&arguments[..at]), strip(&arguments[at + 1..])))
}

impl<'f> Body<'f, '_> {
    /// `_type_name`: the one class an annotation names.
    fn class_named(&self, text: &str) -> Option<String> {
        let name = reduce_optional(strip(text));
        let is_name = is_dotted_name(name, self.resolver.view().interpreter);
        is_name.then(|| name.to_owned())
    }

    fn shadows(&self, name: &str) -> bool {
        self.parameters.contains(name) || self.binds(name)
    }

    /// What the module binds `name` to, where it binds it.
    fn held(&self, name: &str) -> Option<Holds> {
        self.resolver.names_in(self.module_qn).get(name).cloned()
    }

    fn import(&self, name: &str) -> Option<&str> {
        self.resolver.view().target(self.module_qn, name)
    }

    /// Whether `name` is still Python's own.
    fn is_builtin(&self, name: &str) -> bool {
        !self.shadows(name) && self.import(name).is_none() && self.held(name).is_none()
    }

    /// `_imported`: what an import binds `name` to, unless the caller or the
    /// module gives it another value.
    fn imported(&self, name: &str) -> Option<&str> {
        let is_import = |held| matches!(held, Holds::Import | Holds::Package);
        let held = self.held(name).is_none_or(is_import);
        let target = self.import(name).filter(|_| held && !self.shadows(name));
        target.filter(|target| !target.is_empty())
    }

    /// `_class_name`: the class a test or a cast names, if the name still
    /// means it there.
    fn tested_class(&self, class: Syn<'f>) -> Option<String> {
        let name = self.class_named(&class.text())?;
        let head = head_of(&name);
        let is_lost = self.shadows(head) || self.held(head) == Some(Holds::Unknown);
        (!is_lost).then_some(name)
    }

    /// `replaced`: whether the container `written` starts with a name that
    /// holds another value on some path.
    pub fn is_replaced(&self, written: &str, binders: &[Syn<'f>]) -> bool {
        let root = head_of(written);
        let flow = || self.flow();
        binders.iter().any(|binder| binds_around(*binder, root))
            || flow().rebinds(root)
            || self.parameters.contains(root) && flow().tracks(root)
    }

    /// `_container`: how a container is annotated where `expression` reads it;
    /// empty where that cannot be told.
    fn container_at(
        &self,
        expression: Option<Syn<'f>>,
        place: Place<'_, 'f>,
        copies: usize,
    ) -> String {
        let Some(expression) = expression else {
            return String::new();
        };
        let name = expression.text();
        let root = head_of(&name);
        if place.binds(root) {
            return String::new();
        }
        let flow = self.flow();
        if !expression.is(py::IDENTIFIER) {
            let is_rebound = flow.rebinds(root);
            return if is_rebound {
                String::new()
            } else {
                place.type_of(&name)
            };
        }
        if !flow.tracks(&name) {
            return place.type_of(&name);
        }
        let mut bindings = flow.reads(expression).unwrap_or_default();
        if !self.parameters.contains(name.as_ref()) && bindings.len() > 1 {
            // A local read before it is bound raises: no value reaches it.
            bindings.retain(|binding| !binding.is_entry());
        }
        let held = bindings.iter();
        let mut held = held.map(|binding| self.held_by(binding, &name, place, copies));
        let first = held.next().unwrap_or_default();
        if held.all(|other| other == first) {
            first
        } else {
            String::new()
        }
    }

    /// `_bound_container`.
    fn held_by(
        &self,
        binding: &Binding<'f>,
        name: &str,
        place: Place<'_, 'f>,
        copies: usize,
    ) -> String {
        let value = binding.value.filter(|_| binding.kind == Kind::Assign);
        if let Some(value) = value {
            let annotation = written_type(value);
            if !annotation.is_empty() {
                return annotation;
            }
            if value.is(py::IDENTIFIER) {
                return if copies < MOST_COPIES {
                    self.container_at(Some(value), place, copies + 1)
                } else {
                    String::new()
                };
            }
        }
        if !self.flow().rebinds(name) && !self.parameters.contains(name) {
            // It is bound once, so the type map has its type.
            return place.type_of(name);
        }
        let found = self.binding_type(binding, name, place.types);
        found.unwrap_or_default()
    }

    fn is_standard(&self, head: &str) -> bool {
        let infer = self.resolver.infer;
        infer.is_standard_container(head, self.module_qn)
    }

    fn element_type(&self, annotation: &str) -> Option<String> {
        let infer = self.resolver.infer;
        infer.element_type(annotation, self.module_qn)
    }

    /// `_mapping`: the types of a mapping's keys and of its values.
    fn mapping(
        &self,
        expression: Option<Syn<'f>>,
        place: Place<'_, 'f>,
    ) -> Option<(String, String)> {
        let annotation = self.container_at(expression, place, 0);
        let (base, name, arguments) = container(&annotation);
        let arguments = arguments.strip_suffix(']')?;
        if !MAPPINGS.contains(&name) || !self.is_standard(base) {
            return None;
        }
        let (key, value) = two_of(arguments)?;
        Some((key.to_owned(), value.to_owned()))
    }

    /// `_element`: what going over a container gives.
    fn element(&self, expression: Syn<'f>, place: Place<'_, 'f>) -> Option<String> {
        if let Some((key, _)) = self.mapping(Some(expression), place) {
            return self.class_named(&key);
        }
        self.element_type(&self.container_at(Some(expression), place, 0))
    }

    /// `_iteration`: what a `for` clause over a call gives the name `name` of
    /// its target.
    fn iterated(&self, clause: Syn<'f>, name: &str, place: Place<'_, 'f>) -> Option<String> {
        let target = clause.field(py::FIELD_LEFT)?;
        let source = clause.field(py::FIELD_RIGHT);
        let source = source.filter(|source| source.is(py::CALL))?;
        let at = place_in(target, name)?;
        let function = source.field(py::FIELD_FUNCTION)?;
        let arguments = arguments(source);
        if function.is(py::ATTRIBUTE) {
            return self.viewed(function, target, at, &arguments, place);
        }
        let callee = function.text();
        if target.is(py::IDENTIFIER) || !self.is_builtin(&callee) {
            return None;
        }
        let count = target.node.named_child_count();
        if callee == ENUMERATE && !arguments.is_empty() && count == 2 {
            return if at == 0 {
                Some(INT.to_owned())
            } else {
                self.element(arguments[0], place)
            };
        }
        if callee == ZIP {
            let values = arguments.into_iter();
            let values = values.filter(|held| !held.is(py::KEYWORD_ARGUMENT));
            let values: Vec<Syn<'f>> = values.collect();
            if values.len() == count {
                return self.element(values[at], place);
            }
        }
        None
    }

    /// `_mapping_view`: `for value in m.values()`, `for key, value in
    /// m.items()`.
    fn viewed(
        &self,
        function: Syn<'f>,
        target: Syn<'f>,
        at: usize,
        arguments: &[Syn<'f>],
        place: Place<'_, 'f>,
    ) -> Option<String> {
        let method = function.field(py::FIELD_ATTRIBUTE)?.text();
        let (is_key, fits) = if method == VALUES {
            (false, target.is(py::IDENTIFIER))
        } else {
            let is_pair = target.node.named_child_count() == 2;
            (at == 0, method == ITEMS && is_pair)
        };
        if !arguments.is_empty() || !fits {
            return None;
        }
        let (key, value) = self.mapping(function.field(py::FIELD_OBJECT), place)?;
        self.class_named(if is_key { &key } else { &value })
    }

    /// `_expression`: what an item, a cast or a `next(iter(…))` is.
    fn read(&self, value: Syn<'f>, place: Place<'_, 'f>) -> Option<String> {
        match value.kind() {
            py::SUBSCRIPT => self.item(value, place),
            py::CALL => {
                let cast = self.cast(value);
                cast.or_else(|| self.first_element(value, place))
            }
            _ => None,
        }
    }

    /// `_item`: `items[0]`, `by_name[key]`.
    fn item(&self, subscript: Syn<'f>, place: Place<'_, 'f>) -> Option<String> {
        let parts = subscript.named();
        if parts.len() != 2 || parts.iter().any(|part| part.is(py::SLICE)) {
            return None;
        }
        let held = subscript.field(py::FIELD_VALUE);
        if let Some((_, value)) = self.mapping(held, place) {
            return self.class_named(&value);
        }
        let annotation = self.container_at(held, place, 0);
        let (_, name, _) = container(&annotation);
        INDEXABLE
            .contains(&name)
            .then(|| self.element_type(&annotation))
            .flatten()
    }

    /// `_cast`: `cast(Store, value)`, by any name the module imports it by.
    fn cast(&self, call: Syn<'f>) -> Option<String> {
        let name = call.field(py::FIELD_FUNCTION)?.text();
        let (head, rest) = head_and_rest(&name);
        let imported = self.imported(head)?;
        let target = match rest {
            Some(rest) => format!("{imported}{DOT}{rest}"),
            None => imported.to_owned(),
        };
        let arguments = arguments(call);
        if !is_cast(&target) || arguments.len() != 2 {
            return None;
        }
        self.tested_class(arguments[0])
    }

    /// `_next_element`: `next(iter(items))`.
    fn first_element(&self, call: Syn<'f>, place: Place<'_, 'f>) -> Option<String> {
        let mut held = call;
        for builtin in [NEXT, ITER] {
            let callee = held.is(py::CALL).then(|| held.field(py::FIELD_FUNCTION));
            if !callee.flatten()?.spells(builtin) || !self.is_builtin(builtin) {
                return None;
            }
            let arguments = arguments(held);
            let &[only] = arguments.as_slice() else {
                return None;
            };
            held = only;
        }
        self.element(held, place)
    }

    /// `_bound`: what the bindings that reach a call make the variable it is
    /// made on.
    fn by_bindings(
        &self,
        bindings: &[Binding<'f>],
        name: &str,
        place: Place<'_, 'f>,
    ) -> Option<String> {
        let (first, others) = bindings.split_first()?;
        let guard = first.narrowed;
        let guard = guard.filter(|_| others.iter().all(|other| other.narrowed == guard));
        let tested = guard.filter(|_| self.is_builtin(ISINSTANCE));
        if let Some(class) = tested.and_then(|class| self.tested_class(class)) {
            return Some(class);
        }
        let value = first.value.filter(|_| others.is_empty())?;
        match first.kind {
            Kind::Opaque => self.iterated(value, name, place),
            Kind::Assign => self.read(value, place),
            Kind::Entry | Kind::Definition => None,
        }
    }

    /// `ReceiverTypes.at`: the type of `receiver` at `call`; None where
    /// nothing here gives it one.
    pub fn type_at(
        &self,
        call: Syn<'f>,
        receiver: Syn<'f>,
        types: &Types,
        binders: &[Syn<'f>],
    ) -> Option<String> {
        let place = Place { types, binders };
        if !receiver.is(py::IDENTIFIER) {
            return self.read(receiver, place);
        }
        let name = receiver.text();
        if name.is_empty() || !self.can_type_by_place() {
            return None;
        }
        // The innermost clause or lambda that binds the name decides.
        if let Some(at) = binders.iter().rposition(|held| binds_around(*held, &name)) {
            let (outer, binder) = (&binders[..at], binders[at]);
            let place = Place {
                types,
                binders: outer,
            };
            let clause = (!binder.is(py::LAMBDA)).then_some(binder);
            return clause.and_then(|clause| self.iterated(clause, &name, place));
        }
        self.by_bindings(&self.flow().at(call)?, &name, place)
    }
}
