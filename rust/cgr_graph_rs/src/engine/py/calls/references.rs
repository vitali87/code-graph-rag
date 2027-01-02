//! The functions and classes that a caller hands on without calling them
//! (`_emit_callback_edge` and what runs it in
//! `codebase_rag/parsers/call_processor.py`): a REFERENCES edge to what an
//! assignment stores, a parameter defaults to, a `return` gives back, a list
//! or a dictionary holds, and a call is given.

use std::collections::HashSet;

use super::body::Body;
use super::classes::Hit;
use super::dispatch::INIT;
use super::edges::{Edge, Writing};
use super::text::{head_and_rest, joined, DOT};
use super::Verdict;
use crate::engine::go::calls::walk::REFERENCES;
use crate::engine::merge::Label;
use crate::engine::py::syntax as py;
use crate::engine::py::types::annotations::is_identifier;
use crate::engine::py::types::scopes::COMPREHENSIONS;
use crate::engine::py::types::syntax_node::Syn;
use crate::engine::py::types::walks::{call_bound_by, inner_scope_bindings};
use crate::engine::py::types::Types;

/// What names a function (`_ASSIGNMENT_RHS_REF_TYPES`).
const NAMES: [&str; 2] = [py::IDENTIFIER, py::ATTRIBUTE];
/// What a caller's own walk does not enter.
const DEFINITIONS: [&str; 3] = [
    py::FUNCTION_DEFINITION,
    py::CLASS_DEFINITION,
    py::DECORATED_DEFINITION,
];
/// `_PY_SEQUENCE_LITERAL_TYPES`.
const SEQUENCES: [&str; 3] = [py::LIST, py::SET, py::TUPLE];
const IMPORTS: [&str; 2] = [py::IMPORT_STATEMENT, py::IMPORT_FROM_STATEMENT];
/// What may stand between a call and the class it is given
/// (`cs.PY_CLASS_ARG_WRAPPERS`).
const WRAPPERS: [&str; 7] = [
    py::KEYWORD_ARGUMENT,
    py::TUPLE,
    py::LIST,
    py::SET,
    py::PARENTHESIZED_EXPRESSION,
    py::CONDITIONAL_EXPRESSION,
    py::BOOLEAN_OPERATOR,
];
/// The calls that take a class as a value and make no instance of it
/// (`cs.PY_CLASS_VALUE_CALLS`).
const CLASS_TAKERS: [&str; 17] = [
    "isinstance",
    "issubclass",
    "type",
    "super",
    "id",
    "repr",
    "vars",
    "dir",
    "hasattr",
    "getattr",
    "setattr",
    "delattr",
    "typing.cast",
    "typing_extensions.cast",
    "contextlib.suppress",
    "self.assertIsInstance",
    "self.assertNotIsInstance",
];
/// Those that take an exception's class first (`cs.PY_EXCEPTION_TYPE_CALLS`).
const EXCEPTION_TAKERS: [&str; 6] = [
    "pytest.raises",
    "pytest.warns",
    "self.assertRaises",
    "self.assertRaisesRegex",
    "self.assertWarns",
    "self.assertWarnsRegex",
];
const SELF: &str = "self";
const BUILTINS: &str = "builtins.";

/// `_unwrap_ts_value`: `value` without the parentheses around it.
fn bare(mut value: Syn<'_>) -> Syn<'_> {
    while value.is(py::PARENTHESIZED_EXPRESSION) {
        let Some(inner) = value.first() else {
            break;
        };
        value = inner;
    }
    value
}

/// `_conditional_result_operands`: what `a if test else b` can be.
fn outcomes(conditional: Syn<'_>) -> Vec<Syn<'_>> {
    let mut operands = conditional.named();
    if operands.len() == 3 {
        operands.remove(1);
    }
    operands
}

/// `_first_class_value_children`: the values that one of several is, or that
/// it holds; None for what is a value itself.
fn values_in(node: Syn<'_>) -> Option<Vec<Syn<'_>>> {
    match node.kind() {
        py::LIST | py::SET | py::TUPLE | py::EXPRESSION_LIST | py::PARENTHESIZED_EXPRESSION => {
            Some(node.named())
        }
        py::DICTIONARY => {
            let pairs = node.named().into_iter().filter(|pair| pair.is(py::PAIR));
            Some(
                pairs
                    .filter_map(|pair| pair.field(py::FIELD_VALUE))
                    .collect(),
            )
        }
        py::CONDITIONAL_EXPRESSION => Some(outcomes(node)),
        py::BOOLEAN_OPERATOR => {
            let sides = [py::FIELD_LEFT, py::FIELD_RIGHT].into_iter();
            Some(sides.filter_map(|side| node.field(side)).collect())
        }
        _ => None,
    }
}

/// `_python_collection_owns_value`: whether the caller's walk of its lists and
/// dictionaries reads `node`, so nothing else has to.
fn is_read_as_collection(node: Syn<'_>) -> bool {
    if !node.is(py::DICTIONARY) && !node.one_of(&SEQUENCES) {
        return false;
    }
    let mut inner = node;
    let mut is_in_class = false;
    for holder in node.around() {
        if holder.one_of(&[py::FUNCTION_DEFINITION, py::CLASS_DEFINITION]) {
            if !inner.is(py::BLOCK) {
                return false;
            }
            if holder.is(py::FUNCTION_DEFINITION) {
                return !is_in_class;
            }
            is_in_class = true;
        } else if inner.is(py::DECORATOR) {
            return false;
        }
        inner = holder;
    }
    true
}

/// `_expand_py_first_class_values`: the values that `value` can be or holds.
/// The collections met are `opened`, or left to the walk that reads them.
fn expanded<'f>(value: Syn<'f>, mut opened: Option<&mut HashSet<usize>>) -> Vec<Syn<'f>> {
    let mut found = Vec::new();
    let mut pending = vec![value];
    while let Some(node) = pending.pop() {
        if opened.is_none() && is_read_as_collection(node) {
            continue;
        }
        let Some(children) = values_in(node) else {
            found.push(node);
            continue;
        };
        if let Some(opened) = opened.as_deref_mut() {
            opened.insert(node.id());
        }
        pending.extend(children.into_iter().rev());
    }
    found
}

/// What a call is given, by position and by name.
pub type Arguments<'f> = (Vec<Syn<'f>>, Vec<(String, Syn<'f>)>);

/// `_parse_call_arguments`.
pub fn arguments(call: Syn<'_>) -> Arguments<'_> {
    let arguments = call.field(py::FIELD_ARGUMENTS);
    let mut by_position = Vec::new();
    let mut by_name: Vec<(String, Syn<'_>)> = Vec::new();
    for argument in arguments.into_iter().flat_map(Syn::named) {
        if !argument.is(py::KEYWORD_ARGUMENT) {
            by_position.push(argument);
            continue;
        }
        let value = argument.field(py::FIELD_VALUE);
        let (Some(name), Some(value)) = (argument.name(), value) else {
            continue;
        };
        match by_name.iter_mut().find(|(known, _)| *known == name) {
            Some((_, held)) => *held = value,
            None => by_name.push((name.into_owned(), value)),
        }
    }
    (by_position, by_name)
}

/// An edge to what a value names, once what writes it is known.
pub struct Referred {
    pub rel_type: &'static str,
    /// Its label and its qualified name.
    pub target: (String, String),
    pub verdict: Verdict,
}

/// Whether a definition of `label` runs when it is called.
fn is_run(label: &str) -> bool {
    [Label::Function, Label::Method]
        .iter()
        .any(|run| run.name() == label)
}

impl<'f> Body<'f, '_> {
    /// The nodes of the caller's own body, those of its definitions left out,
    /// in the order Python's walks take them.
    fn own_nodes(&self) -> Vec<Syn<'f>> {
        let mut found = Vec::new();
        let mut pending = self.node.children();
        while let Some(node) = pending.pop() {
            if !node.one_of(&DEFINITIONS) {
                found.push(node);
                pending.extend(node.children());
            }
        }
        found
    }

    /// The same with those of the classes in it, for the tables that a module
    /// fills when it is loaded.
    fn loaded_nodes(&self) -> Vec<Syn<'f>> {
        let mut found = Vec::new();
        let mut pending = self.node.children();
        while let Some(node) = pending.pop() {
            match node.kind() {
                py::FUNCTION_DEFINITION => {}
                py::DECORATED_DEFINITION => {
                    let definition = node.field(py::FIELD_DEFINITION);
                    pending.extend(definition.filter(|held| held.is(py::CLASS_DEFINITION)));
                }
                _ => {
                    found.push(node);
                    pending.extend(node.children());
                }
            }
        }
        found
    }

    /// What the lists and the dictionaries of a module and of its classes
    /// hold.
    pub fn table_references(&self) -> Vec<Edge> {
        let mut edges = Vec::new();
        self.collected_references(&mut edges, &self.loaded_nodes());
        edges
    }

    /// `_ingest_assignment_function_references`, for a module.
    pub fn stored_references(&self) -> Vec<Edge> {
        let mut edges = Vec::new();
        self.stored(&mut edges, &self.own_nodes());
        edges
    }

    fn stored(&self, edges: &mut Vec<Edge>, nodes: &[Syn<'f>]) {
        for node in nodes {
            self.assigned_reference(edges, *node);
        }
    }

    /// The edges to what the caller's own statements hand on.
    pub fn references(&self) -> Vec<Edge> {
        let nodes = self.own_nodes();
        let mut edges = Vec::new();
        self.stored(&mut edges, &nodes);
        self.default_references(&mut edges);
        for node in &nodes {
            if node.is(py::RETURN_STATEMENT) {
                let values = node.named().into_iter();
                for value in values.flat_map(|value| expanded(value, None)) {
                    self.hand_on(&mut edges, value, self.types);
                }
            }
        }
        if !self.node.is(py::MODULE) {
            self.collected_references(&mut edges, &nodes);
        }
        edges
    }

    /// `_ingest_assignment_rhs`.
    fn assigned_reference(&self, edges: &mut Vec<Edge>, node: Syn<'f>) {
        let assignment = Some(node).filter(|node| node.is(py::ASSIGNMENT));
        let Some(right) = assignment.and_then(|node| node.field(py::FIELD_RIGHT)) else {
            return;
        };
        let values = if right.is(py::EXPRESSION_LIST) {
            right.named()
        } else {
            vec![right]
        };
        for value in values.into_iter().map(bare) {
            let operands = match value.kind() {
                py::CONDITIONAL_EXPRESSION => outcomes(value),
                py::BOOLEAN_OPERATOR => value.named(),
                _ => vec![value],
            };
            for operand in operands.into_iter().map(bare) {
                self.hand_on(edges, operand, self.types);
            }
        }
    }

    /// `_ingest_default_param_references`.
    fn default_references(&self, edges: &mut Vec<Edge>) {
        let parameters = self.node.field(py::FIELD_PARAMETERS);
        for parameter in parameters.into_iter().flat_map(Syn::named) {
            let value = parameter.field(py::FIELD_VALUE);
            if let Some(value) = value.or_else(|| parameter.field(py::FIELD_RIGHT)) {
                self.hand_on(edges, bare(value), self.types);
            }
        }
    }

    /// `_ingest_collection_function_references`: what the lists and the
    /// dictionaries of the caller's body hold, each value once.
    fn collected_references(&self, edges: &mut Vec<Edge>, nodes: &[Syn<'f>]) {
        let mut opened = HashSet::new();
        for node in nodes {
            let is_collection = node.is(py::DICTIONARY) || node.one_of(&SEQUENCES);
            if !is_collection || opened.contains(&node.id()) {
                continue;
            }
            for value in values_in(*node).unwrap_or_default() {
                for value in expanded(value, Some(&mut opened)) {
                    self.reference_as_read(edges, value);
                }
            }
        }
    }

    /// `_ingest_argument_function_references`: what `call` is given.
    pub fn argument_references(&self, call: Syn<'f>) -> Vec<Edge> {
        let mut edges = Vec::new();
        let (by_position, by_name) = arguments(call);
        let by_name = by_name.into_iter().map(|(_, value)| value);
        let values = by_position.into_iter().chain(by_name);
        for value in values.flat_map(|value| expanded(value, None)) {
            self.reference_as_read(&mut edges, value);
        }
        edges
    }

    /// The edges of `value` for each type that the object it is read of may
    /// have there (`_python_read_views`).
    fn reference_as_read(&self, edges: &mut Vec<Edge>, value: Syn<'f>) {
        let object = Some(value).filter(|value| value.is(py::ATTRIBUTE));
        let object = object.and_then(|value| value.field(py::FIELD_OBJECT));
        let views = object.and_then(|object| Some((object, self.read_types(object, self.types)?)));
        let Some((object, views)) = views else {
            self.hand_on(edges, value, self.types);
            return;
        };
        for held in views {
            let mut types = self.types.clone();
            types.insert(object.text().into_owned(), held);
            self.hand_on(edges, value, &types);
        }
    }

    /// The edges to what `value` names, where that is a function or a class.
    fn hand_on(&self, edges: &mut Vec<Edge>, value: Syn<'f>, types: &Types) {
        let referred = self.referred(value, types, REFERENCES);
        if referred.is_empty() {
            return;
        }
        let mut writing = Writing::new(self, value);
        for found in referred {
            writing.sure(found.verdict);
            writing.write(found.rel_type, found.target);
        }
        edges.extend(writing.edges());
    }

    /// `_emit_callback_edge`: what an edge of `rel_type` to the value leads
    /// to. A class that is only looked at is referred to whatever the edge.
    pub fn referred(
        &self,
        value: Syn<'f>,
        types: &Types,
        rel_type: &'static str,
    ) -> Vec<Referred> {
        let Some(found) = self.named_value(value, types) else {
            return Vec::new();
        };
        let verdict = self.resolver.verdict();
        let classes = self.resolver.classes();
        let label = |name: &str| classes.label(name);
        let name = &found.qualified_name;
        if !found.is(Label::Class) {
            if is_run(found.label) && label(name).is_some() {
                return self.each_definition(found.label, name, &verdict, rel_type);
            }
            return Vec::new();
        }
        if self.is_taken_as_class(value) {
            return vec![Referred {
                rel_type: REFERENCES,
                target: (found.label.to_owned(), name.clone()),
                verdict,
            }];
        }
        // `_class_callback_target`.
        let mut variants = classes.variants(name).into_iter();
        if variants.any(|variant| label(&variant).is_some_and(is_run)) {
            return self.each_definition(found.label, name, &verdict, rel_type);
        }
        let init = joined(name, INIT);
        if label(&init).is_some() {
            return self.each_definition(Label::Method.name(), &init, &verdict, rel_type);
        }
        Vec::new()
    }

    /// `_emit_callback_targets`: each definition of the name.
    fn each_definition(
        &self,
        label: &str,
        name: &str,
        verdict: &Verdict,
        rel_type: &'static str,
    ) -> Vec<Referred> {
        let classes = self.resolver.classes();
        let variants = classes.variants(name);
        let verdict = Writing::of_several(verdict, variants.len());
        let targets = variants.into_iter().filter_map(|variant| {
            Some(match classes.label(&variant) {
                None => (label.to_owned(), variant),
                Some(held) if is_run(held) => (held.to_owned(), variant),
                Some(held) => {
                    let init = joined(&variant, INIT);
                    if held != Label::Class.name() || classes.label(&init).is_none() {
                        return None;
                    }
                    (Label::Method.name().to_owned(), init)
                }
            })
        });
        let referred = targets.map(|target| Referred {
            rel_type,
            target,
            verdict: verdict.clone(),
        });
        referred.collect()
    }

    /// `_flow_argument_target`: what the name or the attribute `value` means
    /// as a value, where it stands.
    pub fn named_value(&self, value: Syn<'f>, types: &Types) -> Option<Hit<'f>> {
        if !value.one_of(&NAMES) {
            return None;
        }
        let name = value.text();
        if name.is_empty() {
            return None;
        }
        let instance = self.module_instance(value, types);
        let typed = instance.map(|(receiver, class)| {
            let mut types = types.clone();
            types.insert(receiver, class);
            types
        });
        let types = typed.as_ref().unwrap_or(types);
        let found = self.resolved(&name, types, Some(value.start()))?;
        self.is_value(&name, &found).then_some(found)
    }

    /// Whether `found`, which `name` was just resolved to, is what a value of
    /// that name holds (`_unbound_callback_value`): a property runs where it
    /// is read, and a member that only its name was found by says nothing.
    pub fn is_value(&self, name: &str, found: &Hit<'f>) -> bool {
        let linked = self.resolver.view().linked;
        let is_guess = self.resolver.verdict().is_guess();
        !linked.properties.has(&found.qualified_name) && !(is_guess && name.contains(DOT))
    }

    /// `_callback_receiver_types`: the object of the attribute `value` and its
    /// class, where that is a variable of the module that the caller's types
    /// do not hold.
    fn module_instance(&self, value: Syn<'f>, types: &Types) -> Option<(String, String)> {
        let object = Some(value).filter(|value| value.is(py::ATTRIBUTE));
        let object = object.and_then(|value| value.field(py::FIELD_OBJECT))?;
        let receiver = object.text();
        let view = self.resolver.view();
        if !is_identifier(&receiver, view.interpreter) || types.contains_key(&*receiver) {
            return None;
        }
        let class = view.follow(&self.module_instance_class(value, &receiver)?);
        view.is(&class, Label::Class)
            .then(|| (receiver.into_owned(), class))
    }

    /// `module_instance_class`: the class that the module's own `name` is made
    /// an instance of, once and on every way through it.
    fn module_instance_class(&self, read: Syn<'f>, name: &str) -> Option<String> {
        let scope = read
            .scope()
            .filter(|scope| scope.is(py::FUNCTION_DEFINITION))?;
        let infer = self.resolver.infer;
        let is_binder = |outer: &Syn<'f>| outer.is(py::LAMBDA) || outer.one_of(&COMPREHENSIONS);
        let around = read.around().take_while(|outer| *outer != scope);
        let mut around = around.filter(is_binder).flat_map(inner_scope_bindings);
        if infer.local_names(scope, self.module_qn).contains(name)
            || around.any(|bound| bound == name)
        {
            return None;
        }
        let bindings = read.file.bindings();
        let call = call_bound_by(*bindings.get(name)?)?;
        let constructor = call.field_text(py::FIELD_FUNCTION)?;
        let source = bindings.get(&*constructor)?;
        if source.start() >= call.start() {
            return None;
        }
        if source.is(py::CLASS_DEFINITION) {
            return Some(joined(self.module_qn, &constructor));
        }
        let imported = || infer.view.imported(self.module_qn, &constructor);
        source.one_of(&IMPORTS).then(imported)?.map(str::to_owned)
    }

    /// `_python_class_argument_is_value`: whether `node`, a class, is given to
    /// a call that only looks at it.
    fn is_taken_as_class(&self, mut node: Syn<'f>) -> bool {
        let mut holder = node.parent();
        while let Some(wrapper) = holder.filter(|holder| holder.one_of(&WRAPPERS)) {
            node = wrapper;
            holder = wrapper.parent();
        }
        let arguments = holder.filter(|holder| holder.is(py::ARGUMENT_LIST));
        let call = arguments.and_then(Syn::parent);
        let call = call.filter(|call| call.is(py::CALL));
        let name = call.and_then(|call| call.field_text(py::FIELD_FUNCTION));
        let (Some(arguments), Some(name)) = (arguments, name) else {
            return false;
        };
        let (head, rest) = head_and_rest(&name);
        let classes = self.resolver.classes();
        let is_own = || classes.label(&joined(self.module_qn, head)).is_some();
        if head != SELF && (self.binds(head) || is_own()) {
            return false;
        }
        let target = self.resolver.view().target(self.module_qn, head);
        let target = target.unwrap_or(head);
        let target = rest.map_or_else(|| target.to_owned(), |rest| joined(target, rest));
        let target = target.strip_prefix(BUILTINS).unwrap_or(&target);
        if EXCEPTION_TAKERS.contains(&target) {
            let mut given = arguments.named().into_iter();
            return given.find(|argument| !argument.is(py::COMMENT)) == Some(node);
        }
        CLASS_TAKERS.contains(&target)
    }
}
