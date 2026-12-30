//! What a caller refers to without calling it (`_ingest_caller_references`
//! and `_ingest_argument_function_references` in `call_processor.py`): a
//! function it passes on, stores, returns or puts in a table, and a
//! component its JSX renders. Nothing shows the call that runs one, so the
//! REFERENCES to it is what tells that something may.
//!
//! A name found by itself alone is no evidence here: a value read may be a
//! plain setting, where a call at least shows that the member can be called.

use tree_sitter::Node;

use super::accessors::{receiver_of, Receiver};
use super::bare::{unwrapped, Entry};
use super::call_names::BINDERS;
use super::edges::Writing;
use super::locals::Kinds;
use super::nodes::{field_text, name_of, CALLABLES, CASTS, DOT, FUNCTION_VALUES};
use super::receivers::Scene;
use super::resolver::{Site, Verdict};
use super::sites::SHORT_CIRCUIT;
use super::types::member_of;
use super::view::Marks;
use crate::engine::go::calls::walk::{MODULE, REFERENCES};
use crate::engine::go::extract::{children, named_children, text};
use crate::engine::js_ts::extract::{arrow_binding_name, kind_in, name_is_body_scoped, own_name};
use crate::engine::js_ts::extras::natural_qn;
use crate::engine::js_ts::resolve::COMPONENT_EXTENSIONS;
use crate::engine::js_ts::syntax as sx;
use crate::engine::merge::Label;

/// The function a class is called through when it is passed on as a value
/// (`cs.PY_METHOD_INIT`): Python's, whichever the language.
const INIT: &str = "__init__";
const ANONYMOUS: &str = "anonymous_";
/// What a component file's default export is imported as.
const DEFAULT_SUFFIX: &str = ".default";
/// The operator whose left operand is never its value where that is a
/// function, which is always true.
const AND: &str = "&&";
/// What names a function that is stored or returned
/// (`_ASSIGNMENT_RHS_REF_TYPES`).
const NAMES: [&str; 2] = [sx::IDENTIFIER, sx::MEMBER_EXPRESSION];
/// The names an object literal's own key is written with.
const KEYS: [&str; 2] = [sx::PROPERTY_IDENTIFIER, sx::IDENTIFIER];
/// What holds a parameter with its type (`cs.JS_TS_TYPED_PARAMETER_TYPES`).
const TYPED_PARAMETERS: [&str; 2] = [sx::REQUIRED_PARAMETER, sx::OPTIONAL_PARAMETER];
/// The JSX nodes that carry a component's name; a closing tag repeats it.
const TAGS: [&str; 2] = [sx::JSX_SELF_CLOSING_ELEMENT, sx::JSX_OPENING_ELEMENT];
/// What a tag can render: never a type of the name.
const RENDERED: [Label; 3] = [Label::Function, Label::Method, Label::Class];
/// A class whose members' `this` is its own (`_JS_TS_ANY_CLASS_NODES`).
const ANY_CLASSES: [&str; 3] = [
    sx::CLASS_DECLARATION,
    sx::CLASS,
    sx::ABSTRACT_CLASS_DECLARATION,
];
/// The nodes some reference is read off.
const REFERRING: [&str; 15] = [
    sx::ASSIGNMENT_EXPRESSION,
    sx::AUGMENTED_ASSIGNMENT_EXPRESSION,
    sx::FIELD_DEFINITION,
    sx::PUBLIC_FIELD_DEFINITION,
    sx::VARIABLE_DECLARATOR,
    sx::EXPRESSION_STATEMENT,
    sx::JSX_SELF_CLOSING_ELEMENT,
    sx::JSX_OPENING_ELEMENT,
    sx::JSX_EXPRESSION,
    sx::RETURN_STATEMENT,
    sx::OBJECT,
    sx::ARRAY,
    sx::ARROW_FUNCTION,
    sx::FUNCTION_EXPRESSION,
    sx::GENERATOR_FUNCTION,
];

fn is_function(value: Node<'_>) -> bool {
    kind_in(value, &FUNCTION_VALUES)
}

/// Whether a value is a function, or names one.
fn is_reference(value: Node<'_>) -> bool {
    kind_in(value, &NAMES) || is_function(value)
}

/// `_unwrap_ts_cast`: the value under casts alone.
fn uncast(value: Node<'_>) -> Node<'_> {
    let mut value = value;
    while let Some(inner) = value.named_child(0).filter(|_| kind_in(value, &CASTS)) {
        value = inner;
    }
    value
}

/// `_unwrap_bound_function`: the `run` of `run.bind(this)`.
fn bound_function<'t>(value: Node<'t>, source: &[u8]) -> Option<Node<'t>> {
    let callee = Some(value)
        .filter(|value| value.kind() == sx::CALL_EXPRESSION)?
        .child_by_field_name(sx::FIELD_FUNCTION)
        .filter(|callee| callee.kind() == sx::MEMBER_EXPRESSION)?;
    field_text(callee, sx::FIELD_PROPERTY, source)
        .filter(|method| BINDERS.contains(&method.as_str()))?;
    callee.child_by_field_name(sx::FIELD_OBJECT)
}

/// `_peel_bound_callable`: the function itself, under what `peeled` takes
/// off and the `.bind()` it is handed on by.
fn unbound<'t>(value: Node<'t>, source: &[u8], peeled: fn(Node<'t>) -> Node<'t>) -> Node<'t> {
    let mut value = peeled(value);
    while let Some(function) = bound_function(value, source) {
        value = peeled(function);
    }
    value
}

/// `_conditional_result_operands`: what `a ? b : c` can be; every part of
/// one that is not whole.
fn results(ternary: Node<'_>) -> Vec<Node<'_>> {
    let mut operands = named_children(ternary);
    if operands.len() == 3 {
        operands.remove(0);
    }
    operands
}

/// The operator of an expression that evaluates to one of its operands.
fn short_circuit(value: Node<'_>, source: &[u8]) -> Option<String> {
    if value.kind() != sx::BINARY_EXPRESSION {
        return None;
    }
    field_text(value, sx::FIELD_OPERATOR, source)
        .filter(|operator| SHORT_CIRCUIT.contains(&operator.as_str()))
}

/// `_first_class_value_children`: what a value hands on in place of itself.
fn parts<'t>(value: Node<'t>, source: &[u8]) -> Option<Vec<Node<'t>>> {
    match value.kind() {
        sx::PARENTHESIZED_EXPRESSION => Some(named_children(value)),
        sx::TERNARY_EXPRESSION => Some(results(value)),
        _ if kind_in(value, &CASTS) => value.named_child(0).map(|inner| vec![inner]),
        _ => short_circuit(value, source).map(|_| named_children(value)),
    }
}

/// `_expand_py_first_class_values`: the values an expression may evaluate
/// to, in source order.
fn handed_on<'t>(value: Node<'t>, source: &[u8]) -> Vec<Node<'t>> {
    let mut found = Vec::new();
    let mut pending = vec![value];
    while let Some(value) = pending.pop() {
        match parts(value, source) {
            Some(parts) => pending.extend(parts.into_iter().rev()),
            None => found.push(value),
        }
    }
    found
}

/// `_jsx_value_operands`: the values a `{...}` may hand to its element. An
/// `a || b` is not taken apart: it is as often data as a handler.
fn jsx_operands(value: Node<'_>) -> Vec<Node<'_>> {
    let value = uncast(value);
    if value.kind() == sx::TERNARY_EXPRESSION {
        return results(value);
    }
    vec![value]
}

/// What a node that stores a value holds it as (`_ASSIGNMENT_RHS_FIELDS`).
fn stored_value(holder: Node<'_>) -> Option<Node<'_>> {
    let field = match holder.kind() {
        sx::ASSIGNMENT_EXPRESSION | sx::AUGMENTED_ASSIGNMENT_EXPRESSION => sx::FIELD_RIGHT,
        sx::FIELD_DEFINITION | sx::PUBLIC_FIELD_DEFINITION | sx::VARIABLE_DECLARATOR => {
            sx::FIELD_VALUE
        }
        _ => return None,
    };
    holder.child_by_field_name(field)
}

/// `js_ts_parameter_names`: the parameters that are a name and no pattern.
fn is_parameter(function: Node<'_>, name: &str, source: &[u8]) -> bool {
    let is_named = |parameter: Node<'_>| {
        let written = if kind_in(parameter, &TYPED_PARAMETERS) {
            parameter.child_by_field_name(sx::FIELD_PATTERN)
        } else {
            Some(parameter)
        };
        written.is_some_and(|written| {
            written.kind() == sx::IDENTIFIER && name_of(written, source).as_deref() == Some(name)
        })
    };
    match function.child_by_field_name(sx::FIELD_PARAMETERS) {
        Some(parameters) => named_children(parameters).into_iter().any(is_named),
        None => function
            .child_by_field_name(sx::FIELD_PARAMETER)
            .is_some_and(is_named),
    }
}

/// `_body_root_identifier`: the name a chain of members starts from.
fn root_name(value: Node<'_>, source: &[u8]) -> Option<String> {
    let mut value = value;
    while value.kind() != sx::IDENTIFIER {
        value = value.child_by_field_name(sx::FIELD_OBJECT)?;
    }
    Some(text(value, source))
}

/// The name a function known by its place alone is registered under.
fn anonymous(function: Node<'_>) -> String {
    let start = function.start_position();
    format!("{ANONYMOUS}{}_{}", start.row, start.column)
}

/// The names each scope holds under its own: a caller's (`scopes_of`).
fn scoped<'a>(scopes: &'a [&str], names: &'a [String]) -> impl Iterator<Item = String> + 'a {
    let under = |scope: &'a str| names.iter().map(move |name| member_of(scope, name));
    scopes.iter().copied().flat_map(under)
}

/// `_scope_qn_candidates`: a caller's name, and without its twin's marker,
/// which is what its own functions are registered under.
fn scopes_of(qualified_name: &str) -> Vec<&str> {
    let natural = natural_qn(qualified_name);
    let twin = Some(natural).filter(|natural| *natural != qualified_name);
    std::iter::once(qualified_name).chain(twin).collect()
}

fn is_accessor(marks: Marks) -> bool {
    marks.is_getter || marks.is_setter
}

/// The side of its class a member's receiver is on, as the reads of
/// accessors see it (`_js_ts_owned_arg_static_side`).
enum Side {
    /// Theirs to follow: the class itself, an instance, or untold.
    Read(Option<bool>),
    /// A receiver they do not follow.
    Chained,
}

impl<'r, 'c, 'q, 't> Writing<'r, 'c, 'q, 't> {
    fn source(&self) -> &'t [u8] {
        self.resolver.typer.source()
    }

    /// `_ingest_caller_references`: what the caller's own code refers to, its
    /// nested functions' and classes' left to them.
    pub fn references(&mut self) {
        let caller = self.scene.node;
        let code = self.own_code(true);
        self.assignments(&code);
        self.markup(&code);
        self.defaults(caller);
        self.returns(caller, &code);
        // The file's own are `module_references`' already.
        if caller != self.resolver.typer.file.root {
            self.collections(&code);
        }
    }

    /// `_ingest_module_references`: what a file's top level refers to, first
    /// of all it writes; `nameless` is its scene for no caller. A class's
    /// body counts as the file's there, but for what it renders.
    pub fn module_references(&mut self, nameless: &'r Scene<'q, 't>) {
        let code = self.own_code(false);
        self.collections(&code);
        let named = std::mem::replace(&mut self.scene, nameless);
        self.assignments(&code);
        let code = self.own_code(true);
        self.markup(&code);
        self.scene = named;
    }

    /// The nodes of the caller's own code some reference is read off, each
    /// before what is under it, the last child first, as Python's walks on a
    /// stack meet them.
    fn own_code(&self, stops_at_classes: bool) -> Vec<Node<'t>> {
        let kinds = Kinds::of(self.resolver.typer.file.grammar);
        let mut found = Vec::new();
        let mut pending = children(self.scene.node);
        while let Some(node) = pending.pop() {
            let is_scope = kinds.is_function(node) || (stops_at_classes && kinds.is_class(node));
            if is_scope && !self.is_unowned(node) {
                continue;
            }
            if kind_in(node, &REFERRING) {
                found.push(node);
            }
            pending.extend(children(node));
        }
        found
    }

    /// `_is_unowned_js_scope`: whether a function has no name of its own, so
    /// that what it does counts as its surroundings'. One an object literal
    /// or a call names is found by that, but for an arrow.
    fn is_unowned(&self, function: Node<'t>) -> bool {
        let typer = self.resolver.typer;
        let source = typer.source();
        is_function(function)
            && own_name(function, source).is_none()
            && arrow_binding_name(function, source, typer.file.ancestry())
                .is_none_or(|name| name.is_empty())
            && (function.kind() == sx::ARROW_FUNCTION
                || typer.landed(function).is_none_or(|landed| !landed.is_named))
    }

    /// `_ingest_assignment_function_references`.
    fn assignments(&mut self, code: &[Node<'t>]) {
        for holder in code {
            if let Some(value) = stored_value(*holder) {
                self.stored(*holder, unbound(value, self.source(), unwrapped));
            }
        }
    }

    /// `_ingest_assignment_value`.
    fn stored(&mut self, holder: Node<'t>, value: Node<'t>) {
        match value.kind() {
            sx::BINARY_EXPRESSION => self.chosen(value),
            sx::TERNARY_EXPRESSION => {
                for operand in results(value).into_iter().map(unwrapped) {
                    if is_reference(operand) {
                        self.refer(operand, false);
                    }
                }
            }
            _ if is_function(value) => {
                // `const run = () => {}` declares `run`, and uses nothing.
                if holder.kind() != sx::VARIABLE_DECLARATOR || !self.is_declared(value) {
                    self.refer(value, false);
                    self.assigned_name(holder);
                }
            }
            _ if kind_in(value, &NAMES) => self.refer(value, false),
            _ => {}
        }
    }

    /// Whether a function is registered as the variable it is stored in.
    fn is_declared(&self, function: Node<'t>) -> bool {
        let ancestry = self.resolver.typer.file.ancestry();
        arrow_binding_name(function, self.source(), ancestry).is_some()
            && !name_is_body_scoped(function, self.source(), ancestry)
    }

    /// `_emit_binary_rhs_refs`: the operands a chain of `||`, `??` and `&&`
    /// can evaluate to; a function is one wherever it stands in it.
    fn chosen(&mut self, value: Node<'t>) {
        let mut pending = vec![(value, true)];
        while let Some((operand, is_result)) = pending.pop() {
            let operand = unwrapped(operand);
            if let Some(operator) = short_circuit(operand, self.source()) {
                let left = operand.child_by_field_name(sx::FIELD_LEFT);
                let right = operand.child_by_field_name(sx::FIELD_RIGHT);
                pending.extend(left.map(|left| (left, is_result && operator != AND)));
                pending.extend(right.map(|right| (right, is_result)));
            } else if is_function(operand) || (is_result && kind_in(operand, &NAMES)) {
                self.refer(operand, false);
            }
        }
    }

    /// `_emit_assigned_name_ref`: what `api.run = () => {}` is registered as
    /// where the caller holds a function under the property's name.
    fn assigned_name(&mut self, holder: Node<'t>) {
        if holder.kind() != sx::ASSIGNMENT_EXPRESSION {
            return;
        }
        let target = holder.child_by_field_name(sx::FIELD_LEFT);
        let written = target.and_then(|target| match target.kind() {
            sx::MEMBER_EXPRESSION => target.child_by_field_name(sx::FIELD_PROPERTY),
            _ => Some(target),
        });
        let name = written
            .filter(|written| kind_in(*written, &KEYS))
            .and_then(|written| name_of(written, self.source()));
        if let Some(name) = name {
            let candidate = member_of(self.scene.qualified_name, &name);
            self.at(holder, |writing| writing.registered([candidate]));
        }
    }

    /// `_ingest_jsx_component_references`: the components an element renders
    /// and the functions a `{...}` hands it.
    fn markup(&mut self, code: &[Node<'t>]) {
        let module_qn = self.resolver.module_qn();
        let is_component = COMPONENT_EXTENSIONS
            .iter()
            .any(|extension| module_qn.ends_with(extension));
        for node in code {
            match node.kind() {
                sx::EXPRESSION_STATEMENT if is_component => self.projected(*node),
                sx::JSX_EXPRESSION => {
                    let operands = named_children(*node).into_iter().flat_map(jsx_operands);
                    operands.for_each(|operand| self.refer(operand, false));
                }
                _ if kind_in(*node, &TAGS) => self.at(*node, |writing| writing.element(*node)),
                _ => {}
            }
        }
    }

    /// `_emit_projected_refs`: a component file's tags and handlers, each an
    /// expression where the template writes it. Only a name the file binds
    /// is one of its own.
    fn projected(&mut self, statement: Node<'t>) {
        let [value] = named_children(statement)[..] else {
            return;
        };
        for operand in jsx_operands(value) {
            let name = Some(operand)
                .filter(|operand| operand.kind() == sx::IDENTIFIER)
                .and_then(|operand| name_of(operand, self.source()));
            let Some(name) = name.filter(|name| self.is_bound_by_file(name)) else {
                continue;
            };
            if name.starts_with(char::is_uppercase) {
                self.at(operand, |writing| writing.component(operand, &name));
            } else {
                self.refer(operand, false);
            }
        }
    }

    /// Whether the file imports the name or defines it at its top level.
    fn is_bound_by_file(&self, name: &str) -> bool {
        let imported = self.resolver.imported(name);
        imported.is_some_and(|target| !target.is_empty())
            || self
                .view()
                .is_registered(&member_of(self.resolver.module_qn(), name))
    }

    /// `_emit_jsx_element_ref`: what the TypeScript compiler says an element
    /// renders, else what its name resolves to. A lower-case tag is HTML.
    fn element(&mut self, element: Node<'t>) {
        let Some(tag) = element.child_by_field_name(sx::FIELD_NAME) else {
            return;
        };
        let name = text(tag, self.source());
        if name.is_empty() {
            return;
        }
        match self.resolver.typer.compiler_call(tag) {
            Some(Some((label, target))) => {
                self.verdict = Verdict::Exact;
                self.edge(REFERENCES, *label, target);
            }
            // It renders nothing of the project's.
            Some(None) => {}
            None if name.starts_with(char::is_uppercase) => self.component(tag, &name),
            None => {}
        }
    }

    /// `_emit_component_ref`.
    fn component(&mut self, tag: Node<'t>, name: &str) {
        let module_qn = self.resolver.module_qn();
        if let Some(file) = self.component_file(name) {
            self.at(tag, |writing| writing.labelled(REFERENCES, MODULE, file));
            return;
        }
        let view = self.view();
        let head = name.split_once(DOT).map(|(head, _)| head);
        if head.is_some_and(|head| view.is_package_import(module_qn, head)) {
            // `<Prim.Item>` renders the package's own member.
            return;
        }
        let site = self.scene.site(name, self.scene.types, tag.start_byte());
        let found = self.resolver.target(Site {
            is_tag: true,
            ..site
        });
        let Some(found) = found else {
            return;
        };
        let label = self.label(&found);
        if !RENDERED.contains(&label) {
            return;
        }
        for target in self.namesakes(&found) {
            self.edge(REFERENCES, label, target);
        }
    }

    /// `_imported_component`: the component file (`Card.vue`) a name is the
    /// default import of.
    fn component_file(&self, name: &str) -> Option<&'c str> {
        let target = self.resolver.imported(name)?;
        let module = target.strip_suffix(DEFAULT_SUFFIX).unwrap_or(target);
        let is_component = COMPONENT_EXTENSIONS
            .iter()
            .any(|extension| module.ends_with(extension));
        Some(module).filter(|module| is_component && self.view().is_module(module))
    }

    /// `_ingest_default_param_references`.
    fn defaults(&mut self, caller: Node<'t>) {
        let parameters = caller.child_by_field_name(sx::FIELD_PARAMETERS);
        for parameter in parameters.into_iter().flat_map(named_children) {
            let value = parameter
                .child_by_field_name(sx::FIELD_VALUE)
                .or_else(|| parameter.child_by_field_name(sx::FIELD_RIGHT));
            if let Some(value) = value.map(unwrapped).filter(|value| is_reference(*value)) {
                self.refer(value, false);
            }
        }
    }

    /// `_ingest_returned_function_references`.
    fn returns(&mut self, caller: Node<'t>, code: &[Node<'t>]) {
        self.body_value(caller);
        for node in code {
            if is_function(*node) {
                self.body_value(*node);
            } else if node.kind() == sx::RETURN_STATEMENT {
                self.each_handed_on(*node, |writing, value| writing.refer(value, false));
            }
        }
    }

    /// Each value the children of a node may evaluate to.
    fn each_handed_on(&mut self, holder: Node<'t>, write: impl Fn(&mut Self, Node<'t>)) {
        for value in named_children(holder) {
            for value in handed_on(value, self.source()) {
                write(self, value);
            }
        }
    }

    /// `_emit_expression_body_return`: what `() => run` returns, but for its
    /// own parameter.
    fn body_value(&mut self, function: Node<'t>) {
        let Some(body) = function.child_by_field_name(sx::FIELD_BODY) else {
            return;
        };
        if is_function(body) {
            self.inline(body);
        } else if kind_in(body, &NAMES) {
            let source = self.source();
            let is_own = is_function(function)
                && root_name(body, source)
                    .is_some_and(|name| is_parameter(function, &name, source));
            if !is_own {
                self.refer(body, false);
            }
        }
    }

    /// `_ingest_collection_function_references`: the functions an object or
    /// an array holds, for whoever looks one up in it.
    fn collections(&mut self, code: &[Node<'t>]) {
        for node in code {
            match node.kind() {
                sx::OBJECT => {
                    for entry in named_children(*node) {
                        self.entry(entry);
                    }
                }
                sx::ARRAY => self.each_handed_on(*node, Self::table_value),
                _ => {}
            }
        }
    }

    /// `_ingest_dict_entry_ref`.
    fn entry(&mut self, entry: Node<'t>) {
        match entry.kind() {
            sx::METHOD_DEFINITION => self.held(entry, None),
            sx::SHORTHAND_PROPERTY_IDENTIFIER => self.refer(entry, false),
            sx::PAIR => {
                let Some(value) = entry.child_by_field_name(sx::FIELD_VALUE) else {
                    return;
                };
                if is_function(value) {
                    self.held(value, Some(entry));
                    return;
                }
                for value in handed_on(value, self.source()) {
                    self.table_value(value);
                }
            }
            _ => {}
        }
    }

    /// `_emit_value_function_ref`.
    fn table_value(&mut self, value: Node<'t>) {
        let value = unbound(value, self.source(), uncast);
        if is_function(value) {
            self.inline(value);
        } else if kind_in(value, &NAMES) {
            self.refer(value, true);
        }
    }

    /// `_emit_inline_value_function_ref` and `_emit_shorthand_method_ref`: a
    /// function an object literal holds, under the key of its pair or, a
    /// method, under its own name.
    fn held(&mut self, function: Node<'t>, pair: Option<Node<'t>>) {
        self.at(function, |writing| {
            if writing.recorded(function) {
                return;
            }
            let own = own_name(function, writing.source());
            let mut names = vec![anonymous(function)];
            names.extend(pair.into_iter().flat_map(|pair| writing.key_names(pair)));
            names.extend(own.clone());
            let scopes = scopes_of(writing.scene.qualified_name);
            let mut candidates: Vec<String> = Vec::new();
            let at_top = own.map(|own| member_of(writing.resolver.module_qn(), &own));
            for candidate in scoped(&scopes, &names).chain(at_top) {
                if !candidates.contains(&candidate) {
                    candidates.push(candidate);
                }
            }
            writing.registered(candidates);
        });
    }

    /// The names a pair's key gives its value: the key, and with the keys of
    /// the pairs around it (`_ancestor_pair_key_path`).
    fn key_names(&self, pair: Node<'t>) -> Vec<String> {
        let source = self.source();
        let key_of = |pair: Node<'t>| {
            pair.child_by_field_name(sx::FIELD_KEY)
                .filter(|key| kind_in(*key, &KEYS))
                .and_then(|key| name_of(key, source))
        };
        let Some(own) = key_of(pair) else {
            return Vec::new();
        };
        let file = self.resolver.typer.file;
        let mut path = vec![own.clone()];
        let mut around = file.parent(pair);
        while let Some(node) = around {
            if node.kind() == sx::PAIR {
                path.extend(key_of(node));
            }
            around = file.parent(node);
        }
        path.reverse();
        let is_nested = path.len() > 1;
        std::iter::once(own)
            .chain(is_nested.then(|| path.join(&DOT.to_string())))
            .collect()
    }

    /// `_reference_recorded`: the function by where it is registered;
    /// whether it is.
    fn recorded(&mut self, function: Node<'t>) -> bool {
        let landed = self.resolver.typer.landed(function);
        let known = landed.and_then(|landed| {
            let label = self.callable(&landed.qualified_name)?;
            Some((label, &landed.qualified_name))
        });
        if let Some((label, target)) = known {
            self.edge(REFERENCES, label, target);
        }
        known.is_some()
    }

    /// The label of a name a function or a method is registered under.
    fn callable(&self, qualified_name: &str) -> Option<Label> {
        self.view()
            .label(qualified_name)
            .filter(|label| matches!(label, Label::Function | Label::Method))
    }

    /// `_reference_registered`: each of the names that is a function's, its
    /// twins included.
    fn registered(&mut self, candidates: impl IntoIterator<Item = String>) {
        for candidate in candidates {
            for (target, _) in self.view().variants(&candidate) {
                if let Some(label) = self.callable(target) {
                    self.edge(REFERENCES, label, target);
                }
            }
        }
    }

    /// `_emit_inline_arg_function_ref`: a function where it is written.
    fn inline(&mut self, function: Node<'t>) {
        self.at(function, |writing| {
            if let Some(landed) = writing.resolver.typer.landed(function) {
                writing.landed(REFERENCES, landed);
                return;
            }
            let module_qn = writing.resolver.module_qn();
            let own = own_name(function, writing.source());
            let mut scopes = scopes_of(writing.scene.qualified_name);
            if own.is_some() && !scopes.contains(&module_qn) {
                scopes.push(module_qn);
            }
            let names: Vec<String> = std::iter::once(anonymous(function)).chain(own).collect();
            writing.registered(scoped(&scopes, &names).collect::<Vec<String>>());
        });
    }

    /// `_ingest_inline_call_arg_references`: the functions written among a
    /// call's arguments, whatever it calls.
    pub(super) fn inline_arguments(&mut self) {
        let arguments = self.call.child_by_field_name(sx::FIELD_ARGUMENTS);
        for argument in arguments.into_iter().flat_map(named_children) {
            let value = unwrapped(argument);
            if is_function(value) {
                self.inline(value);
            }
        }
    }

    /// `_ingest_argument_function_references`: what the call may run of what
    /// it is passed.
    pub(super) fn passed_arguments(&mut self) {
        let Some(arguments) = self.call.child_by_field_name(sx::FIELD_ARGUMENTS) else {
            return;
        };
        let resolver = self.resolver;
        let known = (
            resolver.verdict.borrow().clone(),
            resolver.bound.borrow().clone(),
        );
        self.each_handed_on(arguments, |writing, value| writing.refer(value, false));
        resolver.verdict.replace(known.0);
        resolver.bound.replace(known.1);
    }

    /// `_emit_callback_edge`: the function a value is or names. One a table
    /// holds must be bound to a function where it stands.
    fn refer(&mut self, value: Node<'t>, is_in_table: bool) {
        self.at(value, |writing| {
            let value = unbound(value, writing.source(), uncast);
            if is_function(value) {
                writing.inline(value);
            } else if kind_in(value, &NAMES) || value.kind() == sx::SHORTHAND_PROPERTY_IDENTIFIER {
                writing.refer_by_name(value, is_in_table);
            }
        });
    }

    fn refer_by_name(&mut self, value: Node<'t>, is_in_table: bool) {
        let resolver = self.resolver;
        let name = text(value, self.source());
        if name.is_empty() {
            return;
        }
        if value.kind() != sx::MEMBER_EXPRESSION {
            // `const run = function work() { later(work) }`.
            let own = resolver
                .introduced()
                .and_then(|bindings| resolver.typer.private_function(bindings, value, &name));
            if let Some(own) = own {
                self.landed(REFERENCES, own);
                return;
            }
        }
        let site = self.scene.site(&name, self.scene.types, value.start_byte());
        let found = resolver.target(site);
        let Some(target) = self.value_target(value, found) else {
            return;
        };
        let must_be_bound = match value.kind() {
            sx::IDENTIFIER => is_in_table || resolver.is_guessing(),
            sx::SHORTHAND_PROPERTY_IDENTIFIER => true,
            _ => false,
        };
        if must_be_bound && !self.is_bound(value, &name) {
            return;
        }
        if self.label(&target) == Label::Class {
            self.class_value(value, &target);
        } else {
            self.function_value(value, &target);
        }
    }

    /// `_callback_value_target`: what a member read as a value is, by what
    /// its receiver is declared as wherever the name alone found it, or
    /// found none. A `this` that is whatever the function is called on tells
    /// nothing, and the find stays a guess.
    fn value_target(&self, value: Node<'t>, found: Option<String>) -> Option<String> {
        let resolver = self.resolver;
        let is_known = found.is_some() && !resolver.is_guessing();
        if is_known || value.kind() != sx::MEMBER_EXPRESSION {
            return found;
        }
        let receiver = value.child_by_field_name(sx::FIELD_OBJECT);
        if receiver.is_some_and(|receiver| self.is_of_any_object(receiver)) {
            return found;
        }
        let declared = resolver
            .declaration_of_value(self.scene, receiver)
            .filter(|declared| !declared.is_foreign)?;
        let class = resolver.typer.reexported(&declared.name, false)?;
        resolver
            .declared_member(&class, value)
            .filter(|target| !is_accessor(self.view().marks_of(target)))
    }

    /// `_is_plain_function_this`: the `this` of a function no class or
    /// object literal holds.
    fn is_of_any_object(&self, receiver: Node<'t>) -> bool {
        let file = self.resolver.typer.file;
        if receiver.kind() != sx::THIS {
            return false;
        }
        let mut around = file.parent(receiver);
        while let Some(node) = around {
            if kind_in(node, &CALLABLES) && node.kind() != sx::ARROW_FUNCTION {
                let holder = file.parent(node);
                return node.kind() != sx::METHOD_DEFINITION
                    && holder.is_none_or(|holder| holder.kind() != sx::PAIR);
            }
            if kind_in(node, &ANY_CLASSES) {
                return false;
            }
            around = file.parent(node);
        }
        false
    }

    /// `_js_collection_binding`: whether the innermost binding of a name is
    /// a function or an import: a setting such as `{ timeout }` may have a
    /// namesake anywhere in the project.
    fn is_bound(&self, read: Node<'t>, name: &str) -> bool {
        let resolver = self.resolver;
        let is_imported = resolver.imported(name).is_some();
        let entries: Vec<(Option<Node<'t>>, Node<'t>)> = resolver
            .introduced()
            .into_iter()
            .flat_map(|bindings| bindings.at(name, read.start_byte()))
            .filter_map(|Entry { function, scope }| Some((function, scope?)))
            .collect();
        let bare = resolver
            .bare_bindings()
            .and_then(|bindings| bindings.get(name))
            .map_or(&[][..], Vec::as_slice);
        let innermost = entries.iter().map(|(_, scope)| scope.start_byte()).max();
        let Some(start) = innermost else {
            // The file's own function counts where a syntax error has cut
            // its scope off from here; any other guess is a namesake.
            return is_imported
                || !resolver.is_guessing()
                || bare
                    .iter()
                    .any(|binding| binding.may_be_cut_off && binding.target.is_some());
        };
        // `const { run } = require('./api')` in a function binds an import.
        let is_required = bare
            .iter()
            .any(|binding| binding.is_imported && binding.start == start);
        let root = resolver.typer.file.root;
        entries
            .iter()
            .filter(|(_, scope)| scope.start_byte() == start)
            .any(|(function, scope)| {
                function.is_some() || (is_imported && (is_required || *scope == root))
            })
    }

    /// `_class_callback_target`: a class is passed on through its `__init__`,
    /// where it has one; its name can be a function's too.
    fn class_value(&mut self, value: Node<'t>, class: &str) {
        let variants = self.view().variants(class);
        if variants
            .iter()
            .any(|(name, _)| self.callable(name).is_some())
        {
            self.targets_of(Label::Class, class);
            return;
        }
        self.function_value(value, &member_of(class, INIT));
    }

    /// A function by its name, or a member; neither a type of the name nor a
    /// builtin's member is one the graph holds.
    fn function_value(&mut self, value: Node<'t>, target: &str) {
        let Some(label) = self.callable(target) else {
            return;
        };
        match self.member_values(value, target) {
            None => self.targets_of(label, target),
            Some(members) => {
                self.verdict = self.shared(members.len());
                for member in members {
                    let own = self.callable(member).unwrap_or(label);
                    self.edge(REFERENCES, own, member);
                }
            }
        }
    }

    /// `_resolve_property_access_callback`: the functions a member read as a
    /// value hands on where accessors share its name; None where none does.
    /// The reads of accessors have edges of their own, but for a receiver
    /// they do not follow.
    fn member_values<'n>(&self, value: Node<'t>, target: &'n str) -> Option<Vec<&'n str>>
    where
        'c: 'n,
    {
        let variants = self.view().variants(target);
        if !variants.iter().any(|(_, marks)| is_accessor(*marks)) {
            return None;
        }
        let kept = |keeps: &dyn Fn(Marks) -> bool| -> Vec<&'n str> {
            let kept = variants.iter().filter(|(_, marks)| keeps(*marks));
            kept.map(|(name, _)| *name).collect()
        };
        match self.side(value) {
            Side::Read(Some(is_static)) => {
                let is_there = |marks: Marks| marks.is_static == is_static;
                if variants
                    .iter()
                    .any(|(_, marks)| is_there(*marks) && is_accessor(*marks))
                {
                    return Some(Vec::new());
                }
                Some(kept(&is_there))
            }
            Side::Read(None) => {
                let is_this = matches!(
                    receiver_of(value),
                    Receiver::Value(receiver) if receiver.kind() == sx::THIS
                );
                if value.kind() == sx::MEMBER_EXPRESSION && is_this {
                    return Some(kept(&|marks| !is_accessor(marks)));
                }
                Some(Vec::new())
            }
            Side::Chained => {
                let first = variants.first().map(|(_, marks)| marks.is_static);
                variants
                    .iter()
                    .all(|(_, marks)| is_accessor(*marks) && Some(marks.is_static) == first)
                    .then(|| kept(&|marks| marks.is_getter))
            }
        }
    }

    fn side(&self, value: Node<'t>) -> Side {
        let typer = self.resolver.typer;
        if value.kind() != sx::MEMBER_EXPRESSION {
            return Side::Read(None);
        }
        let receiver = match receiver_of(value) {
            Receiver::Cast(_) => return Side::Read(Some(false)),
            Receiver::Unknown => return Side::Read(None),
            Receiver::Value(receiver) => receiver,
        };
        match receiver.kind() {
            sx::THIS => Side::Read(typer.this_side(value)),
            sx::IDENTIFIER => {
                let is_static = name_of(receiver, self.source()).and_then(|written| {
                    let held = self.scene.types.get(&written);
                    typer
                        .type_named(held.unwrap_or(&written))
                        .map(|_| held.is_none())
                });
                Side::Read(is_static)
            }
            _ => Side::Chained,
        }
    }

    /// `_emit_callback_targets`: each definition the name stands for, a
    /// class by its `__init__`.
    fn targets_of(&mut self, label: Label, target: &str) {
        let targets = self.namesakes(target);
        self.verdict = self.shared(targets.len());
        for target in targets {
            match self.view().label(target) {
                None => self.edge(REFERENCES, label, target),
                Some(own @ (Label::Function | Label::Method)) => {
                    self.edge(REFERENCES, own, target);
                }
                Some(Label::Class) => {
                    let init = member_of(target, INIT);
                    if self.view().is_registered(&init) {
                        self.edge(REFERENCES, Label::Method, &init);
                    }
                }
                Some(_) => {}
            }
        }
    }

    /// The one definition a binding named, else each that shares the name.
    fn namesakes<'n>(&self, target: &'n str) -> Vec<&'n str>
    where
        'c: 'n,
    {
        if self.resolver.bound.borrow().as_deref() == Some(target) {
            return vec![target];
        }
        let variants = self.view().variants(target);
        variants.into_iter().map(|(name, _)| name).collect()
    }
}
