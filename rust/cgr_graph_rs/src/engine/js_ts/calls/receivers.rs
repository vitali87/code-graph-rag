//! What the receiver of a call is declared as where the call stands
//! (`_js_receiver_declaration` in `call_processor.py`): by the annotation or
//! the JSDoc of the name it is read by, by the value that name was given
//! when no other can have reached it, by the class around `this`, or, for
//! `a.b.c`, by what each class declares the next field as.

use std::cell::OnceCell;
use std::collections::HashMap;

use tree_sitter::Node;

use super::annotations::Declared;
use super::bindings::CallerScope;
use super::fields::Property;
use super::intros::{introduction_at, Given};
use super::nodes::{
    enclosing_value, field_name, first_value, method_call, name_of, receiver_operand, CALLABLES,
    CLASSES, DOT,
};
use super::resolver::{Receiver, Resolver, Site, BUILTIN_TYPES};
use super::scopes::bound_by_scope;
use super::spans::{SpanBinding, UNTYPED};
use super::types::{member_of, Types};
use super::CallerTypes;
use crate::engine::generics::Generics;
use crate::engine::go::extract::{named_children, text};
use crate::engine::js_ts::bases::GLOBAL_CLASSES;
use crate::engine::js_ts::extract::{kind_in, same, span};
use crate::engine::js_ts::syntax as sx;
use crate::engine::merge::Label;

/// The indexes that name a property, none an element
/// (`cs.TS_PROPERTY_NAME_INDEX_TYPES`).
const NAMING_INDEXES: [&str; 2] = [sx::STRING, sx::TEMPLATE_STRING];
const LOOPS: [&str; 4] = [
    sx::FOR_STATEMENT,
    sx::FOR_IN_STATEMENT,
    sx::WHILE_STATEMENT,
    sx::DO_STATEMENT,
];
const DECLARATION_PARTS: [&str; 3] = [
    sx::VARIABLE_DECLARATOR,
    sx::LEXICAL_DECLARATION,
    sx::VARIABLE_DECLARATION,
];

/// The object every global value is a property of (`cs.JS_GLOBAL_THIS`).
pub(super) const GLOBAL_THIS: &str = "globalThis";
/// The global values a module can name with no declaration, its classes and
/// builtin types aside (`cs.JS_GLOBAL_VALUE_NAMES`).
const GLOBAL_VALUES: [&str; 26] = [
    "Math",
    "JSON",
    "Reflect",
    "Intl",
    "Atomics",
    GLOBAL_THIS,
    "console",
    "parseInt",
    "parseFloat",
    "isNaN",
    "isFinite",
    "encodeURIComponent",
    "decodeURIComponent",
    "setTimeout",
    "clearTimeout",
    "setInterval",
    "clearInterval",
    "Symbol",
    "BigInt",
    "WeakRef",
    "Proxy",
    "encodeURI",
    "decodeURI",
    "queueMicrotask",
    "structuredClone",
    "fetch",
];

/// Whether the name is a value every module can read undeclared.
pub(super) fn is_global_value(name: &str) -> bool {
    GLOBAL_VALUES.contains(&name) || BUILTIN_TYPES.contains(&name) || GLOBAL_CLASSES.contains(&name)
}

/// A stretch of the source where a variable has another type: its first
/// byte, the byte past its last, and the type.
type Stretch<'q> = (usize, usize, &'q str);

/// A caller whose calls are resolved, and the types of its variables.
pub struct Scene<'q, 't> {
    pub node: Node<'t>,
    pub qualified_name: &'q str,
    /// The caller its names are looked up for: none for what the file's top
    /// level refers to, which no local of its hides.
    caller: Option<&'q str>,
    pub class_context: Option<&'q str>,
    pub types: &'q Types,
    stretches: HashMap<&'q str, Vec<Stretch<'q>>>,
    /// What few calls ask: what the caller's names are written as, and the
    /// generics among them.
    pub(super) scope: OnceCell<CallerScope<'t>>,
    pub(super) generics: OnceCell<Generics>,
}

impl<'q, 't> Scene<'q, 't> {
    pub fn new(
        node: Node<'t>,
        qualified_name: &'q str,
        class_context: Option<&'q str>,
        types: &'q CallerTypes,
    ) -> Scene<'q, 't> {
        let mut stretches: HashMap<&str, Vec<Stretch<'_>>> = HashMap::new();
        for (start, end, name, held) in &types.spans as &[SpanBinding] {
            stretches
                .entry(name)
                .or_default()
                .push((*start, *end, held));
        }
        Scene {
            node,
            qualified_name,
            caller: Some(qualified_name),
            class_context: class_context.filter(|class| !class.is_empty()),
            types: &types.types,
            stretches,
            scope: OnceCell::new(),
            generics: OnceCell::new(),
        }
    }

    /// The same, of names that are looked up for no caller.
    pub fn for_no_caller(self) -> Scene<'q, 't> {
        Scene {
            caller: None,
            ..self
        }
    }

    /// `_narrowest_span_binding`: the type a variable has at a byte alone.
    pub fn type_at(&self, name: &str, at: usize) -> Option<&'q str> {
        self.stretches
            .get(name)?
            .iter()
            .filter(|(start, end, _)| *start <= at && at < *end)
            .min_by_key(|(start, end, _)| end - start)
            .map(|(_, _, held)| *held)
    }

    /// The call of a name from this caller.
    pub fn site<'s>(&'s self, name: &'s str, types: &'s Types, point: usize) -> Site<'s, 't> {
        Site {
            name,
            types,
            class_context: self.class_context,
            caller: self.caller,
            node: Some(self.node),
            point: Some(point),
            receiver: Receiver::Other,
            binds_bare: true,
            is_tag: false,
        }
    }
}

/// `_js_member_chain`: what `h.store.client` starts from and its fields, the
/// last one written first; None when a part has no plain name.
fn member_chain<'t>(receiver: Option<Node<'t>>, source: &[u8]) -> Option<(Node<'t>, Vec<String>)> {
    let mut fields = Vec::new();
    let mut receiver = receiver_operand(receiver)?;
    while receiver.kind() == sx::MEMBER_EXPRESSION {
        fields.push(field_name(receiver, sx::FIELD_PROPERTY, source)?);
        receiver = receiver_operand(receiver.child_by_field_name(sx::FIELD_OBJECT))?;
    }
    Some((receiver, fields))
}

impl<'t> Resolver<'_, 't> {
    /// What the receiver is declared as; None when nothing says.
    pub(super) fn declaration(
        &self,
        scene: &Scene<'_, 't>,
        receiver: Option<Node<'t>>,
    ) -> Option<Declared> {
        self.declared(scene, receiver, |read| self.name_declaration(scene, read))
    }

    /// The same of a member read as a value (`_JsValueContext`), whose
    /// receiver's name says no more than is written for it: what it was
    /// given may be long gone.
    pub(super) fn declaration_of_value(
        &self,
        scene: &Scene<'_, 't>,
        receiver: Option<Node<'t>>,
    ) -> Option<Declared> {
        self.declared(scene, receiver, |read| self.written_declaration(read))
    }

    fn declared(
        &self,
        scene: &Scene<'_, 't>,
        receiver: Option<Node<'t>>,
        of_name: impl Fn(Node<'t>) -> Option<Declared>,
    ) -> Option<Declared> {
        let (root, mut fields) = member_chain(receiver, self.typer.source())?;
        let own = match fields.last() {
            Some(field) => self.own_property(root, field),
            None => Property::Missing,
        };
        let mut declared = match own {
            Property::Own(declared) => {
                fields.pop();
                declared
            }
            Property::Missing => self.root_declaration(scene, root, of_name),
        };
        for field in fields.iter().rev() {
            let holder = declared.filter(|holder| !holder.is_foreign)?;
            let class = self.typer.reexported(&holder.name, false)?;
            declared = self.typer.property_type(&class, field);
        }
        declared
    }

    /// `_js_this_property_type`: `this.field`, by the class the syntax gives
    /// `this`, one without a name included.
    fn own_property(&self, receiver: Node<'t>, field: &str) -> Property {
        if !self.typer.is_instance_this(Some(receiver)) {
            return Property::Missing;
        }
        let mut current = self.typer.file.parent(receiver);
        while let Some(here) = current {
            if kind_in(here, &CLASSES) {
                return self.typer.own_property(here, field);
            }
            current = self.typer.file.parent(here);
        }
        Property::Missing
    }

    /// `_js_receiver_root`.
    fn root_declaration(
        &self,
        scene: &Scene<'_, 't>,
        receiver: Node<'t>,
        of_name: impl Fn(Node<'t>) -> Option<Declared>,
    ) -> Option<Declared> {
        match receiver.kind() {
            sx::AS_EXPRESSION => self.typer.declared_by(named_children(receiver).pop()?),
            sx::THIS => scene
                .class_context
                .filter(|_| self.typer.is_instance_this(Some(receiver)))
                .map(|class| Declared::own(class.to_owned())),
            sx::IDENTIFIER => of_name(receiver),
            sx::SUBSCRIPT_EXPRESSION => self.element_declaration(receiver),
            _ => None,
        }
    }

    /// `_js_identifier_declaration`.
    pub(super) fn name_declaration(
        &self,
        scene: &Scene<'_, 't>,
        read: Node<'t>,
    ) -> Option<Declared> {
        let typer = self.typer;
        let name = name_of(read, typer.source())?;
        let introduced = introduction_at(typer.file, read, &name)
            .filter(|introduced| !self.is_captured_stale(scene, read, &name, *introduced));
        let Some((_, given)) = introduced else {
            return self.global_declaration(&name);
        };
        match given {
            Given::Argument(callable) => return typer.parameter_type(callable, &name),
            Given::Value(value) => {
                if let Some(annotation) = self.declarator_annotation(value) {
                    return typer.annotated(annotation);
                }
                // An untyped write, or two that meet, took the first value's
                // word away.
                let is_stale = scene.type_at(&name, read.start_byte()) == Some(UNTYPED)
                    || self.may_be_rewritten(read, &name, value);
                if is_stale {
                    return None;
                }
                let result = self.result_declaration(scene, value);
                if result.is_some() {
                    return result;
                }
            }
            Given::Part(_) | Given::Unknown => {}
        }
        typer.given_class(given, &name, 0).map(Declared::own)
    }

    /// `_js_identifier_declaration` of a value: its receiver's annotation, or
    /// the class of what it is taken out of.
    fn written_declaration(&self, read: Node<'t>) -> Option<Declared> {
        let typer = self.typer;
        let name = name_of(read, typer.source())?;
        let Some((_, given)) = introduction_at(typer.file, read, &name) else {
            return self.global_declaration(&name);
        };
        match given {
            Given::Argument(callable) => typer.parameter_type(callable, &name),
            Given::Value(value) => typer.annotated(self.declarator_annotation(value)?),
            Given::Part(_) | Given::Unknown => {
                typer.given_class(given, &name, 0).map(Declared::own)
            }
        }
    }

    /// Whether a function around the caller introduces the name with a value
    /// that may be written over, and the caller's types hold none for it.
    fn is_captured_stale(
        &self,
        scene: &Scene<'_, 't>,
        read: Node<'t>,
        name: &str,
        (scope, given): (Node<'t>, Given<'t>),
    ) -> bool {
        let Given::Value(value) = given else {
            return false;
        };
        kind_in(scope, &CALLABLES)
            && scope.start_byte() < scene.node.start_byte()
            && !scene.types.contains_key(name)
            && self.may_be_rewritten(read, name, value)
    }

    /// `_js_declarator_annotation`.
    fn declarator_annotation(&self, value: Node<'t>) -> Option<Node<'t>> {
        self.typer
            .file
            .parent(value)
            .filter(|declarator| declarator.kind() == sx::VARIABLE_DECLARATOR)?
            .child_by_field_name(sx::FIELD_TYPE)
    }

    /// `_js_global_declaration`: `Date` and `console`, where nothing binds
    /// the name.
    fn global_declaration(&self, name: &str) -> Option<Declared> {
        let (view, module_qn) = (self.typer.view, self.typer.module_qn());
        let is_global = is_global_value(name)
            && view.imported(module_qn, name).is_none()
            && !view.is_registered(&member_of(module_qn, name));
        is_global.then(|| Declared::foreign(name.to_owned()))
    }

    /// `_js_may_be_rewritten`: whether a read of the name given `value` may
    /// come after another write to it.
    fn may_be_rewritten(&self, read: Node<'t>, name: &str, value: Node<'t>) -> bool {
        let file = self.typer.file;
        file.writes_of(name).iter().any(|write| {
            self.may_run_before(*write, read, value)
                && introduction_at(file, *write, name).is_some_and(
                    |(_, given)| matches!(given, Given::Value(held) if same(held, value)),
                )
        })
    }

    fn nearest_function(&self, node: Option<Node<'t>>) -> Option<usize> {
        let mut current = node;
        while let Some(here) = current.filter(|here| !kind_in(*here, &CALLABLES)) {
            current = self.typer.file.parent(here);
        }
        current.map(|function| function.id())
    }

    /// `_js_may_run_before`: whether a write may run before a read, both of
    /// the name `value` initialises. A later one does in a function of its
    /// own, which may run at any time, and in a loop the read is in, unless
    /// each round declares the name again.
    fn may_run_before(&self, write: Node<'t>, read: Node<'t>, value: Node<'t>) -> bool {
        let file = self.typer.file;
        if write.start_byte() < read.start_byte() {
            return true;
        }
        let function = self.nearest_function(Some(read));
        if self.nearest_function(Some(write)) != function
            || self.nearest_function(file.parent(value)) != function
        {
            return true;
        }
        let holds_write = |node: Node<'t>| node.end_byte() >= write.end_byte();
        let mut current = file.parent(read);
        while let Some(here) = current.filter(|here| here.start_byte() > value.start_byte()) {
            if kind_in(here, &LOOPS) && holds_write(here) {
                return true;
            }
            current = file.parent(here);
        }
        // `for (let s = first(); s.ok(); s = next())` declares it once.
        let mut header = file.parent(value);
        while let Some(here) = header.filter(|here| kind_in(*here, &DECLARATION_PARTS)) {
            header = file.parent(here);
        }
        header.is_some_and(|header| header.kind() == sx::FOR_STATEMENT && holds_write(header))
    }

    /// `_js_result_declaration`: the class of a local given an awaited call,
    /// or a call made on another's result or on a new instance.
    fn result_declaration(&self, scene: &Scene<'_, 't>, value: Node<'t>) -> Option<Declared> {
        let awaited = receiver_operand(Some(value));
        if let Some(awaited) = awaited.filter(|node| node.kind() == sx::AWAIT_EXPRESSION) {
            return self.awaited_class(scene, awaited).map(Declared::own);
        }
        if value.kind() != sx::CALL_EXPRESSION {
            return None;
        }
        value
            .child_by_field_name(sx::FIELD_FUNCTION)
            .filter(|callee| callee.kind() == sx::MEMBER_EXPRESSION)?
            .child_by_field_name(sx::FIELD_OBJECT)
            .filter(|object| kind_in(*object, &[sx::NEW_EXPRESSION, sx::CALL_EXPRESSION]))?;
        let written = name_of(value, self.typer.source())?;
        let nothing = Types::new();
        let held = self.chain_type(
            &written,
            Site {
                point: Some(value.start_byte()),
                ..Site::of_name(&written, &nothing)
            },
        );
        held.filter(|class| !class.is_empty())
            .map(|class| Declared {
                from_chain: true,
                ..Declared::own(class)
            })
    }

    /// `_js_subscript_declaration`: `xs[0]` is an element of what `xs` is
    /// declared as.
    fn element_declaration(&self, receiver: Node<'t>) -> Option<Declared> {
        let object = receiver
            .child_by_field_name(sx::FIELD_OBJECT)
            .filter(|object| object.kind() == sx::IDENTIFIER)?;
        receiver
            .child_by_field_name(sx::FIELD_INDEX)
            .filter(|index| !kind_in(*index, &NAMING_INDEXES))?;
        let name = name_of(object, self.typer.source())?;
        let (_, given) = introduction_at(self.typer.file, object, &name)?;
        let annotation = match given {
            Given::Argument(callable) => self.typer.parameter_annotation(callable, &name),
            Given::Value(value) => self.declarator_annotation(value),
            Given::Part(_) | Given::Unknown => None,
        };
        self.typer.declared_element(annotation?.named_child(0)?)
    }

    /// `_js_awaited_class`: the class an awaited call is fulfilled with, read
    /// in the module of what it calls.
    pub(super) fn awaited_class(&self, scene: &Scene<'_, 't>, awaited: Node<'t>) -> Option<String> {
        let source = self.typer.source();
        let call = receiver_operand(first_value(awaited))
            .filter(|call| call.kind() == sx::CALL_EXPRESSION)?;
        let callee = receiver_operand(call.child_by_field_name(sx::FIELD_FUNCTION))?;
        let name = match callee.kind() {
            sx::IDENTIFIER => name_of(callee, source),
            sx::MEMBER_EXPRESSION => method_call(callee, source),
            _ => None,
        }
        .filter(|name| !name.is_empty())?;
        let (head, method) = match name.split_once(DOT) {
            Some((head, method)) => (head, Some(method).filter(|method| !method.is_empty())),
            None => (name.as_str(), None),
        };
        if bound_by_scope(self.typer.file, callee, head, None) {
            // Not the module's binding, but a nearer one.
            if method.is_some() {
                return None;
            }
            let nearer = self.nearer_function(scene, callee, head)?;
            return self
                .typer
                .returned_class(self.typer.chain_type(nearer, true)?);
        }
        let (factory, is_static) = self.awaited_factory(head, method)?;
        self.typer.result_class(&factory, is_static, true)
    }

    /// `_js_awaited_factory`: what the module's own `head()` or
    /// `head.method()` runs, and whether that is a class's static method.
    fn awaited_factory(&self, head: &str, method: Option<&str>) -> Option<(String, bool)> {
        let (typer, view) = (self.typer, self.typer.view);
        let imported = view.imported(typer.module_qn(), head);
        // `_js_module_binding`: none for a namespace, which is the module
        // itself.
        let bound = match imported {
            None => Some(member_of(typer.module_qn(), head)),
            Some(_) if view.binds_whole_module(typer.module_qn(), head) => None,
            Some(target) => Some(typer.followed(target, false, false)?),
        };
        match (bound, method) {
            (Some(target), None) => Some((target, false)),
            (Some(class), Some(method)) => {
                Some((typer.static_member_target(&class, method)?, true))
            }
            (None, _) => self
                .namespace_member(imported?, method?, false)
                .filter(|found| view.label(found) == Some(Label::Function))
                .map(|found| (found, false)),
        }
    }

    /// `_js_nearer_function`: the function a block or a callable around the
    /// callee gives the name.
    fn nearer_function(
        &self,
        scene: &Scene<'_, 't>,
        callee: Node<'t>,
        name: &str,
    ) -> Option<Node<'t>> {
        let file = self.typer.file;
        let mut declared = enclosing_value(file, callee, name)?;
        if declared.kind() == sx::VARIABLE_DECLARATOR {
            let value = receiver_operand(declared.child_by_field_name(sx::FIELD_VALUE))?;
            if self.may_be_rewritten(callee, name, value) {
                return None;
            }
            declared = value;
        }
        if !kind_in(declared, &CALLABLES) {
            return None;
        }
        let landed = &self
            .typer
            .view
            .recorded(self.typer.module_qn(), span(declared))?
            .qualified_name;
        if !self.typer.view.is_registered(landed) {
            return None;
        }
        // A parameter or a loop's name can be nearer still, which the lookup
        // of the call itself knows.
        let judged = self.verdict.borrow().clone();
        let found = self.target(scene.site(name, scene.types, callee.start_byte()));
        self.verdict.replace(judged);
        (found.as_ref() == Some(landed)).then_some(declared)
    }
}

/// `_ts_cast_target`: the type the receiver of a member is cast to:
/// `(s as Service).handle` and `(<Service>s).handle`.
pub(super) fn cast_type(member: Node<'_>) -> Option<Node<'_>> {
    let receiver = receiver_operand(member.child_by_field_name(sx::FIELD_OBJECT))?;
    match receiver.kind() {
        sx::AS_EXPRESSION => named_children(receiver).pop(),
        sx::TYPE_ASSERTION => receiver
            .named_child(0)
            .filter(|arguments| arguments.kind() == sx::TYPE_ARGUMENTS)?
            .named_child(0),
        _ => None,
    }
}

/// `_js_awaited_receiver`: the `await x` of `(await x).member`.
pub(super) fn awaited_receiver(member: Node<'_>) -> Option<Node<'_>> {
    if member.kind() != sx::MEMBER_EXPRESSION {
        return None;
    }
    receiver_operand(member.child_by_field_name(sx::FIELD_OBJECT))
        .filter(|receiver| receiver.kind() == sx::AWAIT_EXPRESSION)
}

/// The name of the member a member expression reads.
pub(super) fn member_name(member: Node<'_>, source: &[u8]) -> Option<String> {
    member
        .child_by_field_name(sx::FIELD_PROPERTY)
        .map(|property| text(property, source))
}
