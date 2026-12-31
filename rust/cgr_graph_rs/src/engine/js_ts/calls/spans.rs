//! Where in a JS/TS caller a variable holds another type than the caller's
//! one map says (`collect_scoped_declarations`, issues #3332 and #3647): a
//! `const op` in each case of a switch, a variable written again, one an
//! `instanceof` test narrows. Each stretch of source gives a name one type,
//! or none where the reads after a branch cannot know which write ran.

use std::cell::RefCell;
use std::collections::{HashMap, HashSet};

use tree_sitter::Node;

use super::nodes::{
    declaring_block, enclosing_value, field_text, inner_children, name_of, pattern_names,
    receiver_operand, unparenthesized, CALLABLES, CLASSES, DOT, HOISTED,
};
use super::reach::{guarded_regions, write_reach};
use super::scopes::{bound_by_callable, declarator_span, loop_span, parameter_names, span_of};
use super::types::{container_element, Typer, Types, RECEIVER_INSTANCE};
use crate::engine::js_ts::extract::{kind_in, same};
use crate::engine::js_ts::syntax as sx;

/// The type of a variable nothing can type where it is read
/// (`cs.UNTYPED_SPAN_BINDING`).
pub const UNTYPED: &str = "";
const INSTANCEOF: &str = "instanceof";

/// A name's type over a stretch of the source: its first byte, the byte
/// past its last, the name and the type (`SpanBinding`).
pub type SpanBinding = (usize, usize, String, String);

/// The functions a call to a name can run (`cs.JS_TS_CALLABLE_CLOSURE_TYPES`).
const CLOSURES: [&str; 3] = [
    sx::ARROW_FUNCTION,
    sx::FUNCTION_EXPRESSION,
    sx::FUNCTION_DECLARATION,
];
const GENERATORS: [&str; 2] = [sx::GENERATOR_FUNCTION, sx::GENERATOR_FUNCTION_DECLARATION];

/// Values by name, in the order the names came.
struct ByName<T> {
    places: HashMap<String, usize>,
    entries: Vec<(String, Vec<T>)>,
}

impl<T> ByName<T> {
    fn new() -> ByName<T> {
        ByName {
            places: HashMap::new(),
            entries: Vec::new(),
        }
    }

    fn of(&self, name: &str) -> &[T] {
        self.places
            .get(name)
            .map_or(&[], |at| self.entries[*at].1.as_slice())
    }

    fn holds(&self, name: &str) -> bool {
        self.places.contains_key(name)
    }

    /// The name's values, an empty list held for a name not met before.
    fn list(&mut self, name: &str) -> &mut Vec<T> {
        let at = match self.places.get(name) {
            Some(at) => *at,
            None => {
                self.entries.push((name.to_owned(), Vec::new()));
                self.places.insert(name.to_owned(), self.entries.len() - 1);
                self.entries.len() - 1
            }
        };
        &mut self.entries[at].1
    }
}

/// Where one declaration of a name holds, and the node that declares it.
#[derive(Clone, Copy)]
struct Declared<'t> {
    start: usize,
    end: usize,
    node: Node<'t>,
}

/// A write to a name and the callable it is in.
type Assigned<'t> = (Node<'t>, Node<'t>);

/// A stretch and the type a name holds there, None where it is unknown to
/// the declaration itself.
#[derive(Clone, PartialEq, Eq)]
struct Typed {
    start: usize,
    end: usize,
    found: Option<String>,
}

/// A declaration taking effect, or a write having run (`_BindingEvent`).
struct Event<'t> {
    site: usize,
    end: usize,
    name: String,
    node: Node<'t>,
    is_write: bool,
}

/// The names a caller declares and writes, and the types they were given so
/// far (`_ScopedNames`).
struct ScopedNames<'n, 't> {
    found: ByName<Declared<'t>>,
    assigned: ByName<Assigned<'t>>,
    local: &'n Types,
    spans: ByName<Typed>,
    /// What each callable's parameters are, by its node: they are read as
    /// one, for each of them.
    parameters: RefCell<HashMap<usize, Types>>,
}

/// The innermost of the stretches around a byte, the first of two of one
/// length.
fn innermost<T>(held: &[T], at: usize, bounds: impl Fn(&T) -> (usize, usize)) -> Option<&T> {
    held.iter()
        .filter(|entry| {
            let (start, end) = bounds(entry);
            start <= at && at < end
        })
        .min_by_key(|entry| {
            let (start, end) = bounds(entry);
            end - start
        })
}

impl<'t> ScopedNames<'_, 't> {
    /// `type_at`: the type a name read at a byte has.
    fn type_at(&self, name: &str, at: usize) -> Option<String> {
        match innermost(self.spans.of(name), at, |typed| (typed.start, typed.end)) {
            Some(typed) => typed.found.clone(),
            None => self.local.get(name).cloned(),
        }
    }

    /// `binding_span`: the nearest declaration of a name read at a byte.
    fn declared_at(&self, name: &str, at: usize) -> Option<Declared<'t>> {
        innermost(self.found.of(name), at, |declared| {
            (declared.start, declared.end)
        })
        .copied()
    }

    fn declare(&mut self, name: &str, (start, end): (usize, usize), node: Node<'t>) {
        self.found.list(name).push(Declared { start, end, node });
    }
}

impl<'t> Typer<'_, 't> {
    /// `collect_scoped_declarations`: where the caller's variables hold
    /// another type than `local` gives them. Callback bodies are walked too.
    pub fn span_bindings(self, caller: Node<'t>, local: &Types) -> Vec<SpanBinding> {
        let mut names = ScopedNames {
            found: ByName::new(),
            assigned: ByName::new(),
            local,
            spans: ByName::new(),
            parameters: RefCell::default(),
        };
        let mut narrowed: Vec<Vec<SpanBinding>> = Vec::new();
        self.declare_parameters(caller, &mut names);
        let mut pending: Vec<(Node<'t>, Node<'t>)> = Vec::new();
        let push = |node: Node<'t>, owner: Node<'t>, pending: &mut Vec<_>| {
            let inner = inner_children(node);
            pending.extend(inner.into_iter().rev().map(|child| (child, owner)));
        };
        push(caller, caller, &mut pending);
        while let Some((node, mut owner)) = pending.pop() {
            if kind_in(node, &CALLABLES) {
                owner = node;
                self.declare_parameters(node, &mut names);
            } else if let Some(name) = self.assigned_name(node) {
                names.assigned.list(&name).push((node, owner));
            } else if node.kind() == sx::BINARY_EXPRESSION {
                let regions = self.instanceof_regions(node);
                if !regions.is_empty() {
                    narrowed.push(regions);
                }
            } else {
                self.declare_names(node, owner, &mut names);
            }
            push(node, owner, &mut pending);
        }
        self.type_spans(&mut names);
        let mut bindings = conflicting_spans(&names);
        for regions in narrowed {
            narrow(regions, &names, &mut bindings);
        }
        bindings
    }

    /// The plain name an `=` writes.
    fn assigned_name(self, node: Node<'t>) -> Option<String> {
        if node.kind() != sx::ASSIGNMENT_EXPRESSION {
            return None;
        }
        let target = node
            .child_by_field_name(sx::FIELD_LEFT)
            .filter(|target| target.kind() == sx::IDENTIFIER)?;
        name_of(target, self.source())
    }

    /// `_scoped_parameters`.
    fn declare_parameters(self, callable: Node<'t>, names: &mut ScopedNames<'_, 't>) {
        for name in parameter_names(callable, self.source()) {
            names.declare(&name, span_of(callable), callable);
        }
    }

    /// `_scoped_binding`: a declaration's names, from where it ends: its
    /// initialiser still reads the variable outside it.
    fn declare_names(self, node: Node<'t>, owner: Node<'t>, names: &mut ScopedNames<'_, 't>) {
        let field = match node.kind() {
            sx::VARIABLE_DECLARATOR => return self.declare_variables(node, owner, names),
            sx::FOR_IN_STATEMENT => sx::FIELD_LEFT,
            sx::CATCH_CLAUSE => sx::FIELD_PARAMETER,
            _ => return,
        };
        let Some(target) = node.child_by_field_name(field) else {
            return;
        };
        let end = if node.kind() == sx::FOR_IN_STATEMENT {
            match loop_span(node, owner) {
                Some((_, end)) => end,
                None => return,
            }
        } else {
            node.end_byte()
        };
        for name in pattern_names(target, self.source()) {
            names.declare(&name, (target.end_byte(), end), node);
        }
    }

    /// `_scoped_declarator_binding`: a `var` holds in all of its function,
    /// even before its initialiser runs.
    fn declare_variables(self, node: Node<'t>, owner: Node<'t>, names: &mut ScopedNames<'_, 't>) {
        let Some(target) = node.child_by_field_name(sx::FIELD_NAME) else {
            return;
        };
        let declared = pattern_names(target, self.source());
        let is_var = self
            .file
            .parent(node)
            .is_some_and(|parent| parent.kind() == sx::VARIABLE_DECLARATION);
        if is_var {
            for name in &declared {
                names.declare(name, span_of(owner), node);
            }
            if node.child_by_field_name(sx::FIELD_VALUE).is_none() {
                return;
            }
        }
        let end = declarator_span(self.file, node, owner).1;
        for name in &declared {
            names.declare(name, (node.end_byte(), end), node);
        }
    }

    /// `_instanceof_bindings`: where `x instanceof Box` holds.
    fn instanceof_regions(self, node: Node<'t>) -> Vec<SpanBinding> {
        let source = self.source();
        if field_text(node, sx::FIELD_OPERATOR, source).as_deref() != Some(INSTANCEOF) {
            return Vec::new();
        }
        let left = node
            .child_by_field_name(sx::FIELD_LEFT)
            .filter(|left| left.kind() == sx::IDENTIFIER)
            .and_then(|left| name_of(left, source));
        let right = node
            .child_by_field_name(sx::FIELD_RIGHT)
            .and_then(|right| Some((right, name_of(right, source)?)));
        let (Some(name), Some((right, written))) = (left, right) else {
            return Vec::new();
        };
        // The right side is a value: a parameter of the name can hold any
        // class.
        let class = if right.kind() == sx::IDENTIFIER {
            self.value_class(right, &written)
        } else {
            self.scoped_class(node, &written)
        };
        let Some(class) = class.filter(|class| !class.is_empty()) else {
            return Vec::new();
        };
        guarded_regions(self.file, node)
            .into_iter()
            .map(|(start, end)| (start, end, name.clone(), class.clone()))
            .collect()
    }

    /// `_scoped_spans`: each declaration and write typed in the order they
    /// take effect. A loop reads the container in scope at its header, even
    /// when another loop binds the same name.
    fn type_spans(self, names: &mut ScopedNames<'_, 't>) {
        let mut events: Vec<Event<'t>> = Vec::new();
        for (name, declarations) in &names.found.entries {
            events.extend(declarations.iter().map(|declared| Event {
                site: declared.start,
                end: declared.end,
                name: name.clone(),
                node: declared.node,
                is_write: false,
            }));
        }
        for (name, assignments) in &names.assigned.entries {
            if !names.found.holds(name) {
                continue;
            }
            events.extend(assignments.iter().map(|(node, owner)| Event {
                site: node.end_byte(),
                end: owner.end_byte(),
                name: name.clone(),
                node: *node,
                is_write: true,
            }));
        }
        events.sort_by_key(|event| (event.site, event.is_write));
        let mut declarations: HashMap<String, Vec<(usize, usize)>> = HashMap::new();
        for event in events {
            self.apply(&event, names, &mut declarations);
        }
    }

    /// `_apply_binding_event`.
    fn apply(
        self,
        event: &Event<'t>,
        names: &mut ScopedNames<'_, 't>,
        declarations: &mut HashMap<String, Vec<(usize, usize)>>,
    ) {
        let name = &event.name;
        names.spans.list(name);
        if event.is_write {
            let written = self.written_type_at(event.node, names);
            let changes = written.as_ref().is_some_and(|written| {
                written.is_empty()
                    || names.type_at(name, event.node.start_byte()).as_ref() != Some(written)
            });
            if let Some(written) = written.filter(|_| changes) {
                let declared = declarations.get(name).map_or(&[][..], Vec::as_slice);
                let spans = self.write_spans(declared, event, &written);
                names.spans.list(name).extend(spans);
            }
            return;
        }
        // A hoisted `var` owns the writes even before its initialiser runs.
        let found = (event.site >= event.node.start_byte())
            .then(|| self.declaration_type(event.node, name, names))
            .flatten()
            .or_else(|| names.assigned.holds(name).then(|| UNTYPED.to_owned()));
        declarations
            .entry(name.clone())
            .or_default()
            .push((event.site, event.end));
        names.spans.list(name).push(Typed {
            start: event.site,
            end: event.end,
            found,
        });
    }

    /// `local_write_spans`: where a write to a variable can reach a read of
    /// it, to the end of the innermost declaration's scope.
    fn write_spans(
        self,
        declared: &[(usize, usize)],
        event: &Event<'t>,
        written: &str,
    ) -> Vec<Typed> {
        let owner = innermost(declared, event.node.start_byte(), |span| *span);
        let Some((_, end)) = owner else {
            return Vec::new();
        };
        write_reach(self.file, event.node, (*end).min(event.end))
            .into_iter()
            .map(|reach| Typed {
                start: reach.start,
                end: reach.end,
                found: Some(if reach.is_certain { written } else { UNTYPED }.to_owned()),
            })
            .collect()
    }

    /// `_scoped_declaration_type`.
    fn declaration_type(
        self,
        node: Node<'t>,
        name: &str,
        names: &ScopedNames<'_, 't>,
    ) -> Option<String> {
        match node.kind() {
            sx::VARIABLE_DECLARATOR => {
                node.child_by_field_name(sx::FIELD_NAME)
                    .filter(|target| target.kind() == sx::IDENTIFIER)?;
                let value = receiver_operand(node.child_by_field_name(sx::FIELD_VALUE));
                match value.filter(|value| value.kind() == sx::NEW_EXPRESSION) {
                    Some(value) => self.constructed_class(value),
                    None => self.declarator_type(node),
                }
            }
            sx::FOR_IN_STATEMENT => {
                let (_, right) = self.loop_binding(node)?;
                let container = (right.kind() == sx::IDENTIFIER)
                    .then(|| name_of(right, self.source()))
                    .flatten();
                let Some(container) = container else {
                    return self.element_type(right, names.local);
                };
                let held = names.type_at(&container, right.start_byte());
                if held.as_deref() == Some(UNTYPED) {
                    return held;
                }
                container_element(held.as_deref()).map(str::to_owned)
            }
            sx::CATCH_CLAUSE => None,
            _ => names
                .parameters
                .borrow_mut()
                .entry(node.id())
                .or_insert_with(|| self.parameter_types(node))
                .get(name)
                .cloned(),
        }
    }

    /// `_assigned_value_type`: what an assignment writes; untyped for a call
    /// nothing tells the result of, which a type written before it cannot
    /// carry through.
    fn written_type_at(self, assignment: Node<'t>, names: &ScopedNames<'_, 't>) -> Option<String> {
        let value = receiver_operand(assignment.child_by_field_name(sx::FIELD_RIGHT))?;
        if value.kind() == sx::NEW_EXPRESSION {
            return self.constructed_class(value);
        }
        if value.kind() != sx::CALL_EXPRESSION {
            return None;
        }
        if let Some(found) = self.call_result(value, names) {
            return Some(found);
        }
        let annotation = field_text(assignment, sx::FIELD_LEFT, self.source())
            .filter(|target| !target.is_empty())
            .and_then(|target| names.declared_at(&target, assignment.start_byte()))
            .and_then(|declared| declared.node.child_by_field_name(sx::FIELD_TYPE));
        match annotation {
            Some(annotation) => self.annotation_type(annotation),
            None => Some(UNTYPED.to_owned()),
        }
    }

    /// `_scoped_call_result`: the class a call evaluates to, by the function
    /// or the class its callee's name holds where it is called.
    fn call_result(self, call: Node<'t>, names: &ScopedNames<'_, 't>) -> Option<String> {
        let callee = call.child_by_field_name(sx::FIELD_FUNCTION)?;
        if callee.kind() == sx::MEMBER_EXPRESSION {
            return self.method_result(callee, names);
        }
        if callee.kind() != sx::IDENTIFIER {
            return None;
        }
        let name = name_of(callee, self.source())?;
        if let Some(target) = self.factory_at(callee, &name, names) {
            if kind_in(target, &GENERATORS) {
                return Some(UNTYPED.to_owned());
            }
            if !kind_in(target, &CLOSURES) {
                return None;
            }
            return self.chain_type(target, false);
        }
        if bound_by_callable(self.file, callee, &name, None) {
            return None;
        }
        let imported = self
            .view
            .imported(self.module_qn(), &name)
            .filter(|imported| !imported.is_empty())?;
        self.callable_result(imported, false, false)
    }

    /// `_factory_at`: the function a name holds where it is called: what
    /// declares or initialises it, or the last write in an enclosing
    /// callable that reaches the call.
    fn factory_at(
        self,
        site: Node<'t>,
        name: &str,
        names: &ScopedNames<'_, 't>,
    ) -> Option<Node<'t>> {
        let (binding, target) = self.initial_factory(site, name, names);
        unparenthesized(self.assigned_factory(site, name, binding, target, names))
    }

    /// `_factory_binding`: the declaration a name reads, and the nearest
    /// block's own one of it.
    fn factory_binding(
        self,
        site: Node<'t>,
        name: &str,
        names: &ScopedNames<'_, 't>,
    ) -> (Option<Node<'t>>, Option<Node<'t>>) {
        let declared = enclosing_value(self.file, site, name);
        let hoisted = declared.filter(|declared| {
            kind_in(*declared, &HOISTED)
                && !bound_by_callable(self.file, site, name, declaring_block(self.file, *declared))
        });
        if hoisted.is_some() {
            return (hoisted, hoisted);
        }
        let binding = names
            .declared_at(name, site.start_byte())
            .map(|declared| declared.node);
        (binding, declared)
    }

    /// `_initial_factory_target`.
    fn initial_factory(
        self,
        site: Node<'t>,
        name: &str,
        names: &ScopedNames<'_, 't>,
    ) -> (Option<Node<'t>>, Option<Node<'t>>) {
        let (binding, declared) = self.factory_binding(site, name, names);
        match binding {
            Some(held) if held.kind() == sx::VARIABLE_DECLARATOR => {
                let target = (held.end_byte() <= site.start_byte())
                    .then(|| held.child_by_field_name(sx::FIELD_VALUE))
                    .flatten();
                (binding, target)
            }
            Some(held) => {
                let is_declared = declared.is_some_and(|declared| same(declared, held));
                (binding, binding.filter(|_| is_declared))
            }
            None if !bound_by_callable(self.file, site, name, None) => {
                let functions = self.file.functions_named(name).iter().copied();
                let target = functions
                    .into_iter()
                    .find(|function| declaring_block(self.file, *function).is_none());
                (None, target)
            }
            None => (None, None),
        }
    }

    /// `_assigned_factory_target`.
    fn assigned_factory(
        self,
        site: Node<'t>,
        name: &str,
        binding: Option<Node<'t>>,
        initial: Option<Node<'t>>,
        names: &ScopedNames<'_, 't>,
    ) -> Option<Node<'t>> {
        let at = site.start_byte();
        let initialised = binding.filter(|binding| {
            binding.kind() == sx::VARIABLE_DECLARATOR
                && binding.end_byte() <= at
                && binding.child_by_field_name(sx::FIELD_VALUE).is_some()
        });
        let mut target = initial;
        for (assignment, owner) in names.assigned.of(name) {
            let may_reach = assignment.end_byte() <= at && at < owner.end_byte();
            if !may_reach
                || initialised.is_some_and(|binding| assignment.end_byte() < binding.end_byte())
            {
                continue;
            }
            let (written, _) = self.factory_binding(*assignment, name, names);
            if written.map(|node| node.id()) != binding.map(|node| node.id()) {
                continue;
            }
            let reach = write_reach(self.file, *assignment, owner.end_byte())
                .into_iter()
                .find(|reach| reach.start <= at && at < reach.end);
            if let Some(reach) = reach {
                target = reach
                    .is_certain
                    .then(|| assignment.child_by_field_name(sx::FIELD_RIGHT))
                    .flatten();
            }
        }
        target
    }

    /// `_scoped_method_result`: the class `x.make()` evaluates to, by what
    /// `x` holds where it is called.
    fn method_result(self, callee: Node<'t>, names: &ScopedNames<'_, 't>) -> Option<String> {
        let source = self.source();
        let receiver = callee
            .child_by_field_name(sx::FIELD_OBJECT)
            .filter(|receiver| receiver.kind() == sx::IDENTIFIER)?;
        let member =
            field_text(callee, sx::FIELD_PROPERTY, source).filter(|member| !member.is_empty())?;
        let name = name_of(receiver, source)?;
        let (class, is_static) = self.method_owner(receiver, &name, names);
        let class = class.filter(|class| !class.is_empty())?;
        let found = self.callable_result(&format!("{class}{DOT}{member}"), is_static, false)?;
        Some(if found == RECEIVER_INSTANCE {
            class
        } else {
            found
        })
    }

    /// `_scoped_method_target`: the class a receiver's name reaches a method
    /// of, and whether the name is the class itself.
    fn method_owner(
        self,
        receiver: Node<'t>,
        name: &str,
        names: &ScopedNames<'_, 't>,
    ) -> (Option<String>, bool) {
        let at = receiver.start_byte();
        let binding = names.declared_at(name, at);
        let declared = enclosing_value(self.file, receiver, name)
            .filter(|declared| kind_in(*declared, &CLASSES));
        if let Some(declared) = declared {
            let limit = declaring_block(self.file, declared);
            let is_inner = binding.zip(limit).is_some_and(|(binding, limit)| {
                limit.start_byte() <= binding.start && binding.end <= limit.end_byte()
            });
            if !is_inner && !bound_by_callable(self.file, receiver, name, limit) {
                return (self.declared_class(declared), true);
            }
        }
        if binding.is_some() {
            return (names.type_at(name, at), false);
        }
        if bound_by_callable(self.file, receiver, name, None) {
            return (None, false);
        }
        (self.class_named(name), true)
    }
}

/// `_finalize_scoped_bindings`: the stretches of each name whose types
/// differ; of a name one loop alone binds, the loop's when the map says
/// otherwise.
fn conflicting_spans(names: &ScopedNames<'_, '_>) -> Vec<SpanBinding> {
    let mut bindings = Vec::new();
    for (name, spans) in &names.spans.entries {
        let looped = names
            .found
            .of(name)
            .first()
            .is_some_and(|declared| declared.node.kind() == sx::FOR_IN_STATEMENT);
        if let ([only], true) = (spans.as_slice(), looped) {
            let flat = names.local.get(name);
            let differs = only.found.is_some() && only.found.as_ref() != flat;
            let found = only.found.clone().filter(|_| differs);
            if let Some(found) = found.filter(|found| !found.is_empty() || flat.is_some()) {
                bindings.push((only.start, only.end, name.clone(), found));
            }
            continue;
        }
        let types: HashSet<&String> = spans
            .iter()
            .filter_map(|span| span.found.as_ref())
            .collect();
        if types.len() < 2 {
            continue;
        }
        bindings.extend(spans.iter().map(|span| {
            let found = span.found.clone().unwrap_or_default();
            (span.start, span.end, name.clone(), found)
        }));
    }
    bindings
}

/// `_narrowed_bindings`: a test's regions, each up to the first write of the
/// name in it, with what declares the name again inside.
fn narrow(regions: Vec<SpanBinding>, names: &ScopedNames<'_, '_>, bindings: &mut Vec<SpanBinding>) {
    for (start, end, name, bound) in regions {
        let stop = names
            .assigned
            .of(&name)
            .iter()
            .map(|(write, _)| write.start_byte())
            .filter(|write| start <= *write && *write < end)
            .min()
            .unwrap_or(end);
        let inner: Vec<SpanBinding> = names
            .spans
            .of(&name)
            .iter()
            .filter(|typed| start < typed.start && typed.end <= stop)
            .map(|typed| {
                let found = typed.found.clone().unwrap_or_default();
                (typed.start, typed.end, name.clone(), found)
            })
            .collect();
        bindings.push((start, stop, name, bound));
        bindings.extend(inner);
        if stop < end {
            break;
        }
    }
}
