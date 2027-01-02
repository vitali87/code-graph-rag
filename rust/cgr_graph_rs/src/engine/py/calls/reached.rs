//! Which definitions each call of a caller can reach, and how sure that is
//! (`_ingest_named_call` in `codebase_rag/parsers/call_processor.py`): the
//! types its receiver has where the call stands, then what the caller's own
//! variables hold there, then what the call's name leads to (`resolver`).

use std::borrow::Cow;
use std::collections::HashSet;
use std::rc::Rc;

use super::aliases::Factory;
use super::body::{Body, ClassBindings};
use super::callers::RECEIVERS;
use super::classes::Hit;
use super::elements::{Scope, Selection};
use super::flow::{call_base, Binding, Kind};
use super::generics::Written;
use super::rebinding::{receiver_annotation, receiver_rebinding};
use super::resolver::Site;
use super::text::{head_and_rest, joined, DOT};
use super::{Receiver, Verdict};
use crate::engine::generics::Reader;
use crate::engine::merge::Label;
use crate::engine::py::syntax as py;
use crate::engine::py::types::around::Binders;
use crate::engine::py::types::receivers::receiver_is_the_class;
use crate::engine::py::types::scopes::{bindings_in, pattern_names, COMPREHENSIONS, NESTED_SCOPES};
use crate::engine::py::types::syntax_node::Syn;
use crate::engine::py::types::unions::union_members;
use crate::engine::py::types::Types;
use crate::engine::py::visible::Asked;

/// The receivers whose type is read where the call stands.
const TYPED_RECEIVERS: [&str; 3] = [py::IDENTIFIER, py::SUBSCRIPT, py::CALL];
/// What a variable can hold that a call of it runs (`_FLOW_CALLABLE_LABELS`).
const CALLABLE: [Label; 3] = [Label::Function, Label::Method, Label::Class];
const OPEN_BRACKET: char = '[';

/// A definition a call reaches, and how sure that is.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Callee {
    pub label: String,
    pub qualified_name: String,
    pub verdict: Verdict,
}

/// A member that no definition of its name was found for: the class of its
/// receiver by each of the views that lack it, and whether there may be more
/// of them (`_record_field_call`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Missed {
    pub receivers: Vec<Option<String>>,
    pub is_incomplete: bool,
}

/// What a call leads to.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct Reached {
    pub callees: Vec<Callee>,
    pub missed: Option<Missed>,
    /// The function whose result is called (`_record_factory_call`).
    pub factory: Option<Factory>,
}

/// What a type checker says of a call (`resolve_python_call_site`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Told {
    /// It leaves the project.
    Outside,
    Definition(String),
}

/// A call as it stands in its caller.
struct Called<'f, 'c> {
    node: Syn<'f>,
    name: &'c str,
    /// The comprehensions and the lambdas around it.
    binders: Binders<'f>,
    told: Option<&'c Told>,
}

impl Called<'_, '_> {
    /// Its receiver and the member called, when it has one.
    fn member(&self) -> Option<(&str, &str)> {
        self.name.rsplit_once(DOT)
    }
}

fn is_ascii_word(byte: u8) -> bool {
    byte == b'_' || byte.is_ascii_alphanumeric()
}

/// `_assignments`: how often `name` stands before a `=` of its line in
/// `source`. The bytes are read, so a letter outside ASCII parts two words.
pub(super) fn writes_of(source: &[u8], name: &[u8]) -> usize {
    const ENDS: [u8; 3] = [b'=', b'\n', b';'];
    let is_edge = |at: usize| {
        let before = at > 0 && is_ascii_word(source[at - 1]);
        before != source.get(at).copied().is_some_and(is_ascii_word)
    };
    let mut count = 0;
    let mut from = 0;
    if name.is_empty() {
        return 0;
    }
    let next = |from: usize| {
        let mut places = source[from..].windows(name.len());
        places.position(|place| place == name)
    };
    while let Some(found) = next(from) {
        let start = from + found;
        let end = start + name.len();
        from = start + 1;
        if !is_edge(start) || !is_edge(end) {
            continue;
        }
        let stop = source[end..].iter().position(|byte| ENDS.contains(byte));
        if let Some(stop) = stop.filter(|stop| source[end + stop] == b'=') {
            count += 1;
            from = end + stop + 1;
        }
    }
    count
}

/// `_executing_class_body`: the class's body that runs `call` itself.
fn running_class_body(call: Syn<'_>) -> Option<Syn<'_>> {
    let mut child = call;
    while let Some(scope) = child.parent() {
        if scope.one_of(&COMPREHENSIONS) {
            return None;
        }
        if scope.one_of(&NESTED_SCOPES) && scope.field(py::FIELD_BODY) == Some(child) {
            return scope.is(py::CLASS_DEFINITION).then_some(child);
        }
        child = scope;
    }
    None
}

/// The nodes that bind each name in a class's body, or unbind it.
fn class_bindings(body: Syn<'_>) -> ClassBindings<'_> {
    let mut found = ClassBindings::new();
    let mut add = |node, name: Syn<'_>| {
        let name = name.text().into_owned();
        found.entry(name).or_default().push(node);
    };
    for (node, name) in bindings_in(body) {
        add(node, name);
    }
    let mut waiting = body.children();
    while let Some(node) = waiting.pop() {
        if node.is(py::DELETE_STATEMENT) {
            for target in node.named() {
                let targets = if target.is(py::EXPRESSION_LIST) {
                    target.named()
                } else {
                    vec![target]
                };
                for name in targets.into_iter().flat_map(pattern_names) {
                    add(node, name);
                }
            }
        }
        if !node.one_of(&NESTED_SCOPES) {
            waiting.extend(node.children());
        }
    }
    found
}

/// The types of the others, and `name` with the type `found`.
fn with(types: &Types, name: &str, found: &str) -> Types {
    let mut seen = types.clone();
    seen.insert(name.to_owned(), found.to_owned());
    seen
}

impl<'f> Body<'f, '_> {
    /// What the call `node`, read as `name`, leads to.
    pub fn reached(&self, node: Syn<'f>, name: &str, told: Option<&Told>) -> Reached {
        self.resolver.is(Verdict::Exact);
        let call = Called {
            node,
            name,
            binders: self.binders(node),
            told,
        };
        let types = self.types_at(&call);
        if let Some(found) = self.on_typed_receiver(&call, &types) {
            return found;
        }
        let types = self.with_generic(&call, types);
        if let Some(found) = self.by_flow(&call, &types) {
            return found;
        }
        if let Some(views) = self.union_views(&call, &types) {
            return self.by_views(&call, &views, false);
        }
        if let Some(found) = self.by_open_import(&call) {
            return found;
        }
        self.by_types(&call, &types)
    }

    /// A name where it stands, for the rules that resolve it.
    pub(super) fn site<'s>(
        &'s self,
        name: &'s str,
        types: &'s Types,
        point: Option<usize>,
    ) -> Site<'s> {
        Site {
            name,
            module_qn: self.module_qn,
            types,
            class: self.class,
            caller: self.name,
            point,
            constructs: false,
            receiver: Receiver::Other,
        }
    }

    /// `resolve_function_call`.
    pub fn resolved(&self, name: &str, types: &Types, point: Option<usize>) -> Option<Hit<'f>> {
        self.resolver.resolve(&self.site(name, types, point), false)
    }

    /// What `name` means to the imports where the call stands.
    fn asked(&self, name: &str, call: &Called<'f, '_>) -> Asked {
        Asked {
            module_qn: self.module_qn.to_owned(),
            name: name.to_owned(),
            caller: self.name.map(str::to_owned),
            point: Some(call.node.start()),
            is_local: self.binds(name),
        }
    }

    /// A definition of the registry with the last verdict.
    fn callee(&self, hit: Hit<'f>) -> Callee {
        Callee {
            label: hit.label.to_owned(),
            qualified_name: hit.qualified_name,
            verdict: self.resolver.verdict(),
        }
    }

    // The types of the receiver.

    /// `_call_var_types_for_node`: the types of the variables as the call sees
    /// them.
    fn types_at(&self, call: &Called<'f, '_>) -> Cow<'_, Types> {
        let (receiver, member) = head_and_rest(call.name);
        let mut types = Cow::Borrowed(self.types);
        if member.is_some() && !call.binders.is_empty() {
            let infer = self.resolver.infer;
            let inside = infer.types_inside(&call.binders, call.name, &types, self.module_qn);
            if let Some(inside) = inside.ok().flatten() {
                types = Cow::Owned(inside);
            }
        }
        if !types.is_empty() && self.is_still_own(call, receiver, member) {
            types.to_mut().remove(receiver);
        }
        types
    }

    /// Whether the call's receiver is `self` or `cls`, which the caller gives
    /// another value only after the call.
    fn is_still_own(&self, call: &Called<'f, '_>, receiver: &str, member: Option<&str>) -> bool {
        let is_member = member.is_some_and(|member| !member.is_empty());
        if !is_member || !RECEIVERS.contains(&receiver) || !self.types.contains_key(receiver) {
            return false;
        }
        if receiver_rebinding(call.node, receiver).sometimes {
            return false;
        }
        let caller = self.resolver.entered(self.name);
        let is_rebound = caller.is_some_and(|caller| caller.rebinds(receiver));
        is_rebound || receiver_annotation(call.node, receiver).is_none()
    }

    /// `_python_receiver_class`: the class of `receiver` where the call
    /// stands, None in it for a type that is no class of the project; None
    /// where nothing there gives it one.
    fn receiver_class(
        &self,
        call: &Called<'f, '_>,
        receiver: Syn<'f>,
        types: &Types,
    ) -> Option<Option<String>> {
        let imports = self.resolver.callees.imports;
        let written = self.type_at(call.node, receiver, types, &call.binders);
        if let Some(written) = written.filter(|written| !written.is_empty()) {
            return Some(if self.resolver.view().is_class(&written) {
                Some(written)
            } else {
                imports.class_at(&self.asked(&written, call))
            });
        }
        if !receiver.is(py::CALL) {
            return None;
        }
        let import_at = |name: &str| imports.import_at(&self.asked(name, call));
        let infer = self.resolver.infer;
        let made = infer.imported_call_type(receiver, self.module_qn, types, import_at);
        made.ok().flatten().map(Some)
    }

    /// `_ingest_python_typed_receiver`: a member of a receiver that a test, a
    /// cast, an item or an imported call gives its type there.
    fn on_typed_receiver(&self, call: &Called<'f, '_>, types: &Types) -> Option<Reached> {
        let function = call.node.field(py::FIELD_FUNCTION);
        let function = function.filter(|function| function.is(py::ATTRIBUTE))?;
        let receiver = function.field(py::FIELD_OBJECT);
        let receiver = receiver.filter(|receiver| receiver.one_of(&TYPED_RECEIVERS))?;
        let owner = self.receiver_class(call, receiver, types)?;
        if call.told.is_some() {
            return None;
        }
        let method = call.member().map_or(call.name, |(_, method)| method);
        let found = owner
            .as_deref()
            .and_then(|owner| self.resolver.instance_method(owner, method));
        if let Some(found) = found {
            self.resolver.is(Verdict::Exact);
            return Some(Reached {
                callees: vec![self.callee(found)],
                ..Reached::default()
            });
        }
        let missed = owner.filter(|_| call.member().is_some());
        Some(Reached {
            missed: missed.map(|owner| Missed {
                receivers: vec![Some(owner)],
                is_incomplete: false,
            }),
            ..Reached::default()
        })
    }

    /// `_generic_call_types`: with the class of the generic's instance that
    /// the receiver holds.
    fn with_generic<'s>(
        &'s self,
        call: &Called<'f, '_>,
        mut types: Cow<'s, Types>,
    ) -> Cow<'s, Types> {
        let (base, member) = head_and_rest(call.name);
        if member.is_none() {
            return types;
        }
        let generics = self
            .generics
            .get_or_init(|| self.written().in_caller(self.node));
        if let Some(instance) = generics.receiver(base, call.node.start()) {
            let class = instance.class.clone();
            types.to_mut().insert(base.to_owned(), class);
        }
        types
    }

    fn written(&self) -> Written<'f, '_, '_> {
        Written {
            resolver: self.resolver,
            module_qn: self.module_qn,
        }
    }

    // What the caller's own variables hold.

    pub(super) fn writes(&self, name: &str) -> usize {
        if let Some(known) = self.assigned.borrow().get(name) {
            return *known;
        }
        let source = &self.node.file.source[self.node.node.byte_range()];
        let count = writes_of(source, name.as_bytes());
        self.assigned.borrow_mut().insert(name.to_owned(), count);
        count
    }

    /// `_flow_may_decide`: whether following the caller's assignments can say
    /// more of `base` than its type in the whole caller does.
    pub(super) fn may_follow(&self, base: &str, is_receiver: bool, types: &Types) -> bool {
        if is_receiver {
            let least = if self.parameters.contains(base) { 1 } else { 2 };
            return types.contains_key(base) && self.writes(base) >= least;
        }
        (self.node.is(py::MODULE) || self.binds(base)) && self.writes(base) >= 1
    }

    /// `_ingest_python_flow_call`, where the values that reach the call
    /// decide (`_python_flow_targets`).
    fn by_flow(&self, call: &Called<'f, '_>, types: &Types) -> Option<Reached> {
        let (base, member) = head_and_rest(call.name);
        if !self.may_follow(base, member.is_some(), types) {
            return None;
        }
        let flow = self.flow();
        let bindings = flow.at(call.node).filter(|held| !held.is_empty())?;
        if !call_base(call.node).is_some_and(|called| called.spells(base)) {
            return None;
        }
        if member.is_none() {
            let callees = self.held_callees(&bindings, &mut HashSet::new())?;
            return (!callees.is_empty()).then(|| Reached {
                callees,
                ..Reached::default()
            });
        }
        if !flow.rebinds(base) && !self.parameters.contains(base) {
            return None;
        }
        let (views, is_incomplete) = self.held_views(&bindings, base, types);
        (!views.is_empty()).then(|| self.by_views(call, &views, is_incomplete))
    }

    /// `_flow_callees`: the definitions that the variable's bindings hold;
    /// None where one of them holds something else.
    pub(super) fn held_callees(
        &self,
        bindings: &[Binding<'f>],
        seen: &mut HashSet<Option<usize>>,
    ) -> Option<Vec<Callee>> {
        let mut callees: Vec<Callee> = Vec::new();
        for binding in bindings {
            if !seen.insert(binding.site) {
                continue;
            }
            for found in self.held_by_binding(binding, seen)? {
                let is_same = |known: &Callee| {
                    known.qualified_name == found.qualified_name && known.label == found.label
                };
                if !callees.iter().any(is_same) {
                    callees.push(found);
                }
            }
        }
        Some(callees)
    }

    /// `_flow_binding_callees`.
    fn held_by_binding(
        &self,
        binding: &Binding<'f>,
        seen: &mut HashSet<Option<usize>>,
    ) -> Option<Vec<Callee>> {
        if let (Kind::Definition, Some(definition)) = (binding.kind, binding.definition) {
            let name = joined(self.name.unwrap_or_default(), &definition.name()?);
            let found = self.resolver.classes().hit(name)?;
            return Some(vec![Callee {
                label: found.label.to_owned(),
                qualified_name: found.qualified_name,
                verdict: Verdict::Exact,
            }]);
        }
        let value = binding.value.filter(|_| binding.kind == Kind::Assign)?;
        if value.is(py::IDENTIFIER) {
            if let Some(before) = self.flow().name_at(value) {
                let is_entry = |binding: &Binding<'f>| binding.kind == Kind::Entry;
                if before.iter().any(is_entry) {
                    return None;
                }
                return self.held_callees(&before, seen);
            }
        }
        self.named_by(value).map(|found| vec![found])
    }

    /// `_flow_value_callee`: the definition that a name or an attribute means
    /// where it is assigned.
    fn named_by(&self, value: Syn<'f>) -> Option<Callee> {
        let untyped = Types::new();
        let types = match value.kind() {
            py::IDENTIFIER => &untyped,
            py::ATTRIBUTE => self.types,
            _ => return None,
        };
        let text = value.text();
        let found = self.resolved(&text, types, Some(value.start()))?;
        let is_callable = CALLABLE.iter().any(|label| found.is(*label));
        is_callable.then(|| self.callee(found))
    }

    /// `_flow_call_views`: the types with each of those that the variable has
    /// at the call, and whether it may have others; none where the types say
    /// it already.
    fn held_views(
        &self,
        bindings: &[Binding<'f>],
        name: &str,
        types: &Types,
    ) -> (Vec<Types>, bool) {
        let interpreter = self.resolver.view().interpreter;
        let add = |found: &mut Vec<String>, spelled: &str| {
            for member in union_members(spelled, interpreter) {
                if !found.contains(&member) {
                    found.push(member);
                }
            }
        };
        let held = types.get(name);
        let mut others = types.clone();
        others.remove(name);
        let mut found: Vec<String> = Vec::new();
        let mut is_incomplete = false;
        for binding in bindings {
            match self.binding_type(binding, name, &others) {
                Some(bound) => add(&mut found, &bound),
                None => is_incomplete = true,
            }
        }
        if found.is_empty() {
            return (Vec::new(), false);
        }
        if let Some(held) = held.filter(|_| is_incomplete) {
            add(&mut found, held);
        }
        if !is_incomplete && found.len() == 1 && held == found.first() {
            return (Vec::new(), false);
        }
        let views = found.iter().map(|found| with(&others, name, found));
        (views.collect(), is_incomplete)
    }

    /// `_python_union_receiver_views`: the types with each member of the union
    /// that the receiver has for its type.
    fn union_views(&self, call: &Called<'f, '_>, types: &Types) -> Option<Vec<Types>> {
        let (head, rest) = head_and_rest(call.name);
        let attribute = rest.and_then(|rest| {
            let (name, _) = rest.split_once(DOT)?;
            let attribute = joined(head, name);
            (head == RECEIVERS[0] && types.contains_key(&attribute)).then_some(attribute)
        });
        rest?;
        let key = attribute.as_deref().unwrap_or(head);
        let held = types.get(key).filter(|held| !held.is_empty())?;
        let members = union_members(held, self.resolver.view().interpreter);
        let is_union = members.len() > 1 || members.first().is_some_and(|only| only != held);
        is_union.then(|| members.iter().map(|one| with(types, key, one)).collect())
    }

    /// `_ingest_python_multi_view_call`: what the call reaches by each of the
    /// views.
    fn by_views(&self, call: &Called<'f, '_>, views: &[Types], is_incomplete: bool) -> Reached {
        let mut callees: Vec<Callee> = Vec::new();
        let mut missing = Vec::new();
        for types in views {
            let Some(found) = self.callee_by(call, types) else {
                missing.push(types);
                continue;
            };
            let found = self.callee(found);
            let known = callees.iter_mut().find(|known| {
                known.qualified_name == found.qualified_name && known.label == found.label
            });
            match known {
                Some(known) if found.verdict == Verdict::Exact => known.verdict = Verdict::Exact,
                Some(_) => {}
                None => callees.push(found),
            }
        }
        let is_one_of_several = is_incomplete || callees.len() > 1 || !missing.is_empty();
        let missed = (!missing.is_empty()).then(|| {
            let is_incomplete = is_incomplete || !callees.is_empty();
            self.missed(call, missing, is_incomplete)
        });
        for callee in &mut callees {
            if is_one_of_several && callee.verdict == Verdict::Exact {
                callee.verdict = Verdict::Overload;
            }
        }
        Reached {
            callees,
            missed: missed.flatten(),
            factory: None,
        }
    }

    /// `_record_field_call`.
    fn missed<'t>(
        &self,
        call: &Called<'f, '_>,
        views: impl IntoIterator<Item = &'t Types>,
        is_incomplete: bool,
    ) -> Option<Missed> {
        let (receiver, _) = call.member()?;
        let views = views.into_iter();
        let receivers = views.map(|types| types.get(receiver).cloned()).collect();
        Some(Missed {
            receivers,
            is_incomplete,
        })
    }

    // What the call's name leads to.

    /// `_ingest_python_ambiguous_import_call`: each definition that the
    /// imports of a bare name can bring.
    fn by_open_import(&self, call: &Called<'f, '_>) -> Option<Reached> {
        if call.name.contains(DOT) || call.told.is_some() {
            return None;
        }
        let none = Types::new();
        let point = Some(call.node.start());
        let is_defined = || {
            let site = Site {
                receiver: Receiver::Nobody,
                ..self.site(call.name, &none, point)
            };
            let around = self.resolver.in_scopes_around(&site);
            around.is_some()
        };
        if is_defined() {
            return None;
        }
        let imports = self.resolver.callees.imports;
        let possible = imports.possible(&self.asked(call.name, call))?;
        let classes = self.resolver.classes();
        let hits = possible.into_iter().filter_map(|name| classes.hit(name));
        let callees: Vec<Callee> = hits
            .map(|hit| Callee {
                label: hit.label.to_owned(),
                qualified_name: hit.qualified_name,
                verdict: Verdict::Guess,
            })
            .collect();
        (!callees.is_empty()).then(|| Reached {
            callees,
            ..Reached::default()
        })
    }

    /// `_ingest_call_with_types`.
    fn by_types(&self, call: &Called<'f, '_>, types: &Types) -> Reached {
        let mut factory = None;
        let mut found = self.callee_by(call, types);
        if found.is_none() && !call.name.contains(DOT) {
            // What the caller's own variable of that name was given.
            let alias = self.alias(call.name);
            found = alias.and_then(|alias| self.resolved(alias, self.types, None));
            if found.is_none() {
                factory = self.factory(call.name).cloned();
            }
        }
        let found = self.on_element(call, types, found);
        let found = self.on_generic_result(call, found);
        Reached {
            missed: if found.is_none() {
                self.missed(call, [types], false)
            } else {
                None
            },
            callees: found.map(|found| self.callee(found)).into_iter().collect(),
            factory,
        }
    }

    /// `_resolve_python_callee`.
    fn callee_by(&self, call: &Called<'f, '_>, types: &Types) -> Option<Hit<'f>> {
        let classes = self.resolver.classes();
        if let Some(class) = self.receiver_as_class(call.node, call.name) {
            self.resolver.is(Verdict::Exact);
            return Some(Hit {
                label: Label::Class.name(),
                qualified_name: class.to_owned(),
            });
        }
        match call.told {
            Some(Told::Outside) => return None,
            Some(Told::Definition(name)) => return classes.hit(name.clone()),
            None => {}
        }
        if let Some(method) = self.method_of_body(call) {
            self.resolver.is(Verdict::Exact);
            return Some(method);
        }
        if let Some(found) = self.on_enum_member(call) {
            return found;
        }
        self.resolved(call.name, types, Some(call.node.start()))
    }

    /// `_python_class_receiver`: the class that `cls()` makes an instance of.
    pub(super) fn receiver_as_class(&self, call: Syn<'f>, name: &str) -> Option<&str> {
        let class = self.class?;
        let caller = self.resolver.entered(self.name)?;
        let receiver = caller.receiver_at(call.start());
        if receiver != Some(name) || !receiver_is_the_class(self.node) {
            return None;
        }
        let is_rebound = caller.rebinds(name);
        if is_rebound || !RECEIVERS.contains(&name) {
            let flow = self.flow();
            let is_held = || flow.at(call).is_some_and(|held| !held.is_empty());
            if is_rebound && !flow.tracks(name) || is_held() {
                return None;
            }
        }
        Some(class)
    }

    /// `class_method_at`: the method that the class's body around the call has
    /// defined by then.
    fn method_of_body(&self, call: &Called<'f, '_>) -> Option<Hit<'f>> {
        let function = call.node.field(py::FIELD_FUNCTION)?;
        let body = function.is(py::IDENTIFIER).then_some(call.node);
        let body = body.and_then(running_class_body)?;
        let known = self.bound.borrow().get(&body.id()).cloned();
        let bound = known.unwrap_or_else(|| {
            let bound = Rc::new(class_bindings(body));
            self.bound.borrow_mut().insert(body.id(), Rc::clone(&bound));
            bound
        });
        let before = bound.get(call.name).into_iter().flatten();
        let before = before.filter(|node| node.end() <= call.node.start());
        let last = before.copied().reduce(
            |last, node| {
                if node.end() > last.end() {
                    node
                } else {
                    last
                }
            },
        );
        let method = last.filter(|last| last.is(py::FUNCTION_DEFINITION))?;
        let around = method.parent();
        let around = around.and_then(|around| {
            if around.is(py::DECORATED_DEFINITION) {
                around.parent()
            } else {
                Some(around)
            }
        });
        let names = self.resolver.names();
        let is_direct = around == Some(body);
        let name = is_direct.then(|| names.defined_at(self.module_qn, method))?;
        self.resolver.classes().hit(name?.to_owned())
    }

    /// `_resolve_python_enum_callee`: a method of a member of an enum; an enum
    /// that lacks the member has no such method.
    fn on_enum_member(&self, call: &Called<'f, '_>) -> Option<Option<Hit<'f>>> {
        let function = call.node.field(py::FIELD_FUNCTION);
        let function = function.filter(|function| function.is(py::ATTRIBUTE))?;
        let receiver = function.field(py::FIELD_OBJECT)?;
        let (class, is_member) = self.resolver.infer.enum_member(receiver, self.module_qn)?;
        let name = function.field_text(py::FIELD_ATTRIBUTE);
        Some(name.and_then(|name| {
            if is_member {
                return self.resolver.classes().method(&class, &name);
            }
            let nested = receiver.is(py::ATTRIBUTE);
            let nested = nested.then(|| receiver.field_text(py::FIELD_ATTRIBUTE));
            self.in_nested_class(&class, &nested.flatten()?, &name)
        }))
    }

    /// `_resolve_python_enum_nested_class`.
    fn in_nested_class(&self, class_qn: &str, nested: &str, name: &str) -> Option<Hit<'f>> {
        let classes = self.resolver.classes();
        let view = self.resolver.view();
        for owner in classes.order(class_qn).iter() {
            let found = joined(owner, nested);
            if view.contains(&found) {
                let is_class = view.is_class(&found);
                return is_class.then(|| classes.method(&found, name)).flatten();
            }
            if view.binds_non_method(owner, nested) || classes.alias(owner, nested).is_some() {
                return None;
            }
        }
        None
    }

    /// `_element_callee`: `children[0].render()` calls the element's method,
    /// not one of whatever holds the children.
    fn on_element(
        &self,
        call: &Called<'f, '_>,
        types: &Types,
        found: Option<Hit<'f>>,
    ) -> Option<Hit<'f>> {
        if !call.name.contains(OPEN_BRACKET) || call.told.is_some() {
            return found;
        }
        let Some(selection) = Selection::of(call.node) else {
            return found;
        };
        // Where the bindings of the container disagree, its declared type is no
        // answer.
        let is_replaced = self.is_replaced(&selection.container, &call.binders);
        let element = (!is_replaced).then(|| self.element_of(&selection, call, types));
        if let Some(element) = element.flatten() {
            return self.exactly(&self.element_owner(&element), &selection.member);
        }
        found.filter(|_| !self.resolver.verdict().is_guess())
    }

    /// `Elements.element`.
    fn element_of(
        &self,
        selection: &Selection,
        call: &Called<'f, '_>,
        types: &Types,
    ) -> Option<String> {
        let interpreter = self.resolver.view().interpreter;
        let scope = || Scope::new(self.node, interpreter);
        let scope = self.scope.get_or_init(scope);
        scope.element(selection, call.node.start(), types, |name| {
            let written = self.resolver.attribute_type(self.class?, name);
            written.map(str::to_owned)
        })
    }

    /// `_element_owner`: the class an element's type names.
    fn element_owner(&self, name: &str) -> String {
        let around = self.class.map_or(self.module_qn, |class| {
            class.rsplit_once(DOT).map_or("", |(around, _)| around)
        });
        let view = self.resolver.view();
        let is_type = |found: &String| {
            [Label::Class, Label::Interface]
                .iter()
                .any(|label| view.is(found, *label))
        };
        let near = [around, self.module_qn].map(|scope| joined(scope, name));
        near.into_iter().find(is_type).unwrap_or_else(|| {
            let found = self.resolver.class_of_type(name, self.module_qn);
            found.unwrap_or_else(|| name.to_owned())
        })
    }

    /// `_generic_result_callee`: `b.get().render()` on a `Box[Widget]` calls
    /// `Widget.render`, whatever a guess says.
    fn on_generic_result(&self, call: &Called<'f, '_>, found: Option<Hit<'f>>) -> Option<Hit<'f>> {
        if found.is_some() && !self.resolver.verdict().is_guess() {
            return found;
        }
        let result = self.generics.get().zip(call.member());
        let result = result.and_then(|(generics, (receiver, member))| {
            let class = generics.result(receiver, call.node.start())?;
            Some((class, member))
        });
        match result.filter(|_| call.told.is_none()) {
            Some((class, member)) => self.exactly(class, member),
            None => found,
        }
    }

    /// `_exact_member`: the method a class known for certain declares.
    fn exactly(&self, class: &str, member: &str) -> Option<Hit<'f>> {
        let found = (!class.is_empty()).then(|| joined(class, member))?;
        let found = self.resolver.classes().hit(found);
        let found = found.filter(|found| found.is(Label::Method))?;
        self.resolver.is(Verdict::Exact);
        Some(found)
    }

    /// The name a call is resolved by (`_read_call_name`): what it calls as it
    /// is written, and a generic class without its arguments.
    pub fn name_of(&self, call: Syn<'f>) -> Option<String> {
        let function = call.field(py::FIELD_FUNCTION)?;
        if function.one_of(&[py::IDENTIFIER, py::ATTRIBUTE]) {
            return Some(function.text().into_owned()).filter(|name| !name.is_empty());
        }
        let base = function.is(py::SUBSCRIPT);
        let base = base.then(|| function.field(py::FIELD_VALUE)).flatten()?;
        let is_generic = self.written().instance(&function.text(), &HashSet::new());
        is_generic.map(|_| base.text().into_owned())
    }
}
