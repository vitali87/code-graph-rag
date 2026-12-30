//! What a file's callers record for the callable flow
//! (`engine::callable_flow`): the parameters each has and where it calls
//! them, the functions it returns, and what its calls hand over
//! (`_record_caller_flow_params`, `_collect_callable_flow`,
//! `_ingest_callable_param_calls` and `_record_factory_call` in
//! `call_processor.py`). A name handed on is followed to the parameter it is,
//! of the function around it that declares it, unless something nearer hides
//! it or it is written again.

use std::cell::RefCell;
use std::collections::{HashMap, HashSet};
use std::rc::Rc;
use std::sync::Arc;

use tree_sitter::Node;

use super::edges::{certainty, span_properties, Properties, Writing};
use super::locals::FileScopes;
use super::names::{Name, NameSet};
use super::nodes::{enclosing_value, inner_children, name_of, CALLABLES, FIELDS};
use super::passed::{is_accessor, unbound, uncast, NAMES};
use super::resolver::Verdict;
use super::scopes::bound_by_callable;
use super::types::member_of;
use super::view::View;
use super::writes::{declared_by, own_writes};
use crate::engine::callable_flow::{
    Definitions, FactoryCall, FileFlow, FlowArg, FlowSource, Invocation, Passed, SiteProperties,
};
use crate::engine::go::calls::walk::{CALLS, INSTANTIATES, KEY_VIA_PARAM, MODULE};
use crate::engine::go::calls::{Property, Row};
use crate::engine::go::extract::named_children;
use crate::engine::js_ts::callables::{parameter_invocations, parameter_names};
use crate::engine::js_ts::extract::{kind_in, same};
use crate::engine::js_ts::syntax as sx;
use crate::engine::merge::Label;

/// One file's records.
pub type JsTsFlow = FileFlow<Verdict>;

/// The records of a project's files by their paths, in the order the files
/// were first walked (`_callable_flow`). A sync walks the files it re-parses
/// alone, while a function one of them calls may come from a file it does
/// not: an updater that lives on keeps what that file's last walk read.
#[derive(Debug, Clone, Default)]
pub struct Flows {
    by_path: Vec<(String, Arc<JsTsFlow>)>,
}

impl Flows {
    /// These records with those of the files just walked in place of their
    /// old ones, less those of files that are gone.
    pub fn with(
        &self,
        walked: impl IntoIterator<Item = (String, Arc<JsTsFlow>)>,
        is_held: impl Fn(&str) -> bool,
    ) -> Flows {
        let mut by_path: Vec<_> = self.by_path.clone();
        by_path.retain(|(path, _)| is_held(path));
        let mut places: HashMap<String, usize> = by_path
            .iter()
            .enumerate()
            .map(|(place, (path, _))| (path.clone(), place))
            .collect();
        for (path, flow) in walked {
            match places.get(&path) {
                Some(&place) => by_path[place].1 = flow,
                None => {
                    places.insert(path.clone(), by_path.len());
                    by_path.push((path, flow));
                }
            }
        }
        Flows { by_path }
    }

    pub fn files(&self) -> Vec<&JsTsFlow> {
        self.by_path.iter().map(|(_, flow)| flow.as_ref()).collect()
    }
}

/// What a function that is handed on is registered as
/// (`_CALLABLE_NODE_LABELS`): a class is run by constructing it.
const HANDED_ON: [Label; 3] = [Label::Function, Label::Method, Label::Class];
/// What binds names of its own between a use and the function around it
/// (`_JS_TS_LOOP_AND_CATCH_NODES`).
const LOOPS_AND_CATCHES: [&str; 3] = [sx::FOR_STATEMENT, sx::FOR_IN_STATEMENT, sx::CATCH_CLAUSE];

/// A file's records as its callers add to them.
pub struct Following<'w, 'c, 't> {
    scopes: &'w FileScopes<'c, 't>,
    /// The names a function, a loop or a `catch` hands the code in it, by its
    /// node.
    given: RefCell<HashMap<usize, Rc<NameSet>>>,
    /// The names written in a function, or in one within it, by its node
    /// (`capture_reassigned`).
    written: RefCell<HashMap<usize, Rc<NameSet>>>,
    found: RefCell<JsTsFlow>,
}

/// One caller's part of them.
pub(super) struct CallerFlow<'r, 'c, 't> {
    file: &'r Following<'r, 'c, 't>,
    /// `caller_params`.
    parameters: Vec<String>,
    /// The factory each variable holds the result of, and whether its name
    /// says so for sure (`factory_aliases`); read at the first call no name
    /// resolves.
    factories: Option<HashMap<String, (String, bool)>>,
}

impl<'w, 'c, 't> Following<'w, 'c, 't> {
    pub fn new(scopes: &'w FileScopes<'c, 't>) -> Following<'w, 'c, 't> {
        Following {
            scopes,
            given: RefCell::default(),
            written: RefCell::default(),
            found: RefCell::default(),
        }
    }

    pub fn found(self) -> JsTsFlow {
        self.found.into_inner()
    }

    fn record(&self, add: impl FnOnce(&mut JsTsFlow)) {
        add(&mut self.found.borrow_mut());
    }

    /// `_captured_js_parameter`: the function whose parameter a name is where
    /// it is used, when it still holds what the function was given.
    fn declaring(&self, used: Node<'t>, name: &str) -> Option<String> {
        let file = self.scopes.typer.file;
        let own = self.scopes.names.of(name);
        let mut around = file.parent(used);
        while let Some(node) = around {
            if kind_in(node, &CALLABLES) && self.given_by(node).contains(&own) {
                return self.unchanged(used, name, node);
            }
            if kind_in(node, &LOOPS_AND_CATCHES) && self.given_by(node).contains(&own) {
                return None;
            }
            around = file.parent(node);
        }
        None
    }

    /// The parameters of a function that are a name, or the names that a loop
    /// or a `catch` binds.
    fn given_by(&self, node: Node<'t>) -> Rc<NameSet> {
        if let Some(known) = self.given.borrow().get(&node.id()) {
            return Rc::clone(known);
        }
        let found: NameSet = if kind_in(node, &CALLABLES) {
            parameter_names(node, self.scopes.source())
                .iter()
                .map(|name| self.scopes.names.of(name))
                .collect()
        } else {
            self.bound_inside(node).into_iter().collect()
        };
        let found = Rc::new(found);
        self.given.borrow_mut().insert(node.id(), Rc::clone(&found));
        found
    }

    /// `_captured_js_parameter_owner`: the same of the function that has the
    /// parameter: none where a declaration in it hides the parameter, where
    /// it is written, or where the function has no name to follow it by.
    fn unchanged(&self, used: Node<'t>, name: &str, function: Node<'t>) -> Option<String> {
        let typer = self.scopes.typer;
        let span = function.byte_range();
        let is_hidden = enclosing_value(typer.file, used, name)
            .is_some_and(|declared| span.contains(&declared.start_byte()))
            || bound_by_callable(typer.file, used, name, Some(function));
        if is_hidden {
            return None;
        }
        let owner = &typer
            .landed(function)
            .filter(|landed| landed.is_named)?
            .qualified_name;
        let is_written = self
            .written_in(function)
            .contains(&self.scopes.names.of(name));
        (!is_written).then(|| owner.clone())
    }

    /// `_capture_reassigned_names`: the names a function's code writes that
    /// nothing in it declares, a function within it included. Those within
    /// are read first, so that no code is read once for each function around
    /// it.
    fn written_in(&self, function: Node<'t>) -> Rc<NameSet> {
        let known = |function: Node<'t>| self.written.borrow().get(&function.id()).cloned();
        if let Some(written) = known(function) {
            return written;
        }
        let mut functions = vec![function];
        let mut pending = vec![function];
        while let Some(node) = pending.pop() {
            for child in inner_children(node) {
                if kind_in(child, &CALLABLES) {
                    if known(child).is_some() {
                        continue;
                    }
                    functions.push(child);
                }
                pending.push(child);
            }
        }
        let mut found = Rc::default();
        for function in functions.into_iter().rev() {
            found = Rc::new(self.writes_of(function));
            self.written
                .borrow_mut()
                .insert(function.id(), Rc::clone(&found));
        }
        found
    }

    /// The same of one function, once those within it are known.
    fn writes_of(&self, function: Node<'t>) -> NameSet {
        let mut found = NameSet::new();
        let mut pending = vec![(function, Rc::clone(&self.scopes.nothing))];
        while let Some((node, hidden)) = pending.pop() {
            let is_within = !same(node, function);
            let hidden = if is_within {
                joined(hidden, self.bound_inside(node))
            } else {
                hidden
            };
            if is_within && kind_in(node, &CALLABLES) {
                if let Some(written) = self.written.borrow().get(&node.id()) {
                    found.extend(written.difference(&hidden));
                }
                continue;
            }
            let written = own_writes(node, self.scopes).into_iter();
            found.extend(written.filter(|name| !hidden.contains(name)));
            let inner = inner_children(node).into_iter();
            pending.extend(inner.map(|child| (child, Rc::clone(&hidden))));
        }
        found
    }

    /// `_js_ts_bound_inside`: the names a node binds anew for the code in it.
    /// A `var` belongs to the whole function, however deep its block is.
    fn bound_inside(&self, node: Node<'t>) -> Vec<Name> {
        if !kind_in(node, &CALLABLES) {
            return declared_by(node, self.scopes);
        }
        let mut names = self.scopes.parameter_names(node);
        let mut pending = named_children(node);
        while let Some(inner) = pending.pop() {
            if kind_in(inner, &CALLABLES) {
                continue;
            }
            if inner.kind() == sx::VARIABLE_DECLARATION {
                names.extend(self.scopes.declared(inner, false));
            } else if inner.kind() == sx::FOR_IN_STATEMENT && self.is_of_var(inner) {
                names.extend(self.scopes.loop_names(inner));
            }
            pending.extend(named_children(inner));
        }
        names
    }

    fn is_of_var(&self, for_in: Node<'t>) -> bool {
        for_in
            .child_by_field_name(sx::FIELD_KIND)
            .is_some_and(|kind| kind.kind() == sx::VAR)
    }
}

/// The names of both, the set itself where it holds the others.
fn joined(hidden: Rc<NameSet>, own: Vec<Name>) -> Rc<NameSet> {
    if own.iter().all(|name| hidden.contains(name)) {
        return hidden;
    }
    Rc::new(hidden.iter().copied().chain(own).collect())
}

impl<'r, 'c, 'q, 't> Writing<'r, 'c, 'q, 't> {
    /// Has what the caller hands on recorded in `file`.
    pub fn following(mut self, file: &'r Following<'r, 'c, 't>) -> Writing<'r, 'c, 'q, 't> {
        self.flow = Some(CallerFlow {
            file,
            parameters: Vec::new(),
            factories: None,
        });
        self
    }

    /// `_record_caller_flow_params`: the caller's parameters, where it calls
    /// each, and the functions it returns. A class's field has none of its
    /// own, and writes in its constructor's name.
    pub fn caller_flow(&mut self) {
        let (caller, name) = (self.scene.node, self.scene.qualified_name);
        let Some(flow) = self.flow.as_mut().filter(|_| !kind_in(caller, &FIELDS)) else {
            return;
        };
        let parameters = parameter_names(caller, self.resolver.typer.source());
        flow.parameters.clone_from(&parameters);
        let file = flow.file;
        file.record(|found| found.param_names.push((name.to_owned(), parameters)));
        self.own_invocations(file);
        self.returned(file);
    }

    /// `_record_param_invocations`, for a function known to call a parameter.
    fn own_invocations(&self, file: &Following<'r, 'c, 't>) {
        let (caller, name) = (self.scene.node, self.scene.qualified_name);
        if self.view().callable_params(name).is_empty() {
            return;
        }
        for (parameter, calls) in parameter_invocations(caller, self.resolver.typer.source()) {
            let places = calls.into_iter().map(|call| {
                let mut site = span_properties(call.start_position(), call.end_position());
                site.push((KEY_VIA_PARAM, Property::Text(parameter.clone())));
                Invocation {
                    owner: self.named_around(call),
                    site,
                }
            });
            let places = places.collect();
            file.record(|found| {
                found
                    .invocations
                    .push(((name.to_owned(), parameter.clone()), places));
            });
        }
    }

    /// `_param_invocation_owner`: the nearest function with a name around a
    /// call, below the caller; a callback without one runs as the caller.
    fn named_around(&self, call: Node<'t>) -> Option<String> {
        let typer = self.resolver.typer;
        let mut around = typer.file.parent(call);
        while let Some(node) = around.filter(|node| !same(*node, self.scene.node)) {
            if let Some(landed) = typer.landed(node).filter(|landed| landed.is_named) {
                return Some(landed.qualified_name.clone());
            }
            around = typer.file.parent(node);
        }
        None
    }

    /// `_collect_returned_callables`: the functions the caller's own `return`
    /// statements name.
    fn returned(&mut self, file: &Following<'r, 'c, 't>) {
        let kinds = file.scopes.kinds;
        let source = self.resolver.typer.source();
        let mut pending = named_children(self.scene.node);
        while let Some(node) = pending.pop() {
            if kinds.is_function(node) || kinds.is_class(node) {
                continue;
            }
            if node.kind() != sx::RETURN_STATEMENT {
                pending.extend(named_children(node));
                continue;
            }
            for value in named_children(node).into_iter().map(uncast) {
                let name = Some(value)
                    .filter(|value| value.kind() == sx::IDENTIFIER)
                    .and_then(|value| name_of(value, source));
                let function = name.and_then(|name| self.returned_function(&name, node));
                if self.resolver.typer.is_giving_up() {
                    return;
                }
                let Some(function) = function else {
                    continue;
                };
                let variants = self.view().variants(&function).into_iter();
                let variants = variants.map(|(name, _)| name.to_owned()).collect();
                let producer = self.scene.qualified_name.to_owned();
                file.record(|found| found.returned_callables.push((producer, variants)));
            }
        }
    }

    /// `_record_returned_callable`: the caller's own function of the name, or
    /// what the name resolves to at the `return`.
    fn returned_function(&self, name: &str, statement: Node<'t>) -> Option<String> {
        let own = member_of(self.scene.qualified_name, name);
        if self.view().is_registered(&own) {
            return Some(own);
        }
        let site = self
            .scene
            .site(name, self.scene.types, statement.start_byte());
        self.resolver
            .target(site)
            .filter(|found| self.is_handed_on(found))
    }

    /// Whether a name that was resolved is a function's or a class's, and
    /// no lookup gave up on the way to it.
    fn is_handed_on(&self, found: &str) -> bool {
        !self.resolver.typer.is_giving_up() && HANDED_ON.contains(&self.label(found))
    }

    /// `_flow_argument_target`: the function a name or a member that is
    /// handed on is known to be.
    fn function_named(&self, value: Node<'t>, name: &str) -> Option<String> {
        let site = self.scene.site(name, self.scene.types, value.start_byte());
        let target = self.value_target(value, self.resolver.target(site))?;
        let is_namesake = value.kind() == sx::IDENTIFIER
            && self.resolver.is_guessing()
            && !self.is_bound(value, name);
        let is_function = !is_namesake
            && !is_accessor(self.view().marks_of(&target))
            && self.is_handed_on(&target);
        is_function.then_some(target)
    }

    /// `_collect_callable_flow`: what the call hands to each parameter of
    /// `callee`.
    pub(super) fn hand_over(&mut self, callee: &str) {
        let Some(file) = self.flow.as_ref().map(|flow| flow.file) else {
            return;
        };
        self.keeping_verdict(|writing| {
            let source = writing.resolver.typer.source();
            for (position, argument) in writing.arguments().into_iter().enumerate() {
                let value = unbound(argument, source, uncast);
                let name = Some(value)
                    .filter(|value| kind_in(*value, &NAMES))
                    .and_then(|value| name_of(value, source));
                let handed = name.and_then(|name| writing.handed(file, value, name));
                if let Some(handed) = handed {
                    let arg = FlowArg {
                        callee_qn: callee.to_owned(),
                        position,
                        source: handed,
                    };
                    file.record(|found| found.args.push(arg));
                }
                if writing.resolver.typer.is_giving_up() {
                    break;
                }
            }
        });
    }

    fn handed(
        &self,
        file: &Following<'r, 'c, 't>,
        value: Node<'t>,
        name: String,
    ) -> Option<FlowSource> {
        if value.kind() == sx::IDENTIFIER {
            if let Some(function) = file.declaring(value, &name) {
                return Some(FlowSource::Parameter((function, name)));
            }
            // A parameter that no longer holds what was given.
            if self
                .flow
                .as_ref()
                .is_some_and(|flow| flow.parameters.contains(&name))
            {
                return None;
            }
        }
        self.function_named(value, &name).map(FlowSource::Concrete)
    }

    /// `_ingest_callable_param_calls`: the functions the call hands straight
    /// to a parameter that `callee` calls.
    pub(super) fn callbacks(&mut self, label: Label, callee: &str) {
        let Some(file) = self.flow.as_ref().map(|flow| flow.file) else {
            return;
        };
        let invoked = self.view().callable_params(callee);
        if invoked.is_empty() {
            return;
        }
        self.keeping_verdict(|writing| {
            let arguments = writing.arguments();
            for (parameter, position) in invoked {
                let Some(argument) = arguments.get(*position) else {
                    continue;
                };
                for (target, verdict) in writing.referred_by(*argument) {
                    let passed = Passed {
                        source: (label, callee.to_owned()),
                        param_name: parameter.clone(),
                        target,
                        verdict,
                    };
                    file.record(|found| found.passed.push(passed));
                }
            }
        });
    }

    /// `_bare_name_callee`: a call through a variable that holds what a
    /// factory returned, `const run = make(); run(work)`. It runs what the
    /// factory returns, and hands it its arguments. A factory whose name is
    /// a guess counts only where a function is handed over.
    pub(super) fn factory_call(&mut self, name: &str) {
        let Some(file) = self.flow.as_ref().map(|flow| flow.file) else {
            return;
        };
        if self
            .flow
            .as_ref()
            .is_some_and(|flow| flow.factories.is_none())
        {
            let factories = self.factories(file);
            if let Some(flow) = &mut self.flow {
                flow.factories = Some(factories);
            }
        }
        let factories = self.flow.as_ref().and_then(|flow| flow.factories.as_ref());
        let Some((factory, is_known)) = factories.and_then(|held| held.get(name)).cloned() else {
            return;
        };
        let source = self.resolver.typer.source();
        let functions = self.arguments().into_iter().map(|argument| {
            let name = Some(argument)
                .filter(|argument| argument.kind() == sx::IDENTIFIER)
                .and_then(|argument| name_of(argument, source))?;
            self.function_named(argument, &name)
        });
        let positional: Vec<Option<String>> = functions.collect();
        let is_followed = is_known || positional.iter().any(Option::is_some);
        if self.resolver.typer.is_giving_up() || !is_followed {
            return;
        }
        let scope = self.scene.qualified_name;
        let call = FactoryCall {
            scope: (
                self.view().label(scope).map_or(MODULE, Label::name),
                scope.to_owned(),
            ),
            factory_qn: factory,
            positional,
        };
        file.record(|found| found.factory_calls.push(call));
    }

    /// `_build_factory_alias_map`: what each `x = make(..)` of the caller's
    /// own code calls, the last one written of a name.
    fn factories(&self, file: &Following<'r, 'c, 't>) -> HashMap<String, (String, bool)> {
        let kinds = file.scopes.kinds;
        let source = self.resolver.typer.source();
        let mut factories = HashMap::new();
        let mut pending = named_children(self.scene.node);
        while let Some(node) = pending.pop() {
            if kinds.is_function(node) || kinds.is_class(node) {
                continue;
            }
            if node.kind() == sx::VARIABLE_DECLARATOR {
                if let Some((variable, callee)) = called_for(node, source) {
                    let site = self
                        .scene
                        .site(&callee, self.scene.types, node.start_byte());
                    if let Some(factory) = self.resolver.target(site) {
                        let is_known = *self.resolver.verdict.borrow() == Verdict::Exact;
                        factories.entry(variable).or_insert((factory, is_known));
                    }
                    if self.resolver.typer.is_giving_up() {
                        break;
                    }
                }
            }
            pending.extend(named_children(node));
        }
        factories
    }

    /// The call's arguments, a comment among them counted as Python counts
    /// it.
    fn arguments(&self) -> Vec<Node<'t>> {
        self.call
            .child_by_field_name(sx::FIELD_ARGUMENTS)
            .map(named_children)
            .unwrap_or_default()
    }
}

/// `_simple_factory_binding`: the variable a declarator names, and the callee
/// of the call it is set to, as written.
fn called_for(declarator: Node<'_>, source: &[u8]) -> Option<(String, String)> {
    let variable = declarator
        .child_by_field_name(sx::FIELD_NAME)
        .filter(|name| name.kind() == sx::IDENTIFIER)
        .and_then(|name| name_of(name, source))?;
    let callee = declarator
        .child_by_field_name(sx::FIELD_VALUE)
        .map(uncast)
        .filter(|value| value.kind() == sx::CALL_EXPRESSION)?
        .child_by_field_name(sx::FIELD_FUNCTION)?;
    Some((variable, name_of(callee, source)?))
}

/// The run's definitions, and the files whose records are at hand.
pub struct Walked<'v, 'a> {
    view: &'v View<'a>,
    paths: HashSet<&'v str>,
}

impl<'v, 'a> Walked<'v, 'a> {
    pub fn new(view: &'v View<'a>, flows: &'v Flows) -> Walked<'v, 'a> {
        let paths = flows.by_path.iter().map(|(path, _)| path.as_str());
        Walked {
            view,
            paths: paths.collect(),
        }
    }
}

impl Definitions for Walked<'_, '_> {
    type Verdict = Verdict;

    fn label_of(&self, qualified_name: &str) -> Option<Label> {
        self.view.label(qualified_name)
    }

    fn variants_of(&self, qualified_name: &str) -> Vec<String> {
        let variants = self.view.variants(qualified_name).into_iter();
        variants.map(|(name, _)| name.to_owned()).collect()
    }

    fn invoked_parameters(&self, qualified_name: &str) -> &[(String, usize)] {
        self.view.callable_params(qualified_name)
    }

    /// A function of a file that was walked, while none of its callers was
    /// the function, calls its parameter at no place. One of a file that a
    /// sync left alone keeps the edges that file's last walk wrote, at their
    /// places, as with Python, whose registry holds the callable parameters
    /// of the files it parsed alone; one at none would stand beside them.
    fn keeps_unwalked(&self, function: &str) -> bool {
        let file = (self.view.module_of(function)).and_then(|module| self.view.js_ts_file(module));
        file.is_some_and(|(_, path, _)| self.paths.contains(path))
    }

    fn row(
        &self,
        (start_label, start): (&'static str, &str),
        (label, end): (Label, &str),
        site: SiteProperties,
        verdict: Option<&Verdict>,
    ) -> Row {
        let label = self.view.own_label(label, end);
        let mut properties: Properties = site;
        properties.extend(certainty(verdict.unwrap_or(&Verdict::Exact), end));
        Row {
            start: (start_label, start.to_owned()),
            rel_type: if label == Label::Class {
                INSTANTIATES
            } else {
                CALLS
            },
            end: (label.name(), end.to_owned()),
            properties,
        }
    }
}
