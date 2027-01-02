//! What a caller says of the functions that it hands on, and the edges that
//! take every caller of the run (`finalize_callable_param_flow` in
//! `codebase_rag/parsers/call_processor.py`). A function that calls its
//! parameter runs whatever the calls of it hand over, and `self.handler()`
//! whatever the instance was made with, in any file. So each caller notes
//! what its calls give their callees, which functions it returns, where it
//! calls what another function returned and where it calls something that an
//! instance keeps (`Handed`), and `followed` puts them together once every
//! file is read: the first three as in every language (`callable_flow`), the
//! last by what each constructor keeps of its arguments (`constructors`).

use std::cell::RefCell;
use std::collections::{BTreeSet, HashMap, HashSet};

use super::aliases::Factory;
use super::body::{parameters, Body};
use super::classes::{Classes, Hit};
use super::edges::{edge, site_properties, Properties};
use super::flow::Kind;
use super::reached::{Callee, Missed};
use super::references::{arguments, Referred};
use super::text::{joined, DOT};
use super::{Flows, Verdict};
use crate::engine::callable_flow::{
    self, Bindings, Definitions, FactoryCall, FileFlow, FlowArg, FlowSource, Invocation, Passed,
    Place, SiteProperties,
};
use crate::engine::go::calls::walk::{
    CALLS, KEY_COL, KEY_END_COL, KEY_END_LINE, KEY_LINE, KEY_VIA_PARAM, MODULE,
};
use crate::engine::go::calls::{Property, Row};
use crate::engine::merge::registry::last_part;
use crate::engine::merge::Label;
use crate::engine::py::syntax as py;
use crate::engine::py::types::syntax_node::Syn;
use crate::trees::interface::Invoked;

const NAMES: [&str; 2] = [py::IDENTIFIER, py::ATTRIBUTE];
/// What a caller's own returns are not in (`_PY_SCOPE_BOUNDARY_TYPES`).
const DEFINITIONS: [&str; 3] = [
    py::FUNCTION_DEFINITION,
    py::CLASS_DEFINITION,
    py::DECORATED_DEFINITION,
];
/// What a value that is handed on can be (`_CALLABLE_NODE_LABELS`), and what
/// of it returns something else (`_FLOW_PRODUCER_LABELS`).
const CALLABLE: [Label; 3] = [Label::Function, Label::Method, Label::Class];
const PRODUCERS: [Label; 2] = [Label::Function, Label::Method];
/// What the language's own functions are named under (`cs.BUILTIN_PREFIX`).
const BUILTINS: &str = "builtin.";

/// A call of something that an instance keeps (`_FieldInvocation`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct AttributeCall {
    pub caller: (&'static str, String),
    pub attribute: String,
    /// The class of the instance by each type that it may have; None where
    /// nothing says it.
    pub receivers: Vec<Option<String>>,
    /// Whether the call may run something else too.
    pub is_incomplete: bool,
    pub site: Properties,
}

/// What the callers of one file say (`_FileCallableFlow`).
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct Handed {
    pub flow: FileFlow<Verdict>,
    pub attribute_calls: Vec<AttributeCall>,
}

/// What the next run asks of a file that it does not read again.
#[derive(Debug, Default)]
pub struct Asked {
    /// The members that its callers call and no class of their receiver
    /// defines (`_field_call_names`).
    pub missed: BTreeSet<String>,
    /// The classes they make with a function, and where each gives it, a
    /// function that is a guess among them (`raw_field_sites_for`).
    pub made_with: Vec<(String, Place)>,
}

/// Where a caller's part of both goes, and the caller's label.
pub struct Recorder<'r> {
    pub label: &'static str,
    pub found: &'r RefCell<Handed>,
    pub asked: &'r RefCell<Asked>,
}

fn is_one_of(hit: &Hit<'_>, labels: &[Label]) -> bool {
    labels.iter().any(|label| hit.is(*label))
}

/// Where a function calls its parameter `name`.
fn invocation([line, column, end_line, end_column]: [usize; 4], name: &str) -> Invocation {
    Invocation {
        owner: None,
        site: vec![
            (KEY_LINE, Property::Number(line)),
            (KEY_COL, Property::Number(column)),
            (KEY_END_LINE, Property::Number(end_line)),
            (KEY_END_COL, Property::Number(end_column)),
            (KEY_VIA_PARAM, Property::Text(name.to_owned())),
        ],
    }
}

impl<'f> Body<'f, '_> {
    /// Add to what the file's callers say, where this one is asked.
    fn note(&self, add: impl FnOnce(&mut Handed, &'static str)) {
        if let Some(recorder) = &self.recorder {
            add(&mut recorder.found.borrow_mut(), recorder.label);
        }
    }

    fn caller_name(&self) -> String {
        self.name.unwrap_or_default().to_owned()
    }

    /// `_record_caller_flow_params`: the caller's parameters, where it calls
    /// one of them (`invoked`), and which functions it returns.
    pub fn note_caller(&self, invoked: &[Invoked]) {
        let (callables, calls) = self.returned();
        let caller = self.caller_name();
        self.note(|found, _| {
            let flow = &mut found.flow;
            flow.param_names
                .push((caller.clone(), parameters(self.node)));
            for Invoked { name, sites, .. } in invoked {
                let sites = sites.iter().map(|site| invocation(*site, name));
                let slot = (caller.clone(), name.clone());
                flow.invocations.push((slot, sites.collect()));
            }
            if !callables.is_empty() {
                flow.returned_callables.push((caller.clone(), callables));
            }
            if !calls.is_empty() {
                flow.returned_calls.push((caller, calls));
            }
        });
    }

    /// `_collect_returned_callables`: the functions that the caller's own
    /// `return` statements give back, and those whose result they do.
    fn returned(&self) -> (Vec<String>, Vec<String>) {
        let (mut callables, mut calls) = (Vec::new(), Vec::new());
        let mut pending = self.node.named();
        while let Some(node) = pending.pop() {
            if node.one_of(&DEFINITIONS) {
                continue;
            }
            if !node.is(py::RETURN_STATEMENT) {
                pending.extend(node.named());
                continue;
            }
            let point = node.start();
            for value in node.named() {
                if value.one_of(&NAMES) {
                    callables.extend(self.returned_as(&value.text(), point));
                } else if value.is(py::CALL) {
                    let called = value.field(py::FIELD_FUNCTION);
                    let called = called.filter(|called| called.one_of(&NAMES));
                    calls.extend(called.and_then(|called| self.producer(&called.text(), point)));
                }
            }
        }
        (callables, calls)
    }

    /// `_record_returned_callable`: what a `return` at `point` gives back with
    /// `name`, each definition of it: whichever branch ran made the one.
    fn returned_as(&self, name: &str, point: usize) -> Vec<String> {
        if name.is_empty() {
            return Vec::new();
        }
        let classes = self.resolver.classes();
        let own = joined(self.name.unwrap_or_default(), name);
        if classes.label(&own).is_some() {
            return classes.variants(&own);
        }
        let found = self.resolved(name, self.types, Some(point));
        let found = found.filter(|found| is_one_of(found, &CALLABLE) && self.is_value(name, found));
        found.map_or_else(Vec::new, |found| classes.variants(&found.qualified_name))
    }

    /// The function that `name` surely means at `point`.
    fn producer(&self, name: &str, point: usize) -> Option<String> {
        if name.is_empty() {
            return None;
        }
        let found = self.resolved(name, self.types, Some(point))?;
        let is_sure = self.resolver.verdict() == Verdict::Exact;
        (is_sure && is_one_of(&found, &PRODUCERS)).then_some(found.qualified_name)
    }

    /// `_collect_callable_flow`: what the call `node` hands to `callee`.
    pub fn note_arguments(&self, node: Syn<'f>, callee: &str) {
        let Some(recorder) = &self.recorder else {
            return;
        };
        if callee.starts_with(BUILTINS) {
            return;
        }
        let callee = self.defined(callee);
        let label = self.resolver.classes().label(&callee);
        let is_made = label == Some(Label::Class.name());
        let (by_position, by_name) = arguments(node);
        let by_position = by_position.into_iter().enumerate();
        let by_position = by_position.map(|(at, value)| (Place::Position(at), value));
        let by_name = by_name.into_iter();
        let by_name = by_name.map(|(name, value)| (Place::Name(name), value));
        for (place, value) in by_position.chain(by_name) {
            let (sources, is_guess) = self.handed(value);
            if is_made && (is_guess || !sources.is_empty()) {
                let made_with = (callee.clone(), place.clone());
                recorder.asked.borrow_mut().made_with.push(made_with);
            }
            let args = sources.into_iter().map(|source| FlowArg {
                callee_qn: callee.clone(),
                place: place.clone(),
                source,
            });
            self.note(|found, _| found.flow.args.extend(args));
        }
    }

    /// `_defined_qn`: the first definition of the name.
    fn defined(&self, name: &str) -> String {
        let mut definitions = self.resolver.classes().variants(name);
        definitions.swap_remove(0)
    }

    /// The functions that the argument `value` is, or the caller's parameter
    /// that it was given in; and whether it may be a function that its name
    /// does not surely mean.
    fn handed(&self, value: Syn<'f>) -> (Vec<FlowSource>, bool) {
        if value.is(py::IDENTIFIER) {
            let name = value.text();
            if let Some(held) = self.held_surely(value, &name) {
                return (held, false);
            }
            if self.parameters.contains(&*name) {
                return (self.held_by_parameter(value, &name), false);
            }
        }
        // What the callee calls is as sure as that: a name that is a guess
        // hands nothing over.
        let found = self.named_value(value, self.types);
        match found.filter(|found| is_one_of(found, &CALLABLE)) {
            Some(found) if self.resolver.verdict() == Verdict::Exact => {
                (vec![FlowSource::Concrete(found.qualified_name)], false)
            }
            found => (Vec::new(), found.is_some()),
        }
    }

    /// `_flow_passed_callables`: the functions that the variable `value` holds
    /// where it is handed over, if it surely holds nothing else.
    fn held_surely(&self, value: Syn<'f>, name: &str) -> Option<Vec<FlowSource>> {
        if !self.may_follow(name, false, self.types) {
            return None;
        }
        let bindings = self.flow().name_at(value)?;
        let held = self.held_callees(&bindings, &mut HashSet::new())?;
        let is_sure = held.iter().all(|callee| callee.verdict == Verdict::Exact);
        let held = Some(held).filter(|held| is_sure && !held.is_empty())?;
        let sources = held
            .into_iter()
            .map(|Callee { qualified_name, .. }| qualified_name);
        Some(sources.map(FlowSource::Concrete).collect())
    }

    /// `_python_parameter_values`: the parameter `value` while it can still be
    /// what the caller was given, and the functions that a branch may have put
    /// in its place.
    fn held_by_parameter(&self, value: Syn<'f>, name: &str) -> Vec<FlowSource> {
        let bindings = self.flow().name_at(value).unwrap_or_default();
        let is_replaced = |kind: Kind| kind != Kind::Entry;
        let mut replaced: Vec<_> = bindings.iter().collect();
        replaced.retain(|binding| is_replaced(binding.kind));
        if !bindings.is_empty() && replaced.len() == bindings.len() {
            return Vec::new();
        }
        let slot = (self.caller_name(), name.to_owned());
        let mut found = vec![FlowSource::Parameter(slot)];
        for binding in replaced {
            let held = self.held_callees(std::slice::from_ref(binding), &mut HashSet::new());
            for callee in held.into_iter().flatten() {
                let source = FlowSource::Concrete(callee.qualified_name);
                if callee.verdict == Verdict::Exact && !found.contains(&source) {
                    found.push(source);
                }
            }
        }
        found
    }

    /// `_ingest_callable_param_calls`: what the call `node` hands straight to
    /// a parameter that `callee` calls.
    pub fn note_passed(&self, node: Syn<'f>, label: &str, callee: &str) {
        let Some(label) = Label::named(label).filter(|_| self.recorder.is_some()) else {
            return;
        };
        let callee = self.defined(callee);
        let linked = self.resolver.view().linked;
        let Some(invoked) = linked.callable_params.get(&callee) else {
            return;
        };
        let (by_position, by_name) = arguments(node);
        for (parameter, position) in invoked {
            let named = by_name.iter().find(|(name, _)| name == parameter);
            let value = named.map(|(_, value)| *value);
            let Some(value) = value.or_else(|| by_position.get(*position).copied()) else {
                continue;
            };
            let referred = self.referred(value, self.types, CALLS).into_iter();
            let passed = referred.filter_map(|referred| {
                let Referred {
                    rel_type,
                    target: (label_of_target, target),
                    verdict,
                } = referred;
                Some(Passed {
                    source: (label, callee.clone()),
                    param_name: parameter.clone(),
                    rel_type,
                    target: (Label::named(&label_of_target)?, target),
                    verdict,
                })
            });
            self.note(|found, _| found.flow.passed.extend(passed));
        }
    }

    /// `_record_factory_call`: the call `node` of what `factory` returned, so
    /// many calls deep. One that is a guess counts only where the call hands a
    /// function over.
    pub fn note_factory_call(&self, node: Syn<'f>, factory: Factory, depth: usize) {
        if self.recorder.is_none() {
            return;
        }
        let function = |value: Syn<'f>| {
            let found = self.named_value(value, self.types);
            let found = found.filter(|found| is_one_of(found, &CALLABLE));
            found.map(|found| found.qualified_name)
        };
        let (by_position, by_name) = arguments(node);
        let positional: Vec<Option<String>> = by_position.into_iter().map(function).collect();
        let by_name = by_name.into_iter();
        let named = by_name.filter_map(|(name, value)| Some((name, function(value)?)));
        let named: Vec<(String, String)> = named.collect();
        if !factory.is_exact && named.is_empty() && positional.iter().all(Option::is_none) {
            return;
        }
        let caller = self.caller_name();
        let label = self.resolver.classes().label(&caller);
        let label = label.and_then(Label::named);
        let call = FactoryCall {
            scope: (label.map_or(MODULE, Label::name), caller),
            factory_qn: factory.qualified_name,
            positional,
            named,
            depth,
        };
        self.note(|found, _| found.flow.factory_calls.push(call));
    }

    /// `_record_python_chained_call`: `make()()` calls what `make` returns, as
    /// `run = make(); run()` does.
    pub fn note_call_of_result(&self, node: Syn<'f>) {
        if self.recorder.is_none() {
            return;
        }
        let mut depth = 0;
        let mut called = node.field(py::FIELD_FUNCTION);
        while let Some(call) = called.filter(|called| called.is(py::CALL)) {
            depth += 1;
            called = call.field(py::FIELD_FUNCTION);
        }
        let called = called.filter(|called| depth > 0 && called.one_of(&NAMES));
        let factory = called.and_then(|called| self.producer(&called.text(), called.start()));
        if let Some(qualified_name) = factory {
            let factory = Factory {
                qualified_name,
                is_exact: true,
            };
            self.note_factory_call(node, factory, depth);
        }
    }

    /// `_record_field_call`: the call `node`, read as `name`, of a member that
    /// no class of its receiver defines.
    pub fn note_attribute_call(&self, node: Syn<'f>, name: &str, missed: Missed) {
        let Some((receiver, attribute)) = name.rsplit_once(DOT) else {
            return;
        };
        let Some(recorder) = &self.recorder else {
            return;
        };
        let called = attribute.to_owned();
        recorder.asked.borrow_mut().missed.insert(called);
        let linked = self.resolver.view().linked;
        if !linked.kept_attributes.contains(attribute) {
            return;
        }
        let caller = self.resolver.entered(self.name);
        let is_own = caller.and_then(|caller| caller.receiver()) == Some(receiver);
        let own = is_own.then(|| self.dispatching_class(node, name)).flatten();
        let receivers = missed.receivers.into_iter().map(|class| {
            let class = class.filter(|class| !class.is_empty());
            class.or_else(|| own.map(str::to_owned))
        });
        let receivers = receivers.collect();
        self.note(|found, label| {
            found.attribute_calls.push(AttributeCall {
                caller: (label, self.caller_name()),
                attribute: attribute.to_owned(),
                receivers,
                is_incomplete: missed.is_incomplete,
                site: site_properties(node),
            });
        });
    }
}

/// The definitions that a run's callbacks are followed among, and the files
/// whose callers it knows, from this walk or the last one.
struct Defined<'v, 'a> {
    classes: &'v Classes<'a>,
    walked: HashSet<&'v str>,
}

impl Definitions for Defined<'_, '_> {
    type Verdict = Verdict;

    fn label_of(&self, qualified_name: &str) -> Option<Label> {
        self.classes.label(qualified_name).and_then(Label::named)
    }

    fn variants_of(&self, qualified_name: &str) -> Vec<String> {
        self.classes.variants(qualified_name)
    }

    fn invoked_parameters(&self, qualified_name: &str) -> &[(String, usize)] {
        let invoked = self.classes.view.linked.callable_params.get(qualified_name);
        invoked.map_or(&[], Vec::as_slice)
    }

    /// As with JavaScript: a function of a file the run left alone keeps the
    /// edges that file's last walk wrote, at their places, and one at none
    /// would stand beside them.
    fn keeps_unwalked(&self, function: &str) -> bool {
        let view = self.classes.view;
        let claim = view.module_of(function).and_then(|name| view.claim(name));
        claim.is_some_and(|claim| self.walked.contains(claim.path.as_str()))
    }

    /// A property is no value, whatever parameter it reaches.
    fn may_be_handed(&self, function: &str) -> bool {
        !self.classes.view.linked.properties.has(function)
    }

    fn row(
        &self,
        (start_label, start): (&'static str, &str),
        rel_type: &'static str,
        (label, end): (Label, &str),
        site: SiteProperties,
        verdict: Option<&Verdict>,
    ) -> Row {
        let target = (label.name().to_owned(), end.to_owned());
        let verdict = verdict.unwrap_or(&Verdict::Exact);
        let edge = edge(self.classes.view, rel_type, target, site, verdict);
        Row {
            start: (start_label, start.to_owned()),
            rel_type: edge.rel_type,
            end: (
                Label::named(&edge.label).unwrap_or(label).name(),
                edge.target,
            ),
            properties: edge.properties,
        }
    }
}

/// What the instances of each class keep (`rebuild_field_bindings`).
struct Keeping<'v, 'a> {
    classes: &'v Classes<'a>,
    /// The functions by the class and the attribute they are kept in.
    held: HashMap<(String, String), BTreeSet<String>>,
    /// The classes that keep a function in an attribute of each name.
    owners: HashMap<String, BTreeSet<String>>,
}

impl<'v, 'a> Keeping<'v, 'a> {
    /// `_field_sites`: by what the calls of every file make the instances
    /// with, `bindings` what is in the parameters that some pass on.
    fn new(classes: &'v Classes<'a>, files: &[&Handed], bindings: &Bindings<'_>) -> Self {
        let mut keeping = Keeping {
            classes,
            held: HashMap::new(),
            owners: HashMap::new(),
        };
        let linked = classes.view.linked;
        for arg in files.iter().flat_map(|file| &file.flow.args) {
            let Some((owner, attribute)) = keeping.kept_in(&arg.callee_qn, &arg.place) else {
                continue;
            };
            let given: Vec<&str> = match &arg.source {
                FlowSource::Concrete(function) => vec![function],
                FlowSource::Parameter((function, name)) => {
                    let held = bindings.get(&(function.as_str(), name.as_str()));
                    held.into_iter().flatten().copied().collect()
                }
            };
            for function in given {
                if linked.properties.has(function) {
                    continue;
                }
                let slot = (owner.clone(), attribute.clone());
                let held = keeping.held.entry(slot).or_default();
                held.insert(function.to_owned());
                let owners = keeping.owners.entry(attribute.clone()).or_default();
                owners.insert(owner.clone());
            }
        }
        keeping
    }

    /// `resolve_field_site`: the class that keeps what is given at `place` to
    /// make an instance of `class`, which may have its constructor from one
    /// above, and the attribute it is kept in.
    fn kept_in(&self, class: &str, place: &Place) -> Option<(String, String)> {
        let linked = self.classes.view.linked;
        let own = linked.constructors.get(class)?;
        if !self.classes.view.is_class(class) {
            return None;
        }
        let order = self.classes.order(class);
        let each = order
            .iter()
            .filter_map(|above| Some((above.as_str(), linked.constructors.get(above)?)));
        let (owner, constructor, parameter) = match place {
            Place::Position(position) => {
                let mut each = each.filter(|(_, held)| !held.parameters.is_empty());
                let (owner, constructor) = each.next()?;
                (owner, constructor, constructor.parameters.get(*position)?)
            }
            Place::Name(name) => {
                let mut each = each.filter(|(_, held)| held.parameters.contains(name));
                let (owner, constructor) = each.next().unwrap_or((class, own));
                (owner, constructor, name)
            }
        };
        let attribute = constructor.attribute(parameter);
        Some((owner.to_owned(), attribute.to_owned()))
    }

    /// `callable_field_targets_with_provenance`: the functions kept in the
    /// `attribute` of an instance of `class`, and whether only its name says
    /// whose it is.
    fn targets(&self, attribute: &str, class: Option<&str>) -> (Vec<&str>, bool) {
        let Some(owners) = self.owners.get(attribute) else {
            return (Vec::new(), false);
        };
        let of = |owner: &str| {
            let held = self.held.get(&(owner.to_owned(), attribute.to_owned()));
            held.into_iter().flatten().map(String::as_str).collect()
        };
        if let Some(class) = class {
            if self.classes.view.linked.constructors.contains_key(class) {
                let order = self.classes.order(class);
                let owner = order.iter().find(|above| owners.contains(*above));
                return (owner.map_or_else(Vec::new, |owner| of(owner)), false);
            }
            let is_named = |owner: &&String| last_part(owner) == last_part(class);
            let mut named = owners.iter().filter(is_named);
            if let (Some(owner), None) = (named.next(), named.next()) {
                return (of(owner), false);
            }
        }
        // Nothing says whose attribute it is, but only one class has it.
        let mut owners = owners.iter();
        match (owners.next(), owners.next()) {
            (Some(owner), None) => (of(owner), true),
            _ => (Vec::new(), false),
        }
    }

    /// `_emit_field_call`: the edges of `call` to what the attribute holds.
    fn called(&self, defined: &Defined<'_, '_>, call: &AttributeCall) -> Vec<Row> {
        let (mut sure, mut guessed) = (BTreeSet::new(), BTreeSet::new());
        let mut is_incomplete = call.is_incomplete;
        for class in &call.receivers {
            let (targets, is_guess) = self.targets(&call.attribute, class.as_deref());
            is_incomplete |= is_guess || targets.is_empty();
            let found = if is_guess { &mut guessed } else { &mut sure };
            found.extend(targets);
        }
        let is_several =
            call.receivers.len() > 1 && (is_incomplete || sure.union(&guessed).nth(1).is_some());
        let verdict = if call.is_incomplete || is_several {
            Verdict::Overload
        } else {
            Verdict::Exact
        };
        let guessed = guessed
            .difference(&sure)
            .map(|target| (*target, &Verdict::Dispatch));
        let start = (call.caller.0, call.caller.1.as_str());
        let mut rows = Vec::new();
        for (target, verdict) in sure.iter().map(|target| (*target, &verdict)).chain(guessed) {
            let Some(label) = defined.label_of(target) else {
                continue;
            };
            for variant in defined.variants_of(target) {
                let (end, site) = ((label, variant.as_str()), call.site.clone());
                rows.push(defined.row(start, CALLS, end, site, Some(verdict)));
            }
        }
        rows
    }
}

/// `finalize_callable_param_flow`: the edges to the functions that the callers
/// of `walked`'s files hand from one to another.
pub fn followed(classes: &Classes<'_>, walked: &Flows) -> Vec<Row> {
    let defined = Defined {
        classes,
        walked: walked.paths().collect(),
    };
    let files = walked.files();
    let flows: Vec<&FileFlow<Verdict>> = files.iter().map(|file| &file.flow).collect();
    let (mut rows, bindings) = callable_flow::followed(&defined, &flows);
    let keeping = Keeping::new(classes, &files, &bindings);
    let calls = files.iter().flat_map(|file| &file.attribute_calls);
    rows.extend(calls.flat_map(|call| keeping.called(&defined, call)));
    rows
}
