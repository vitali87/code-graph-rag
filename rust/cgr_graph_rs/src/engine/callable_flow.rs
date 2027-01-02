//! The functions a run's code hands on (`finalize_callable_param_flow` in
//! `call_processor.py`). A function that calls its own parameter runs what
//! it is given, which only the calls of it say, in whichever file they are.
//! So each file's walk records what it reads (`FileFlow`), and once every
//! file is walked `finalize` follows a function from where it is handed
//! over, through the parameters that pass it on, to where one is called; and
//! from the factory that returns it to the call of what the factory
//! returned. What a file records is its language's to say (`go::calls::walk`,
//! `js_ts::calls::flow`, `py::calls::callbacks`), and so are the edges'
//! properties (`Definitions`).

use std::collections::{BTreeSet, HashMap};
use std::hash::Hash;
use std::sync::Arc;

use super::go::calls::walk::CALLS;
use super::go::calls::{Property, Row};
use super::merge::Label;

#[cfg(test)]
mod tests;

/// Where a call stands, as the edges it writes say.
pub type SiteProperties = Vec<(&'static str, Property)>;

/// A function's parameter: the function's qualified name and the
/// parameter's.
pub type Slot = (String, String);

/// Which of a function's parameters a call gives an argument to.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Place {
    Position(usize),
    Name(String),
}

/// What a call hands to a parameter of its callee (`_CallableFlowArg`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct FlowArg {
    pub callee_qn: String,
    pub place: Place,
    pub source: FlowSource,
}

/// A function by its name, or whatever a parameter was given.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum FlowSource {
    Concrete(String),
    Parameter(Slot),
}

/// A call of what a factory returned (`_FactoryCall`): the scope it stands
/// in, the factory, and which of its arguments name a function.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct FactoryCall {
    pub scope: (&'static str, String),
    pub factory_qn: String,
    pub positional: Vec<Option<String>>,
    pub named: Vec<(String, String)>,
    /// How many calls of what the one before returned it is: 1 for the call
    /// of `make()`'s own result.
    pub depth: usize,
}

/// Where a function calls its parameter (`_ParamInvocation`), and the named
/// function in it that does so, where one does.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct Invocation {
    pub owner: Option<String>,
    pub site: SiteProperties,
}

/// A function handed straight to a parameter that its callee calls
/// (`_PassedCallback`), with how sure the name it is written by is.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Passed<V> {
    pub source: (Label, String),
    pub param_name: String,
    pub rel_type: &'static str,
    pub target: (Label, String),
    pub verdict: V,
}

/// One file's records (`_FileCallableFlow`), `V` being how its language says
/// how sure a name's meaning is.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct FileFlow<V> {
    /// Each caller's parameters, in the order the callers ran.
    pub param_names: Vec<(String, Vec<String>)>,
    pub args: Vec<FlowArg>,
    /// The functions each caller may return.
    pub returned_callables: Vec<(String, Vec<String>)>,
    /// The functions whose own result each caller may return.
    pub returned_calls: Vec<(String, Vec<String>)>,
    pub factory_calls: Vec<FactoryCall>,
    pub invocations: Vec<(Slot, Vec<Invocation>)>,
    pub passed: Vec<Passed<V>>,
}

impl<V> Default for FileFlow<V> {
    fn default() -> FileFlow<V> {
        FileFlow {
            param_names: Vec::new(),
            args: Vec::new(),
            returned_callables: Vec::new(),
            returned_calls: Vec::new(),
            factory_calls: Vec::new(),
            invocations: Vec::new(),
            passed: Vec::new(),
        }
    }
}

/// The records of a project's files by their paths, in the order the files
/// were first walked (`_callable_flow`). A sync walks the files it re-parses
/// alone, while a function one of them calls may come from a file it does
/// not: an updater that lives on keeps what that file's last walk read.
#[derive(Debug, Clone)]
pub struct Flows<F> {
    by_path: Vec<(String, Arc<F>)>,
}

impl<F> Default for Flows<F> {
    fn default() -> Flows<F> {
        Flows {
            by_path: Vec::new(),
        }
    }
}

impl<F> Flows<F> {
    /// These records with those of the files just walked in place of their
    /// old ones, less those of files that are gone.
    pub fn with(
        &self,
        walked: impl IntoIterator<Item = (String, Arc<F>)>,
        is_held: impl Fn(&str) -> bool,
    ) -> Flows<F> {
        let held = self.by_path.iter().filter(|(path, _)| is_held(path));
        let held = held.map(|(path, flow)| (path.clone(), Arc::clone(flow)));
        let mut by_path: Vec<_> = held.collect();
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

    pub fn paths(&self) -> impl Iterator<Item = &str> {
        self.by_path.iter().map(|(path, _)| path.as_str())
    }

    pub fn files(&self) -> Vec<&F> {
        self.by_path.iter().map(|(_, flow)| flow.as_ref()).collect()
    }
}

/// What the finalize asks of the run's definitions.
pub trait Definitions {
    type Verdict;

    /// The label a qualified name is registered under.
    fn label_of(&self, qualified_name: &str) -> Option<Label>;

    /// The definitions that share the name.
    fn variants_of(&self, qualified_name: &str) -> Vec<String>;

    /// The parameters a function calls, each with its place
    /// (`callable_params`).
    fn invoked_parameters(&self, qualified_name: &str) -> &[(String, usize)];

    /// Whether a callback handed to `function`, which no walk of this run
    /// read, has an edge all the same, at no place.
    fn keeps_unwalked(&self, function: &str) -> bool;

    /// Whether what an argument names can be what its parameter calls.
    fn may_be_handed(&self, _function: &str) -> bool {
        true
    }

    /// The edge of `rel_type` from a caller to a function it runs, as sure as
    /// `verdict`, or sure where there is none.
    fn row(
        &self,
        start: (&'static str, &str),
        rel_type: &'static str,
        end: (Label, &str),
        site: SiteProperties,
        verdict: Option<&Self::Verdict>,
    ) -> Row;
}

/// The parameters of every function a walk read: one dict over the run
/// (`_flow_param_names`), so that of two functions of one name the last
/// counts, at the place of the first.
struct Parameters<'f> {
    order: Vec<&'f str>,
    names: HashMap<&'f str, &'f [String]>,
}

impl<'f> Parameters<'f> {
    fn of<V>(flows: &[&'f FileFlow<V>]) -> Parameters<'f> {
        let mut parameters = Parameters {
            order: Vec::new(),
            names: HashMap::new(),
        };
        for (function, names) in flows.iter().flat_map(|flow| &flow.param_names) {
            if parameters.names.insert(function, names).is_none() {
                parameters.order.push(function);
            }
        }
        parameters
    }

    /// The slot of a function's parameter at a position.
    fn at(&self, function: &'f str, position: usize) -> Option<SlotRef<'f>> {
        let name = self.names.get(function)?.get(position)?;
        Some((function, name))
    }

    /// The slot an argument is given to.
    fn slot(&self, arg: &'f FlowArg) -> Option<SlotRef<'f>> {
        match &arg.place {
            Place::Position(position) => self.at(&arg.callee_qn, *position),
            Place::Name(name) => Some((&arg.callee_qn, name)),
        }
    }
}

pub type SlotRef<'f> = (&'f str, &'f str);
/// What may be in each parameter (`_propagate_flow_bindings`).
pub type Bindings<'f> = HashMap<SlotRef<'f>, BTreeSet<&'f str>>;

/// The edges the flow adds to a run, over its files' records in the order
/// they were walked.
pub fn finalize<D: Definitions>(definitions: &D, flows: &[&FileFlow<D::Verdict>]) -> Vec<Row> {
    followed(definitions, flows).0
}

/// The same edges, and what each parameter may hold.
pub fn followed<'f, D: Definitions>(
    definitions: &D,
    flows: &[&'f FileFlow<D::Verdict>],
) -> (Vec<Row>, Bindings<'f>) {
    let parameters = Parameters::of(flows);
    let mut rows = Vec::new();
    let mut seeds = Bindings::new();
    let mut passed_on: HashMap<SlotRef<'_>, Vec<SlotRef<'_>>> = HashMap::new();
    for arg in flows.iter().flat_map(|flow| &flow.args) {
        let Some(slot) = parameters.slot(arg) else {
            continue;
        };
        match &arg.source {
            FlowSource::Concrete(function) => {
                if definitions.may_be_handed(function) {
                    seeds.entry(slot).or_default().insert(function);
                }
            }
            FlowSource::Parameter((function, name)) => {
                passed_on.entry((function, name)).or_default().push(slot);
            }
        }
    }
    factory_closures(definitions, flows, &parameters, &mut seeds, &mut rows);
    let bindings = propagated(seeds, &passed_on);
    let sites = Sites::of(definitions, flows);
    for function in &parameters.order {
        let Some(label) = definitions.label_of(function) else {
            continue;
        };
        for (name, _) in definitions.invoked_parameters(function) {
            for target in bindings.get(&(*function, name)).into_iter().flatten() {
                let Some(end) = definitions.label_of(target) else {
                    continue;
                };
                for variant in definitions.variants_of(target) {
                    for (start, site) in sites.at((label, function), name) {
                        rows.push(definitions.row(start, CALLS, (end, &variant), site, None));
                    }
                }
            }
        }
    }
    // After what is followed, so where both reach one place the verdict on
    // the argument itself is the one that stays.
    for passed in flows.iter().flat_map(|flow| &flow.passed) {
        let (label, function) = &passed.source;
        let invoked = definitions.invoked_parameters(function);
        if !(parameters.names.contains_key(function.as_str())
            || definitions.keeps_unwalked(function))
            || !invoked.iter().any(|(name, _)| *name == passed.param_name)
            || definitions.label_of(&passed.target.1).is_none()
        {
            continue;
        }
        for (start, site) in sites.at((*label, function), &passed.param_name) {
            let end = (passed.target.0, passed.target.1.as_str());
            let verdict = Some(&passed.verdict);
            rows.push(definitions.row(start, passed.rel_type, end, site, verdict));
        }
    }
    (rows, bindings)
}

/// `_merged_returned_callables`: what each function may return, the results
/// of the functions whose calls it returns among it.
fn returned<'f, V>(flows: &[&'f FileFlow<V>]) -> HashMap<&'f str, BTreeSet<&'f str>> {
    let mut named: HashMap<&str, BTreeSet<&str>> = HashMap::new();
    for (producer, callables) in flows.iter().flat_map(|flow| &flow.returned_callables) {
        let known = named.entry(producer).or_default();
        known.extend(callables.iter().map(String::as_str));
    }
    let mut passed_on: HashMap<&str, Vec<&str>> = HashMap::new();
    for (producer, called) in flows.iter().flat_map(|flow| &flow.returned_calls) {
        for function in called {
            passed_on.entry(function).or_default().push(producer);
        }
    }
    propagated(named, &passed_on)
}

/// `_emit_factory_closure_calls`: a call of what a factory returned runs
/// each function the factory may return, and hands it its arguments.
fn factory_closures<'f, D: Definitions>(
    definitions: &D,
    flows: &[&'f FileFlow<D::Verdict>],
    parameters: &Parameters<'f>,
    seeds: &mut Bindings<'f>,
    rows: &mut Vec<Row>,
) {
    let returned = returned(flows);
    for call in flows.iter().flat_map(|flow| &flow.factory_calls) {
        let mut closures = BTreeSet::from([call.factory_qn.as_str()]);
        for _ in 0..call.depth {
            let made = closures.iter().filter_map(|made| returned.get(made));
            closures = made.flatten().copied().collect();
        }
        for closure in closures {
            let Some(label) = definitions.label_of(closure) else {
                continue;
            };
            let start = (call.scope.0, call.scope.1.as_str());
            rows.push(definitions.row(start, CALLS, (label, closure), Vec::new(), None));
            for (position, callback) in call.positional.iter().enumerate() {
                let slot = parameters.at(closure, position);
                if let (Some(slot), Some(callback)) = (slot, callback) {
                    seeds.entry(slot).or_default().insert(callback);
                }
            }
            for (name, callback) in &call.named {
                let slot = (closure, name.as_str());
                seeds.entry(slot).or_default().insert(callback);
            }
        }
    }
}

/// What each parameter, or each function's result, may hold once what is in
/// one has reached every other it is passed on to.
fn propagated<'f, K: Copy + Eq + Hash>(
    seeds: HashMap<K, BTreeSet<&'f str>>,
    passed_on: &HashMap<K, Vec<K>>,
) -> HashMap<K, BTreeSet<&'f str>> {
    let mut bindings = seeds;
    let mut grown: Vec<K> = bindings.keys().copied().collect();
    while let Some(slot) = grown.pop() {
        let Some(receivers) = passed_on.get(&slot) else {
            continue;
        };
        let held = bindings.get(&slot).cloned().unwrap_or_default();
        for receiver in receivers {
            let known = bindings.entry(*receiver).or_default();
            let before = known.len();
            known.extend(&held);
            if known.len() > before {
                grown.push(*receiver);
            }
        }
    }
    bindings
}

/// Where each function calls each of its parameters
/// (`_merged_param_invocations`).
struct Sites<'f, 'd, D> {
    definitions: &'d D,
    invocations: HashMap<SlotRef<'f>, &'f [Invocation]>,
}

impl<'f, 'd, D: Definitions> Sites<'f, 'd, D> {
    fn of(definitions: &'d D, flows: &[&'f FileFlow<D::Verdict>]) -> Sites<'f, 'd, D> {
        let recorded = flows.iter().flat_map(|flow| &flow.invocations);
        Sites {
            definitions,
            invocations: recorded
                .map(|((function, name), sites)| {
                    ((function.as_str(), name.as_str()), sites.as_slice())
                })
                .collect(),
        }
    }

    /// Who calls a function's parameter, and where: the function, or the one
    /// in it that does (`_param_invocation_source`). A function that is known
    /// to call it at no recorded place still does, at none.
    fn at<'a>(
        &self,
        (label, function): (Label, &'a str),
        name: &str,
    ) -> Vec<((&'static str, &'a str), SiteProperties)>
    where
        'f: 'a,
    {
        let recorded = self.invocations.get(&(function, name)).copied();
        let Some(recorded) = recorded.filter(|sites| !sites.is_empty()) else {
            return vec![((label.name(), function), SiteProperties::new())];
        };
        recorded
            .iter()
            .filter_map(|invocation| {
                let source = match &invocation.owner {
                    None => (label.name(), function),
                    Some(owner) => match self.definitions.label_of(owner)? {
                        own @ (Label::Function | Label::Method) => (own.name(), owner.as_str()),
                        _ => return None,
                    },
                };
                Some((source, invocation.site.clone()))
            })
            .collect()
    }
}
