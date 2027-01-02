//! The edges a Python call writes from its caller, once the definitions it can
//! reach are known (`_ingest_first_party_call` and what it runs in
//! `codebase_rag/parsers/call_processor.py`): a CALLS to each definition of
//! the name, an INSTANTIATES to a class and a CALLS to what makes its
//! instance, the methods of the classes below that `self.run()` can run, and
//! the methods a `Protocol`'s stands for. Each edge says where the call
//! stands, what it passes, and how sure its target is.

use super::body::Body;
use super::classes::Hit;
use super::dispatch::INIT;
use super::reached::{Callee, Reached, Told};
use super::rebinding::{receiver_annotation, receiver_rebinding};
use super::text::{head_and_rest, joined, DOT};
use super::Verdict;
use crate::engine::go::calls::walk::{
    CALLS, INSTANTIATES, KEY_ARG_COUNT, KEY_CANDIDATES, KEY_COL, KEY_END_COL, KEY_END_LINE,
    KEY_HEURISTIC_KIND, KEY_KWARG_NAMES, KEY_LINE, KEY_RESOLUTION, RANKED, REDIRECTED, UNIQUE_NAME,
};
use crate::engine::go::calls::Property;
use crate::engine::merge::registry::last_part;
use crate::engine::merge::Label;
use crate::engine::py::syntax as py;
use crate::engine::py::types::syntax_node::Syn;
use crate::engine::py::types::view::View;

/// What the language's own functions are named under (`cs.BUILTIN_PREFIX`).
const BUILTINS: &str = "builtin.";
/// What parts a definition's name from the line that tells it from another of
/// that name (`cs.DUP_QN_MARKER`).
const VARIANT: char = '@';
/// `cs.HeuristicKind.OTHER`.
const OTHER: &str = "other";
const KEY_STAR_ARGS: &str = "star_args";
const KEY_STAR_KWARGS: &str = "star_kwargs";
/// How `self.run` and `cls.run` start.
const INSTANCES: [&str; 2] = ["self", "cls"];
/// An annotation that says a receiver is what it is anyway.
const SELF_TYPE: &str = "Self";
/// What one file can define twice under one name (`_TWIN_LABELS`).
const TWINS: [Label; 2] = [Label::Function, Label::Class];

/// The properties of an edge, in the order Python sets them.
pub type Properties = Vec<(&'static str, Property)>;

/// A relationship written from a caller: its type, the label and qualified
/// name of what it reaches, and its properties.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Edge {
    pub rel_type: &'static str,
    pub label: String,
    pub target: String,
    pub properties: Properties,
}

/// A definition by its label and name.
type Target = (String, String);

/// `call_site_properties`: where what writes an edge stands, a call from the
/// name of the member it calls when it calls one, and what it passes.
pub fn site_properties(site: Syn<'_>) -> Properties {
    let function = site.field(py::FIELD_FUNCTION);
    let member = function.and_then(|function| function.field(py::FIELD_ATTRIBUTE));
    let start = member.unwrap_or(site).node.start_position();
    let end = site.node.end_position();
    let mut properties = vec![
        (KEY_LINE, Property::Number(start.row + 1)),
        (KEY_COL, Property::Number(start.column)),
        (KEY_END_LINE, Property::Number(end.row + 1)),
        (KEY_END_COL, Property::Number(end.column)),
    ];
    let arguments = site.field(py::FIELD_ARGUMENTS).or_else(|| {
        let mut named = site.named().into_iter();
        named.find(|child| child.is(py::ARGUMENT_LIST))
    });
    let Some(arguments) = arguments else {
        return properties;
    };
    let mut count = 0;
    let mut keywords: Vec<String> = Vec::new();
    for argument in arguments.named() {
        let flag = match argument.kind() {
            py::KEYWORD_ARGUMENT => {
                let name = argument.field(py::FIELD_VALUE).and(argument.name());
                if let Some(name) = name.filter(|name| !keywords.iter().any(|one| one == name)) {
                    keywords.push(name.into_owned());
                }
                continue;
            }
            py::LIST_SPLAT => KEY_STAR_ARGS,
            py::DICTIONARY_SPLAT => KEY_STAR_KWARGS,
            _ => {
                count += 1;
                continue;
            }
        };
        if !properties.iter().any(|(key, _)| *key == flag) {
            properties.push((flag, Property::Bool(true)));
        }
    }
    properties.push((KEY_ARG_COUNT, Property::Number(count + keywords.len())));
    properties.push((KEY_KWARG_NAMES, Property::List(keywords)));
    properties
}

/// How sure the edge to `target` is (`resolution_label`, `_add_evidence`).
fn certainty(verdict: &Verdict, target: &str) -> Properties {
    let text = |text: &str| Property::Text(text.to_owned());
    if !verdict.is_guess() {
        return vec![(KEY_RESOLUTION, text(verdict.label()))];
    }
    let mut properties = vec![(KEY_RESOLUTION, text(Verdict::Guess.label()))];
    let kind = match verdict {
        Verdict::NameMatch { nearest, count } if nearest == target => {
            properties.push((KEY_CANDIDATES, Property::Number(*count)));
            if *count == 1 {
                UNIQUE_NAME
            } else {
                RANKED
            }
        }
        Verdict::NameMatch { .. } => REDIRECTED,
        Verdict::Guess => OTHER,
        _ => verdict.label(),
    };
    properties.push((KEY_HEURISTIC_KIND, text(kind)));
    properties
}

/// `_emit_rel`: the edge of `rel_type` from what stands at `site` to
/// `target`, which is as sure as `verdict`.
pub fn edge(
    view: &View<'_>,
    rel_type: &'static str,
    (mut label, target): Target,
    site: Properties,
    verdict: &Verdict,
) -> Edge {
    if target.contains(VARIANT) && TWINS.iter().any(|twin| twin.name() == label) {
        // `_variant_spec`: the other definition may be of another kind.
        if let Some(twin) = TWINS.iter().find(|twin| view.is(&target, **twin)) {
            label = twin.name().to_owned();
        }
    }
    let is_made = rel_type == CALLS && label == Label::Class.name();
    let mut properties = site;
    properties.extend(certainty(verdict, &target));
    Edge {
        rel_type: if is_made { INSTANTIATES } else { rel_type },
        label,
        target,
        properties,
    }
}

impl<'f> Body<'f, '_> {
    /// `_ingest_named_call`: what the call `node` writes, its arguments'
    /// references among it. `told`: what a type checker says of it.
    pub fn call(&self, node: Syn<'f>, told: Option<&Told>) -> Vec<Edge> {
        let arguments = self.argument_references(node);
        let Some(name) = self.name_of(node) else {
            self.note_call_of_result(node);
            return arguments;
        };
        let mut writing = Writing::new(self, node);
        writing.named_in_a_string(node, &name);
        let Reached {
            callees,
            missed,
            factory,
        } = self.reached(node, &name, told);
        if let Some(missed) = missed {
            self.note_attribute_call(node, &name, missed);
        }
        if let Some(factory) = factory {
            self.note_factory_call(node, factory, 1);
        }
        if callees.is_empty() {
            writing.extend(arguments);
            return writing.edges();
        }
        // Python writes the arguments' edges again for each callee.
        for callee in &callees {
            writing.extend(arguments.clone());
            writing.call(node, &name, callee);
        }
        writing.edges()
    }

    /// `_python_self_dispatch_class`: the class whose instance or self the
    /// call is made on.
    pub fn dispatching_class(&self, node: Syn<'f>, name: &str) -> Option<&str> {
        let class = self.class?;
        let (receiver, member) = head_and_rest(name);
        if member.is_none() || !INSTANCES.contains(&receiver) {
            return None;
        }
        let held = self.types.get(receiver).map(String::as_str);
        let annotation = receiver_annotation(node, receiver);
        if annotation.is_some_and(|written| self.is_of_another(class, &written, held)) {
            return None;
        }
        let is_rebound = held.is_some() && receiver_rebinding(node, receiver).always;
        (!is_rebound).then_some(class)
    }

    /// `_receiver_annotated_elsewhere`: whether `annotation` names a class
    /// that `class_qn` neither is nor extends.
    fn is_of_another(&self, class_qn: &str, annotation: &str, held: Option<&str>) -> bool {
        if annotation == SELF_TYPE {
            return false;
        }
        let order = self.resolver.classes().order(class_qn);
        if !annotation.contains(DOT) {
            return !order.iter().any(|class| last_part(class) == annotation);
        }
        let spelled = [Some(annotation), held].into_iter().flatten();
        let spelled: Vec<&str> = spelled.filter(|name| !name.is_empty()).collect();
        let is_named = |class: &String| {
            spelled.iter().any(|name| {
                let before = class.strip_suffix(name);
                before.is_some_and(|before| before.is_empty() || before.ends_with(DOT))
            })
        };
        !order.iter().any(is_named)
    }
}

/// What one site writes: the edges, in order.
pub struct Writing<'b, 'f, 'r> {
    body: &'b Body<'f, 'r>,
    site: Properties,
    /// How sure the next edge is (`_resolution`).
    verdict: Verdict,
    edges: Vec<Edge>,
}

impl<'b, 'f, 'r> Writing<'b, 'f, 'r> {
    pub fn new(body: &'b Body<'f, 'r>, site: Syn<'f>) -> Self {
        Writing {
            body,
            site: site_properties(site),
            verdict: Verdict::Exact,
            edges: Vec::new(),
        }
    }

    pub fn edges(self) -> Vec<Edge> {
        self.edges
    }

    pub fn extend(&mut self, edges: Vec<Edge>) {
        self.edges.extend(edges);
    }

    /// How sure the edges written from now on are.
    pub fn sure(&mut self, verdict: Verdict) {
        self.verdict = verdict;
    }

    pub fn label(&self, qualified_name: &str) -> Option<&'b str> {
        self.body.resolver.classes().label(qualified_name)
    }

    fn is(&self, qualified_name: &str, label: Label) -> bool {
        self.body.resolver.view().is(qualified_name, label)
    }

    pub fn write(&mut self, rel_type: &'static str, target: Target) {
        let (view, site) = (self.body.resolver.view(), self.site.clone());
        let edge = edge(view, rel_type, target, site, &self.verdict);
        self.edges.push(edge);
    }

    pub fn variants(&self, qualified_name: &str) -> Vec<String> {
        self.body.resolver.classes().variants(qualified_name)
    }

    /// A verdict for so many targets: one of several is an overload.
    pub fn of_several(verdict: &Verdict, count: usize) -> Verdict {
        if count > 1 {
            Verdict::Overload
        } else {
            verdict.clone()
        }
    }

    /// `_ingest_resolved_call`: what the call `node`, read as `name`, writes
    /// for a definition it reaches, without what its arguments do.
    pub fn call(&mut self, node: Syn<'f>, name: &str, callee: &Callee) {
        let (label, qualified_name) = self.own_family(callee);
        if qualified_name.starts_with(BUILTINS) {
            return;
        }
        self.body.note_arguments(node, &qualified_name);
        let verdict = &callee.verdict;
        if !verdict.is_guess() && self.conformers(&qualified_name, verdict) {
            return;
        }
        self.of_those_below(node, name);
        self.body.note_passed(node, &label, &qualified_name);
        if label != Label::Class.name() {
            self.definitions(name, (label, qualified_name), verdict);
        } else if let Some(made_by) = self.instance(node, name, &qualified_name, verdict) {
            self.definitions(name, made_by, verdict);
        }
    }

    /// `_emit_string_call_edges`: what a dispatcher that the project declares
    /// is told to run by a string (`string_calls`).
    fn named_in_a_string(&mut self, node: Syn<'f>, name: &str) {
        let strings = self.body.resolver.callees.strings;
        if strings.is_empty() {
            return;
        }
        for target in strings.targets(node.node, name, node.file.source) {
            let label = if target.is_method {
                Label::Method
            } else {
                Label::Function
            };
            let target = (label.name().to_owned(), target.qualified_name.clone());
            self.write(CALLS, target);
        }
    }

    /// `_own_family_callee`: another language holds the name itself, and a
    /// definition of Python's only has it beside that.
    fn own_family(&self, callee: &Callee) -> Target {
        let name = &callee.qualified_name;
        let own = self.body.resolver.view().variants(name);
        let first = own.first().filter(|_| !own.contains(&name.as_str()));
        let label = first.and_then(|first| self.body.resolver.classes().label(first));
        let label = label.unwrap_or(&callee.label);
        (label.to_owned(), name.clone())
    }

    /// `_emit_protocol_conformer_edges`: the methods that run for a
    /// protocol's own; whether there are any.
    fn conformers(&mut self, qualified_name: &str, verdict: &Verdict) -> bool {
        let found = self.body.resolver.conformers().of(qualified_name);
        let mut targets: Vec<Target> = Vec::new();
        for hit in found.iter() {
            let variants = self.variants(&hit.qualified_name).into_iter();
            targets.extend(variants.map(|variant| (hit.label.to_owned(), variant)));
        }
        self.verdict = if found.is_empty() {
            return false;
        } else {
            Self::of_several(verdict, targets.len())
        };
        for target in targets {
            self.write(CALLS, target);
        }
        true
    }

    /// `_emit_python_self_dispatch`: each method that `self.run()` can run,
    /// whatever class below the instance is of.
    fn of_those_below(&mut self, node: Syn<'f>, name: &str) {
        let Some(class) = self.body.dispatching_class(node, name) else {
            return;
        };
        let (_, method) = head_and_rest(name);
        let Some(method) = method.filter(|method| !method.contains(DOT)) else {
            return;
        };
        for hit in self.body.resolver.classes().dispatched(class, method) {
            for variant in self.variants(&hit.qualified_name) {
                self.write(CALLS, (hit.label.to_owned(), variant));
            }
        }
    }

    /// `_redirect_construction`: the class an instance is made of, and what
    /// makes it, where that is one method.
    fn instance(
        &mut self,
        node: Syn<'f>,
        name: &str,
        class: &str,
        verdict: &Verdict,
    ) -> Option<Target> {
        let is_receiver = self.body.receiver_as_class(node, name) == Some(class);
        let variants = self.variants(class);
        self.verdict = Self::of_several(verdict, variants.len());
        let classes = self.body.resolver.classes();
        let mut made_by: Vec<Target> = Vec::new();
        for variant in variants {
            let label = classes.label(&variant);
            if label.is_some_and(|label| label != Label::Class.name()) {
                self.twin(&variant);
                continue;
            }
            self.write(
                INSTANTIATES,
                (Label::Class.name().to_owned(), variant.clone()),
            );
            if is_receiver {
                let found = classes.dispatched(&variant, INIT).into_iter();
                made_by.extend(found.map(|hit| (hit.label.to_owned(), hit.qualified_name)));
            } else {
                let init = joined(&variant, INIT);
                if classes.label(&init).is_some() {
                    made_by.push((Label::Method.name().to_owned(), init));
                }
            }
        }
        let mut each: Vec<Target> = Vec::new();
        for target in made_by {
            if !each.contains(&target) {
                each.push(target);
            }
        }
        // `_each_constructor`.
        if each.len() < 2 {
            return each.pop();
        }
        self.verdict = Verdict::Overload;
        for (label, name) in each {
            for variant in self.variants(&name) {
                self.write(CALLS, (label.clone(), variant));
            }
        }
        None
    }

    /// `_emit_python_binding_twin`: what a name that one way through the file
    /// makes a class, and another a function, is on the other way.
    fn twin(&mut self, name: &str) {
        let is = |label: &&Label| self.is(name, **label);
        if let Some(label) = [Label::Function, Label::Method].iter().find(is) {
            self.write(CALLS, (label.name().to_owned(), name.to_owned()));
        } else if self.is(name, Label::Class) {
            self.write(
                INSTANTIATES,
                (Label::Class.name().to_owned(), name.to_owned()),
            );
            let init = joined(name, INIT);
            if self.body.resolver.classes().label(&init).is_some() {
                self.write(CALLS, (Label::Method.name().to_owned(), init));
            }
        }
    }

    /// `_emit_resolved_callee_targets` and `_emit_callee_fanouts`: each
    /// definition of the name.
    fn definitions(&mut self, name: &str, (label, target): Target, verdict: &Verdict) {
        let targets: Vec<String> = match name.rsplit_once(DOT) {
            Some((_, member)) => {
                let named = self.other_names(&target, member);
                named.iter().flat_map(|name| self.variants(name)).collect()
            }
            None => self.variants(&target),
        };
        self.verdict = Self::of_several(verdict, targets.len());
        for target in targets {
            let held = self.body.resolver.classes().label(&target);
            let is_run = |held: &str| {
                [Label::Function, Label::Method]
                    .iter()
                    .any(|label| label.name() == held)
            };
            match held {
                Some(held) if !is_run(held) => self.twin(&target),
                _ => self.write(CALLS, (held.unwrap_or(&label).to_owned(), target)),
            }
        }
        if label == Label::Function.name() && !name.contains(DOT) {
            self.fallback(name, &target);
        }
    }

    /// `member_alias_fanout`: the methods that a name of a class's body stands
    /// for, where the callee is one of them.
    fn other_names(&self, callee: &str, member: &str) -> Vec<String> {
        let linked = self.body.resolver.view().linked;
        let targets = callee.rsplit_once(DOT).and_then(|(owner, leaf)| {
            let held = linked.member_aliases.get(&joined(owner, member))?;
            let classes = self.body.resolver.classes();
            let held = held.iter().filter(|name| classes.label(name).is_some());
            let held: Vec<String> = held.cloned().collect();
            let is_one = held.iter().any(|name| name == callee);
            (is_one || !held.is_empty() && leaf == member).then_some(held)
        });
        targets.unwrap_or_else(|| vec![callee.to_owned()])
    }

    /// The edges to a method of an instance that is called: each that its name
    /// stands for.
    pub fn called(&mut self, hit: &Hit<'_>, name: &str) {
        let methods = self.other_names(&hit.qualified_name, name);
        self.verdict = Self::of_several(&Verdict::Exact, methods.len());
        for method in methods {
            for variant in self.variants(&method) {
                self.write(CALLS, (hit.label.to_owned(), variant));
            }
        }
    }

    /// `_emit_conditional_import_twin`: the module's own function of a name
    /// that an import under an `if` or a `try` may bind.
    fn fallback(&mut self, name: &str, callee: &str) {
        let module_qn = self.body.module_qn;
        let own = joined(module_qn, name);
        let linked = self.body.resolver.view().linked;
        if own == callee
            || !linked.tables.is_conditional(module_qn, name)
            || !self.is(&own, Label::Function)
        {
            return;
        }
        for variant in self.variants(&own) {
            self.write(CALLS, (Label::Function.name().to_owned(), variant));
        }
    }
}
