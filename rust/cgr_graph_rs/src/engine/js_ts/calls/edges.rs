//! The edges a call writes from its caller (`_ingest_call_node` and what it
//! runs in `call_processor.py`), once what it calls is known: a CALLS to
//! each definition of the callee's name the call can reach, an INSTANTIATES
//! to a class and a CALLS to its constructor, the overrides a `this.run()`
//! can run in a subclass, the one class that implements an interface, the
//! other name a prototype's function is registered under. Each edge says
//! where the call stands, what it passes, and how sure the callee is.

use std::collections::BTreeSet;

use tree_sitter::{Node, Point};

use super::accessors::{receiver_of, Access, Receiver};
use super::flow::CallerFlow;
use super::intros::{introduction_at, Given};
use super::nodes::{field_text, name_of, DOT};
use super::receivers::{cast_type, Scene};
use super::resolver::{holder_of, Resolver, Verdict};
use super::sides::THIS_PREFIX;
use super::types::{member_of, Types};
use super::view::Marks;
use crate::engine::go::calls::walk::{
    exceeds_receiver_chain_cap, CALLS, INSTANTIATES, KEY_ARG_COUNT, KEY_CANDIDATES, KEY_COL,
    KEY_END_COL, KEY_END_LINE, KEY_HEURISTIC_KIND, KEY_KWARG_NAMES, KEY_LINE, KEY_RESOLUTION,
    KEY_SPREAD_ARGS, RANKED, REDIRECTED, REFERENCES, UNIQUE_NAME,
};
use crate::engine::go::calls::Property;
use crate::engine::go::extract::{named_children, text};
use crate::engine::js_ts::extract::{Kind, Location};
use crate::engine::js_ts::extras::natural_qn;
use crate::engine::js_ts::syntax as sx;
use crate::engine::merge::registry::last_part;
use crate::engine::merge::Label;

const CONSTRUCTOR: &str = "constructor";
const REQUIRE: &str = "require";
/// What the language's own functions are named under (`cs.BUILTIN_PREFIX`).
const BUILTINS: &str = "builtin.";
/// `cs.HeuristicKind.OTHER`.
const OTHER: &str = "other";
/// What a call on an element holds in its name: `items[0].render`.
const INDEX: char = '[';
/// The functions of the language a call can name
/// (`cs.JS_BUILTIN_PATTERNS`).
const BUILTIN_CALLS: [&str; 39] = [
    "Object.create",
    "Object.keys",
    "Object.values",
    "Object.entries",
    "Object.assign",
    "Object.freeze",
    "Object.seal",
    "Object.defineProperty",
    "Object.getPrototypeOf",
    "Object.setPrototypeOf",
    "Array.from",
    "Array.of",
    "Array.isArray",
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
    "console.log",
    "console.error",
    "console.warn",
    "console.info",
    "console.debug",
    "JSON.parse",
    "JSON.stringify",
    "Math.random",
    "Math.floor",
    "Math.ceil",
    "Math.round",
    "Math.abs",
    "Math.max",
    "Math.min",
    "Date.now",
    "Date.parse",
];
/// The members every function has (`cs.JS_FUNCTION_PROTOTYPE_SUFFIXES`).
const ON_FUNCTIONS: [&str; 3] = [".bind", ".call", ".apply"];

/// The properties of an edge, in the order Python sets them.
pub type Properties = Vec<(&'static str, Property)>;

/// A relationship written from a caller: its type, the label and qualified
/// name of what it reaches, and its properties.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Edge {
    pub rel_type: &'static str,
    pub label: &'static str,
    pub target: String,
    pub properties: Properties,
}

/// What a call, or a whole caller, writes: its edges, in order, and the names
/// it leaves for a file that defines them later (`_note_unresolved`).
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct CallEdges {
    pub edges: Vec<Edge>,
    pub unresolved: Vec<String>,
}

/// A definition with its label.
pub type Target = (Label, String);

/// `node_site_properties`: from where to where a site is.
pub(super) fn span_properties(start: Point, end: Point) -> Properties {
    vec![
        (KEY_LINE, Property::Number(start.row + 1)),
        (KEY_COL, Property::Number(start.column)),
        (KEY_END_LINE, Property::Number(end.row + 1)),
        (KEY_END_COL, Property::Number(end.column)),
    ]
}

/// `call_site_properties`: where what writes an edge stands, a call from the
/// name of the member it calls when it calls one, and what it passes.
fn site_properties(site: Node<'_>) -> Properties {
    let member = site
        .child_by_field_name(sx::FIELD_FUNCTION)
        .and_then(|callee| callee.child_by_field_name(sx::FIELD_PROPERTY));
    let start = member.map_or(site.start_position(), |name| name.start_position());
    let mut properties = span_properties(start, site.end_position());
    if let Some(arguments) = site.child_by_field_name(sx::FIELD_ARGUMENTS) {
        let passed = named_children(arguments);
        properties.push((KEY_ARG_COUNT, Property::Number(passed.len())));
        properties.push((KEY_KWARG_NAMES, Property::List(Vec::new())));
        // A tagged template passes its strings and one value for each
        // substitution; how many `...rest` stands for is not written.
        let is_uncounted = arguments.kind() == sx::TEMPLATE_STRING
            || passed.iter().any(|one| one.kind() == sx::SPREAD_ELEMENT);
        if is_uncounted {
            properties.push((KEY_SPREAD_ARGS, Property::Bool(true)));
        }
    }
    properties
}

/// How sure the edge to a target is (`_emit_rel`, `_add_evidence`).
pub(super) fn certainty(verdict: &Verdict, target: &str) -> Properties {
    let label = |text: &str| Property::Text(text.to_owned());
    let mut properties = vec![(KEY_RESOLUTION, label(verdict.resolution()))];
    let kind = match verdict {
        Verdict::Exact | Verdict::Overload => return properties,
        Verdict::Guess => OTHER,
        Verdict::Name {
            target: winner,
            candidates,
        } if winner == target => {
            properties.push((KEY_CANDIDATES, Property::Number(*candidates)));
            if *candidates == 1 {
                UNIQUE_NAME
            } else {
                RANKED
            }
        }
        Verdict::Name { .. } => REDIRECTED,
        Verdict::ModuleMember | Verdict::WildcardImport | Verdict::ReceiverName => {
            verdict.clone().named().0
        }
    };
    properties.push((KEY_HEURISTIC_KIND, label(kind)));
    properties
}

/// What a caller writes: its calls, one after another, and what it refers to
/// (`passed`).
pub struct Writing<'r, 'c, 'q, 't> {
    pub(super) resolver: &'r Resolver<'c, 't>,
    pub(super) scene: &'r Scene<'q, 't>,
    /// The call being written; before the first one, the caller.
    pub(super) call: Node<'t>,
    /// Where the next edge stands (`_site_node`).
    pub(super) site: Node<'t>,
    /// How sure the next edge is (`_resolution`).
    pub(super) verdict: Verdict,
    /// What the caller hands on, where a whole file is walked.
    pub(super) flow: Option<CallerFlow<'r, 'c, 't>>,
    /// The targets of the edges not written but handed back
    /// (`referred_by`), while there are such.
    diverted: Option<Vec<(Target, Verdict)>>,
    out: CallEdges,
}

impl<'c, 't> Resolver<'c, 't> {
    /// What a call of the caller writes; None when a re-export lookup gave up
    /// on the way.
    pub fn call_edges(&self, scene: &Scene<'_, 't>, call: Node<'t>) -> Option<CallEdges> {
        self.typer.gave_up();
        let mut writing = Writing::new(self, scene);
        writing.call(call);
        (!self.typer.gave_up()).then_some(writing.out)
    }
}

impl<'r, 'c, 'q, 't> Writing<'r, 'c, 'q, 't> {
    pub fn new(
        resolver: &'r Resolver<'c, 't>,
        scene: &'r Scene<'q, 't>,
    ) -> Writing<'r, 'c, 'q, 't> {
        Writing {
            resolver,
            scene,
            call: scene.node,
            site: scene.node,
            verdict: Verdict::Exact,
            flow: None,
            diverted: None,
            out: CallEdges::default(),
        }
    }

    /// What has been written.
    pub fn written(self) -> CallEdges {
        self.out
    }

    /// `_emit_js_ts_getter_read`: a reference to an accessor where it is run.
    pub fn accessed(&mut self, access: &Access<'t>) {
        self.at(access.node, |writing| {
            writing.verdict = if access.is_overload {
                Verdict::Overload
            } else {
                Verdict::Exact
            };
            writing.edge(REFERENCES, access.label, &access.target);
        });
    }

    /// `_site_scoped`: what is written at a node of its own, before the rest
    /// goes on where it was.
    pub(super) fn at(&mut self, site: Node<'t>, write: impl FnOnce(&mut Self)) {
        let before = (self.site, self.verdict.clone());
        self.site = site;
        write(self);
        (self.site, self.verdict) = before;
    }

    /// `_preserves_verdict`: what looks names up on the side, and leaves the
    /// resolver's verdict on the call as it was.
    pub(super) fn keeping_verdict(&mut self, write: impl FnOnce(&mut Self)) {
        let resolver = self.resolver;
        let verdict = resolver.verdict.borrow().clone();
        let bound = resolver.bound.borrow().clone();
        write(self);
        resolver.verdict.replace(verdict);
        resolver.bound.replace(bound);
    }

    /// The functions a value refers to, each with how sure it is, for whoever
    /// writes the edges elsewhere (`_passed_callback_recorder`).
    pub(super) fn referred_by(&mut self, value: Node<'t>) -> Vec<(Target, Verdict)> {
        self.diverted = Some(Vec::new());
        self.refer(value, false);
        self.diverted.take().unwrap_or_default()
    }

    /// `_ingest_call_node`.
    pub fn call(&mut self, call: Node<'t>) {
        if exceeds_receiver_chain_cap(call) {
            return;
        }
        self.resolver.verdict.take();
        self.resolver.bound.take();
        self.call = call;
        self.site = call;
        self.verdict = Verdict::Exact;
        let name = self.resolver.typer.call_name(call);
        let mut name = name.filter(|name| !name.is_empty());
        if let Some(name) = &name {
            self.named_in_a_string(name);
        }
        if call.kind() == sx::CALL_EXPRESSION {
            self.inline_arguments();
            name = self.by_shape(name);
        }
        if self.compiled_call(name.as_deref()) || self.dynamic_call(name.as_deref()) {
            return;
        }
        match name {
            Some(name) => self.named_call(&name),
            None => self.passed_arguments(),
        }
    }

    /// `_emit_string_call_edges`: what a call of a dispatcher the project
    /// declares names in a string.
    fn named_in_a_string(&mut self, name: &str) {
        let strings = &self.view().facts.strings;
        if strings.is_empty() {
            return;
        }
        for target in strings.targets(self.call, name, self.resolver.typer.source()) {
            let label = if target.is_method {
                Label::Method
            } else {
                Label::Function
            };
            self.edge(CALLS, label, &target.qualified_name);
        }
    }

    /// `_ingest_frontend_call`: what the TypeScript compiler says the call
    /// reaches; whether it was asked and knew.
    fn compiled_call(&mut self, name: Option<&str>) -> bool {
        let typer = self.resolver.typer;
        let target = match typer.compiler_call(self.call) {
            None => return false,
            Some(None) => {
                // Outside the project, so no member of the class either.
                self.unresolved("");
                return true;
            }
            Some(Some(target)) => target,
        };
        let (_, reached) = target;
        let written = name.unwrap_or(reached);
        self.member_call(written, true);
        self.resolver.bound.replace(Some(reached.clone()));
        self.resolved(written, target.clone());
        if name.is_some_and(|name| name.contains(DOT)) {
            self.reach_twins(reached);
            self.runtime_member(reached);
        }
        true
    }

    /// `_ingest_ts_member_call`: the functions the compiler saw a member
    /// hold that a type only declares; whether there are any. Of a call with
    /// an edge to the declaration, the methods are found from there.
    fn member_call(&mut self, name: &str, is_declared: bool) -> bool {
        let resolver = self.resolver;
        let held = resolver.typer.compiler_members(self.call).iter();
        let functions: Vec<&Target> = held
            .filter(|(label, _)| !is_declared || *label == Label::Function)
            .collect();
        if functions.is_empty() {
            return false;
        }
        // The name chose one namesake, or none. A file that gives the member
        // another function is no dependent of this one, so the name waits.
        self.waits(name);
        self.keeping_verdict(|writing| {
            for function in functions {
                resolver.verdict.replace(Verdict::Overload);
                resolver.bound.replace(Some(function.1.clone()));
                writing.resolved(name, function.clone());
            }
        });
        true
    }

    /// `_emit_ts_runtime_member`: the compiler names the interface a factory
    /// declares; where every return constructs one class, its member runs.
    fn runtime_member(&mut self, reached: &str) {
        let resolver = self.resolver;
        if self.view().label(holder_of(reached)) != Some(Label::Interface) {
            return;
        }
        let runs = || {
            let callee = self
                .call
                .child_by_field_name(sx::FIELD_FUNCTION)
                .filter(|callee| callee.kind() == sx::MEMBER_EXPRESSION)?;
            let receiver = callee
                .child_by_field_name(sx::FIELD_OBJECT)
                .filter(|receiver| receiver.kind() == sx::IDENTIFIER)?;
            let class = resolver.typer.named_value_class(receiver, 0)?;
            resolver.declared_member(&class, callee)
        };
        if let Some(target) = runs() {
            self.edge(CALLS, self.label(&target), &target);
        }
    }

    /// `_ingest_dynamic_import_call`: a member of a module loaded where it
    /// is called; whether the call is one. A module outside the project owns
    /// its member too: no namesake in the project is meant.
    fn dynamic_call(&mut self, name: Option<&str>) -> bool {
        let resolver = self.resolver;
        let Some(access) = resolver.typer.dynamic_access(self.call) else {
            return false;
        };
        let member = access
            .module
            .and_then(|module| resolver.namespace_member(module, &access.export, false));
        let target = match &access.method {
            None => member,
            Some(method) => member
                .map(|built| member_of(&built, method))
                .filter(|method| self.view().is_registered(method)),
        };
        let written = name.unwrap_or(&access.export);
        match target {
            Some(target) => {
                self.verdict = Verdict::Exact;
                self.resolved(written, (self.label(&target), target));
            }
            None => self.unresolved(written),
        }
        true
    }

    /// `_ingest_js_call_site`: what the site's own shape says the call runs,
    /// and the name it is still looked up by.
    fn by_shape(&mut self, name: Option<String>) -> Option<String> {
        let typer = self.resolver.typer;
        let bindings = self.resolver.introduced();
        let own = bindings
            .zip(name.as_deref())
            .and_then(|(bindings, name)| typer.own_name(bindings, self.call, name));
        if let Some(own) = own {
            self.landed(CALLS, own);
            return None;
        }
        let applied = bindings.and_then(|bindings| typer.applied(bindings, self.call));
        for function in applied.into_iter().chain(typer.invoked(self.call)) {
            self.landed(CALLS, function);
        }
        for function in typer.branch_callees(self.call) {
            self.landed(REFERENCES, function);
        }
        let Some(symbol) = self.resolver.symbol_members(self.call) else {
            return name;
        };
        let rel_type = if symbol.is_known { CALLS } else { REFERENCES };
        for (label, target) in symbol.targets {
            for (variant, _) in self.view().variants(&target) {
                self.edge(rel_type, label, variant);
            }
        }
        None
    }

    /// A name a file may define later; none where a lookup gave up, which
    /// costs the caller the rest of what it writes.
    fn waits(&mut self, name: &str) {
        if !self.resolver.typer.is_giving_up() {
            self.out.unresolved.push(name.to_owned());
        }
    }

    /// An edge to a function by where it is registered.
    pub(super) fn landed(&mut self, rel_type: &'static str, function: &Location) {
        self.edge(rel_type, function_label(function), &function.qualified_name);
    }

    /// `_ingest_call_with_types`.
    fn named_call(&mut self, name: &str) {
        let types = self.resolver.types_at(self.scene, self.call, name);
        let callee = self.callee(name, &types);
        let is_declared = callee.is_some() && !self.resolver.is_guessing();
        if self.member_call(name, is_declared) && !is_declared {
            return;
        }
        match callee {
            Some(callee) => self.resolved(name, callee),
            None => self.unresolved(name),
        }
    }

    /// What the name resolves to, as the call site bears it out; for a name
    /// a factory of the project built, only what that handed back.
    fn callee(&mut self, name: &str, types: &Types) -> Option<Target> {
        let (resolver, scene, call) = (self.resolver, self.scene, self.call);
        let factory = resolver.typer.module_factory(call, name);
        let mut found = match &factory {
            Some(factory) => resolver.typer.built_function(factory),
            None => {
                let found = resolver.target(scene.site(name, types, call.start_byte()));
                resolver.judged(scene, call, name, found)
            }
        };
        if found.is_none() && factory.is_none() {
            found = builtin(name);
            if found.is_none() && !name.contains(DOT) {
                self.factory_call(name);
            }
        }
        if name.contains(INDEX) {
            found = resolver.element_callee(scene, call, types, found);
        }
        let found = resolver.generic_callee(scene, call, name, found)?;
        Some((self.label(&found), found))
    }

    /// The label a definition is written under; a builtin's member is no
    /// definition of the graph.
    pub(super) fn label(&self, qualified_name: &str) -> Label {
        self.view().label(qualified_name).unwrap_or(Label::Function)
    }

    pub(super) fn view(&self) -> &'c super::view::View<'c> {
        self.resolver.view()
    }

    /// `_emit_rel`: an edge from the caller, as sure as `verdict` says.
    pub(super) fn edge(&mut self, rel_type: &'static str, label: Label, target: &str) {
        let label = self.view().own_label(label, target);
        if let Some(diverted) = &mut self.diverted {
            diverted.push(((label, target.to_owned()), self.verdict.clone()));
            return;
        }
        let rel_type = if rel_type == CALLS && label == Label::Class {
            INSTANTIATES
        } else {
            rel_type
        };
        self.labelled(rel_type, label.name(), target);
    }

    /// The same under a label no registered definition has, a module's.
    pub(super) fn labelled(&mut self, rel_type: &'static str, label: &'static str, target: &str) {
        if self.resolver.typer.is_giving_up() {
            return;
        }
        let mut properties = site_properties(self.site);
        properties.extend(certainty(&self.verdict, target));
        self.out.edges.push(Edge {
            rel_type,
            label,
            target: target.to_owned(),
            properties,
        });
    }

    /// `_ingest_unresolved_call`: a call of the class's own member still runs
    /// it, whatever its name resolves to, and what the call passes is handed
    /// over all the same.
    pub(super) fn unresolved(&mut self, name: &str) {
        self.dispatched(name);
        self.passed_arguments();
    }

    /// `_ingest_resolved_call`.
    pub(super) fn resolved(&mut self, name: &str, callee: Target) {
        let (label, target) = self.of_own_family(callee);
        if target.starts_with(BUILTINS) {
            self.passed_arguments();
            return;
        }
        // `_defined_qn`: of definitions that share the name, the first's
        // parameters are what the call hands its arguments to.
        let first = self.view().variants(&target).first().map(|(name, _)| *name);
        let defined = first.unwrap_or(&target).to_owned();
        self.hand_over(&defined);
        self.passed_arguments();
        self.dispatched(name);
        self.callbacks(label, &defined);
        let constructed = if label == Label::Class {
            self.constructed(&target)
        } else {
            Some((label, target))
        };
        let Some((label, target)) = constructed else {
            return;
        };
        self.reach(name, label, &target);
        self.fan_out(name, label, &target);
    }

    /// `_own_family_callee`: another language's definition can hold the name;
    /// the call means its own family's.
    fn of_own_family(&self, (label, target): Target) -> Target {
        let variants = self.view().variants(&target);
        let own = match variants.first() {
            Some((first, _)) if variants.iter().all(|(name, _)| *name != target) => {
                self.view().label(first)
            }
            _ => None,
        };
        (own.unwrap_or(label), target)
    }

    /// `_emit_js_this_dispatch`: `this.run()` runs the class's own or
    /// inherited `run`, or a subclass's where there is one.
    fn dispatched(&mut self, name: &str) {
        let Some(member) = name.strip_prefix(THIS_PREFIX) else {
            return;
        };
        let Some(class) = self.scene.class_context else {
            return;
        };
        let typer = self.resolver.typer;
        if member.is_empty() || member.contains(DOT) || !typer.this_is_of_member(self.call) {
            return;
        }
        let is_static = typer.is_in_static_member(self.call);
        for (label, target) in self.dispatch_targets(class, member) {
            for (variant, _) in self.view().variants(&target) {
                if typer.is_static_member_named(variant) == is_static {
                    self.edge(CALLS, label, variant);
                }
            }
        }
    }

    /// `self_dispatch_targets`: the member of the class or one above it, and
    /// each override below, but an `abstract` one, which never runs.
    fn dispatch_targets(&self, class: &str, member: &str) -> BTreeSet<Target> {
        let view = self.view();
        let typer = self.resolver.typer;
        let runs = |name: &String| !view.marks_of(name).is_abstract;
        let mut targets: BTreeSet<Target> = BTreeSet::new();
        let mut add = |name: String| {
            if let Some(label) = view.label(&name).filter(|label| *label != Label::Class) {
                targets.insert((label, name));
            }
        };
        if let Some(own) = typer.member_by_order(class, member).filter(runs) {
            add(own);
        }
        for below in typer.classes_below(class).into_iter().flatten() {
            let own = member_of(below, member);
            if view.is_registered(&own) && runs(&own) {
                add(own);
            }
        }
        targets
    }

    /// `_redirect_construction`: the class is built, and its constructor is
    /// what the call runs. Several classes of the name are each built by
    /// their own.
    fn constructed(&mut self, class: &str) -> Option<Target> {
        let view = self.view();
        let variants: Vec<&str> = view
            .variants(class)
            .into_iter()
            .map(|(name, _)| name)
            .collect();
        self.verdict = self.shared(variants.len());
        let is_class = |name: &&str| view.label(name).is_none_or(|label| label == Label::Class);
        let classes: Vec<&str> = variants.into_iter().filter(is_class).collect();
        for variant in &classes {
            self.edge(INSTANTIATES, Label::Class, variant);
        }
        let mut constructors: Vec<String> = Vec::new();
        for variant in classes {
            let own = member_of(variant, CONSTRUCTOR);
            if view.is_registered(&own) && !constructors.contains(&own) {
                constructors.push(own);
            }
        }
        if constructors.len() < 2 {
            return constructors.pop().map(|own| (Label::Method, own));
        }
        self.verdict = Verdict::Overload;
        for constructor in constructors {
            for (variant, _) in view.variants(&constructor) {
                self.edge(CALLS, Label::Method, variant);
            }
        }
        None
    }

    /// How sure each of `count` targets is: one of several is an overload.
    pub(super) fn shared(&self, count: usize) -> Verdict {
        if count > 1 {
            Verdict::Overload
        } else {
            self.resolver.verdict.borrow().clone()
        }
    }

    /// `_emit_resolved_callee_targets`: a CALLS to each definition of the
    /// name the call can reach.
    fn reach(&mut self, name: &str, label: Label, target: &str) {
        let targets = self.targets(name, target);
        self.verdict = self.shared(targets.len());
        for target in targets {
            // Of what shares a name, a class or a type is not called.
            match self.view().label(target) {
                None => self.edge(CALLS, label, target),
                Some(own @ (Label::Function | Label::Method)) => self.edge(CALLS, own, target),
                Some(_) => {}
            }
        }
    }

    fn targets<'n>(&self, name: &str, target: &'n str) -> Vec<&'n str>
    where
        'c: 'n,
    {
        if self.resolver.bound.borrow().as_deref() == Some(target) {
            // A binding named this one, not each definition of its name.
            return vec![target];
        }
        let mut targets = self.lexical_targets(name, self.view().variants(target));
        if targets.len() > 1 {
            self.keep_side(name, target, &mut targets);
        }
        targets.into_iter().map(|(name, _)| name).collect()
    }

    /// `lexical_call_targets`: a bare name means a declaration, not a member
    /// an object holds under it; in a named function expression it means
    /// that expression.
    fn lexical_targets<'n>(
        &self,
        name: &str,
        targets: Vec<(&'n str, Marks)>,
    ) -> Vec<(&'n str, Marks)> {
        if targets.len() < 2 || name.contains(DOT) {
            return targets;
        }
        let caller = self.scene.qualified_name;
        let calls_itself = self.view().marks_of(caller).is_body_scoped
            && targets.iter().any(|(target, _)| *target == caller)
            && last_part(natural_qn(caller)) == name;
        let kept = |keeps: fn(&Marks) -> bool| -> Vec<(&'n str, Marks)> {
            targets
                .iter()
                .filter(|(_, marks)| keeps(marks))
                .copied()
                .collect()
        };
        if calls_itself {
            return kept(|marks| marks.is_body_scoped);
        }
        if self.resolver.imported(name).is_some() {
            return targets;
        }
        let bound = kept(|marks| !marks.is_object_member);
        if bound.is_empty() {
            targets
        } else {
            bound
        }
    }

    /// `_js_method_variants`: of a class's static and instance members of one
    /// name, those of the side the receiver is on, where that is known.
    fn keep_side(&self, name: &str, callee: &str, targets: &mut Vec<(&str, Marks)>) {
        let is_one_sided = targets
            .iter()
            .all(|(_, marks)| marks.is_static == targets[0].1.is_static);
        if is_one_sided {
            return;
        }
        let member = self
            .call
            .child_by_field_name(sx::FIELD_FUNCTION)
            .filter(|callee| callee.kind() == sx::MEMBER_EXPRESSION);
        let Some(member) = member else {
            return;
        };
        let types = self.resolver.types_at(self.scene, self.call, name);
        if let Some(is_static) = self.receiver_side(member, callee, &types) {
            targets.retain(|(_, marks)| marks.is_static == is_static);
        }
    }

    /// `_js_method_static_side`: whether the receiver is the class itself;
    /// None where nothing says.
    fn receiver_side(&self, member: Node<'t>, callee: &str, types: &Types) -> Option<bool> {
        let typer = self.resolver.typer;
        let receiver = match receiver_of(member) {
            Receiver::Cast(_) => return Some(false),
            Receiver::Unknown => return cast_type(member).map(|_| false),
            Receiver::Value(receiver) => receiver,
        };
        let side = match receiver.kind() {
            sx::THIS => typer.this_side(member),
            sx::IDENTIFIER => {
                let written = name_of(receiver, typer.source())?;
                let held = types.get(&written);
                typer
                    .type_named(held.unwrap_or(&written))
                    .map(|_| held.is_none())
            }
            _ => None,
        };
        match side {
            Some(true) if self.is_shadowed(receiver) => return None,
            Some(is_static) => return Some(is_static),
            None => {}
        }
        if cast_type(member).is_some() {
            return Some(false);
        }
        match receiver.kind() {
            sx::NEW_EXPRESSION => Some(false),
            // The chain's lookup knew whether the call before it handed back
            // the class or an instance.
            sx::CALL_EXPRESSION => Some(self.view().marks_of(callee).is_static),
            sx::MEMBER_EXPRESSION => self.is_imported_class(receiver).then_some(true),
            sx::SUPER => Some(typer.is_in_static_member(member)),
            _ => None,
        }
    }

    /// `_js_identifier_receiver_shadowed`: whether a parameter or a local
    /// holds the name where it is read, but for the import itself and a
    /// class expression of it.
    fn is_shadowed(&self, receiver: Node<'t>) -> bool {
        let typer = self.resolver.typer;
        let source = typer.source();
        if receiver.kind() != sx::IDENTIFIER {
            return false;
        }
        let name = text(receiver, source);
        let Some((_, given)) = introduction_at(typer.file, receiver, &name) else {
            return false;
        };
        let value = match given {
            Given::Value(value) if value.kind() == sx::CLASS => return false,
            Given::Value(value) | Given::Part(value) => value,
            Given::Argument(_) | Given::Unknown => return true,
        };
        let is_import = value.kind() == sx::CALL_EXPRESSION
            && self.resolver.imported(&name).is_some()
            && field_text(value, sx::FIELD_FUNCTION, source).as_deref() == Some(REQUIRE);
        !is_import
    }

    /// `_js_member_is_imported_class`: whether `ns.Child` names a class.
    fn is_imported_class(&self, receiver: Node<'t>) -> bool {
        let is_shadowed = receiver
            .child_by_field_name(sx::FIELD_OBJECT)
            .is_some_and(|root| self.is_shadowed(root));
        !is_shadowed
            && self
                .resolver
                .namespaced_class(&text(receiver, self.resolver.typer.source()))
                .is_some()
    }

    /// `_emit_callee_fanouts`: what the callee runs besides itself.
    fn fan_out(&mut self, name: &str, label: Label, target: &str) {
        if label == Label::Method {
            if let Some(runs) = self.sole_implementation(target) {
                let label = self.view().label(&runs).unwrap_or(Label::Method);
                for (variant, _) in self.view().variants(&runs) {
                    self.edge(CALLS, label, variant);
                }
            }
        }
        let is_bound = self.resolver.bound.borrow().as_deref() == Some(target);
        if name.contains(DOT) && matches!(label, Label::Function | Label::Method) && !is_bound {
            self.reach_twins(target);
        }
    }

    /// `interface_sole_impl_targets`: the member that runs for an interface's
    /// when one class alone implements it.
    fn sole_implementation(&self, target: &str) -> Option<String> {
        let head = target.split('(').next().unwrap_or(target);
        let owner = &head[..head.rfind(DOT)?];
        let class = self.view().sole_implementer(owner)?;
        self.resolver
            .typer
            .member(class, &target[owner.len() + DOT.len_utf8()..])
    }

    /// `_emit_js_member_twins`: `View.prototype.lookup = function lookup() {}`
    /// is registered as the class's member and by the function's own name.
    pub(super) fn reach_twins(&mut self, target: &str) {
        let view = self.view();
        let leaf = last_part(natural_qn(target));
        let twins: BTreeSet<Target> = view
            .same_definition(target)
            .filter(|twin| last_part(natural_qn(twin)) == leaf)
            .filter_map(|twin| Some((view.label(twin)?, twin.to_owned())))
            .filter(|(label, _)| matches!(label, Label::Function | Label::Method))
            .collect();
        for (label, twin) in twins {
            self.edge(CALLS, label, &twin);
        }
    }
}

/// The label a function or a method is registered under.
pub(super) fn function_label(function: &Location) -> Label {
    match function.kind {
        Kind::Method => Label::Method,
        _ => Label::Function,
    }
}

/// `resolve_builtin_call`: the language's own function a name that resolves
/// to nothing calls.
fn builtin(name: &str) -> Option<String> {
    let is_builtin =
        BUILTIN_CALLS.contains(&name) || ON_FUNCTIONS.iter().any(|on| name.ends_with(on));
    is_builtin.then(|| format!("{BUILTINS}{name}"))
}
