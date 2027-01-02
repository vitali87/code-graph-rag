//! What a whole Python file writes (`_process_calls_in_file` in
//! `codebase_rag/parsers/call_processor.py`): which functions, methods and
//! classes of it are callers, which of its calls each makes, the types of
//! their variables, and what the module writes when it is loaded: its
//! decorators, its tables and the other names its classes give their methods.

use std::cell::RefCell;
use std::collections::{BTreeMap, BTreeSet, HashMap, HashSet};
use std::rc::Rc;

use super::body::Body;
use super::callbacks::{Asked, Handed, Recorder};
use super::dispatch::INIT;
use super::edges::{Edge, Writing};
use super::imported::CALL_METHOD;
use super::io::Listed;
use super::resolver::Resolver;
use super::text::{head_and_rest, joined, DOT};
use super::{Callees, Told, Verdict};
use crate::engine::callable_flow::Place;
use crate::engine::go::calls::walk::{CALLS, KEY_RESOLUTION, MODULE, REFERENCES};
use crate::engine::go::calls::Property;
use crate::engine::io_callers::IoCaller;
use crate::engine::merge::Label;
use crate::engine::py::aliases::references;
use crate::engine::py::constructors::{constructors, Constructor};
use crate::engine::py::linked::Placed;
use crate::engine::py::syntax as py;
use crate::engine::py::types::annotations::is_identifier;
use crate::engine::py::types::files::File;
use crate::engine::py::types::infer::{Infer, Opened};
use crate::engine::py::types::scopes::{bindings_in, parameter_names};
use crate::engine::py::types::syntax_node::Syn;
use crate::engine::py::types::Types;
use crate::trees::interface::Invoked;

const DEFINITIONS: [&str; 2] = [py::FUNCTION_DEFINITION, py::CLASS_DEFINITION];
const NAMES: [&str; 2] = [py::IDENTIFIER, py::ATTRIBUTE];
/// How many calls a chain of them may have before no call of it is read
/// (`cs.MAX_RECEIVER_CHAIN_HOPS`), and how far its first receiver is looked
/// for.
const LONGEST_CHAIN: usize = 64;
const CHAIN_STEPS: usize = LONGEST_CHAIN * 8;
const KEY_VIA: &str = "via";
const KEY_REQUESTED_AS: &str = "requested_as";
/// What says that pytest makes the call (`cs.PYTEST_INJECTION`).
const FIXTURE: &str = "fixture";
/// Before the name of a fixture that none has yet
/// (`cs.PYTEST_WAITING_PREFIX`).
const AWAITED_FIXTURE: &str = "fixture:";

/// What one caller writes, by its label and its qualified name.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Written {
    pub label: &'static str,
    pub qualified_name: String,
    pub edges: Vec<Edge>,
}

/// What one file's calls write, and what the run keeps of them: for its edges
/// to other files, and for the next run, which may read this one again for
/// what another file changes.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct FileCalls {
    /// What its callers write, each in the call pass's order.
    pub callers: Vec<Written>,
    /// The names that a file not there yet may define (`note_unresolved`).
    pub awaited: BTreeSet<String>,
    /// The members it calls that no class of their receiver defines
    /// (`field_call_names_for`).
    pub missed: BTreeSet<String>,
    /// What each class of it keeps of what it is made with
    /// (`ctor_class_details`).
    pub constructors: BTreeMap<String, Constructor>,
    /// The classes it makes with a function, and the place it gives that at
    /// (`raw_field_sites_for`).
    pub made_with: Vec<(String, Place)>,
    /// Its callers as the I/O group's walks take them, where one of those
    /// edges is captured.
    pub io: Vec<IoCaller>,
}

/// What a type checker says of a file's calls, by the row and the column of
/// the name called, with that name.
pub type Answers = HashMap<(usize, usize), (String, Told)>;

/// `_python_callee_name_node`: the name that `call` calls.
fn called_name(call: Syn<'_>) -> Option<Syn<'_>> {
    let called = call.field(py::FIELD_FUNCTION)?;
    match called.kind() {
        py::IDENTIFIER => Some(called),
        py::ATTRIBUTE => called.field(py::FIELD_ATTRIBUTE),
        _ => None,
    }
}

/// A function, a method or the module, as the call pass takes it.
struct Caller<'f> {
    node: Syn<'f>,
    label: &'static str,
    qualified_name: String,
    class: Option<String>,
    /// The parameters it calls, and where.
    invoked: &'f [Invoked],
}

/// The nodes of a file that the call pass reads.
struct Nodes<'f> {
    functions: Vec<Syn<'f>>,
    classes: Vec<Syn<'f>>,
    /// The calls of each function's body and of the module, by the function.
    calls: HashMap<Option<usize>, Vec<Syn<'f>>>,
}

/// Whether the call that stands in an annotation never runs: that of a
/// variable of a function (`unrun_annotation_spans`).
fn is_unrun(annotation: Syn<'_>) -> bool {
    let assignment = annotation.parent().filter(|outer| outer.is(py::ASSIGNMENT));
    let mut around = assignment.into_iter().flat_map(Syn::around);
    let scope = around.find(|outer| outer.one_of(&DEFINITIONS));
    scope.is_some_and(|scope| scope.is(py::FUNCTION_DEFINITION))
}

impl<'f> Nodes<'f> {
    fn of(root: Syn<'f>) -> Self {
        let mut nodes = Nodes {
            functions: Vec::new(),
            classes: Vec::new(),
            calls: HashMap::new(),
        };
        // Each node with the function whose body it is in.
        let mut pending = vec![(root, None)];
        while let Some((node, function)) = pending.pop() {
            match node.kind() {
                py::FUNCTION_DEFINITION => nodes.functions.push(node),
                py::CLASS_DEFINITION => nodes.classes.push(node),
                py::CALL => nodes.calls.entry(function).or_default().push(node),
                // What stands in one that never runs is no call of anyone.
                py::TYPE if function.is_some() && is_unrun(node) => continue,
                _ => {}
            }
            let is_function = node.is(py::FUNCTION_DEFINITION);
            let body = is_function.then(|| node.field(py::FIELD_BODY)).flatten();
            let children = node.children().into_iter().rev();
            pending.extend(children.map(|child| {
                let owner = if body == Some(child) {
                    Some(node.id())
                } else {
                    function
                };
                (child, owner)
            }));
        }
        // `sorted_captures`: in `make().run()` the inner call comes first.
        let place = |node: &Syn<'f>| (node.start(), node.end());
        nodes.functions.sort_by_key(place);
        nodes.classes.sort_by_key(place);
        for calls in nodes.calls.values_mut() {
            calls.sort_by_key(place);
        }
        nodes
    }
}

/// `_exceeds_receiver_chain_cap`: whether `call` ends a chain of too many.
fn ends_long_chain(call: Syn<'_>) -> bool {
    let mut node = call.node;
    let mut calls = 0;
    for _ in 0..CHAIN_STEPS {
        let Some(first) = node.child(0) else {
            return false;
        };
        node = first;
        if node.kind() == py::CALL {
            calls += 1;
            if calls >= LONGEST_CHAIN {
                return true;
            }
        }
    }
    false
}

fn name_of(definition: Syn<'_>) -> Option<String> {
    let name = definition.name()?.into_owned();
    (!name.is_empty()).then_some(name)
}

/// The name of a definition that was not registered, by those of the
/// definitions around it.
fn natural_name(definition: Syn<'_>, name: &str, module_qn: &str) -> String {
    let around = definition
        .around()
        .filter(|outer| outer.one_of(&DEFINITIONS));
    let mut names: Vec<String> = around.filter_map(name_of).collect();
    names.reverse();
    names.push(name.to_owned());
    joined(module_qn, &names.join("."))
}

/// `type_scope_depth`: how many functions out from `caller` the type of its
/// variable `name` is written.
fn type_depth(caller: Syn<'_>, name: &str) -> usize {
    let mut depth = 0;
    for scope in std::iter::once(caller).chain(caller.around()) {
        if scope != caller && !scope.is(py::FUNCTION_DEFINITION) {
            continue;
        }
        let facts = scope.facts();
        if facts.binds(name) {
            return depth;
        }
        let further = usize::from(!scope.is(py::CLASS_DEFINITION));
        if facts.takes(name) {
            return depth + further;
        }
        depth += further;
    }
    0
}

/// `_enclosing_function`.
fn function_around(node: Syn<'_>) -> Option<Syn<'_>> {
    let mut around = node.around();
    around.find(|outer| outer.is(py::FUNCTION_DEFINITION))
}

fn class_around(node: Syn<'_>) -> Option<Syn<'_>> {
    let mut around = node.around();
    around.find(|outer| outer.is(py::CLASS_DEFINITION))
}

/// `_python_class_context`: the class whose `self` the function `scope` sees,
/// where that of `caller`, in it, is `class`.
fn class_seen_by<'f>(scope: Syn<'f>, caller: Syn<'f>, class: Option<&str>) -> Option<String> {
    let target = class_around(scope)?;
    let mut qualified_name = class?;
    let nearest = class_around(caller)?;
    for node in std::iter::once(nearest).chain(nearest.around()) {
        if node == target {
            return Some(qualified_name.to_owned());
        }
        if node.one_of(&DEFINITIONS) {
            let (around, leaf) = qualified_name.rsplit_once(DOT)?;
            if !node.name().is_some_and(|name| name == leaf) {
                return None;
            }
            qualified_name = around;
        }
    }
    None
}

/// `own_scope_names`: every name that `function` binds or declares itself.
fn own_names(function: Syn<'_>) -> HashSet<String> {
    let facts = function.facts();
    let bound = facts.conditional.iter().map(|(name, _)| name);
    let names = facts.params.iter().chain(&facts.plain).chain(bound);
    names.chain(&facts.declared).cloned().collect()
}

/// `names_bound_more_than_once`, a parameter counting as one place.
fn names_bound_twice(function: Syn<'_>) -> HashSet<String> {
    let bound = bindings_in(function).into_iter();
    let bound = bound.map(|(_, name)| name.text().into_owned());
    let mut seen = HashSet::new();
    let names = parameter_names(function).into_iter().chain(bound);
    names
        .filter(|name| !name.is_empty() && !seen.insert(name.clone()))
        .collect()
}

/// The types of a function's variables, None for one that several places
/// bind.
type Lent = Rc<BTreeMap<String, Option<String>>>;

/// One file whose callers are read.
struct Reading<'f, 'r> {
    callees: &'f Callees<'f>,
    infer: &'f Infer<'f>,
    module_qn: &'f str,
    places: Option<&'f HashMap<(usize, usize), Placed>>,
    told: &'r Answers,
    handed: RefCell<Handed>,
    asked: RefCell<Asked>,
    awaited: RefCell<BTreeSet<String>>,
    /// The types a function lends those in it, by the function and the class
    /// whose `self` it sees (`_scope_types_memo`).
    lent: RefCell<HashMap<(usize, Option<String>), Lent>>,
    /// The callers listed so far for the I/O group's walks, where those run.
    io: Option<RefCell<Vec<IoCaller>>>,
}

impl<'f> Reading<'f, '_> {
    /// `_recorded_caller`.
    fn placed(&self, function: Syn<'f>) -> Option<&'f Placed> {
        let start = function.node.start_position();
        self.places?.get(&(start.row, start.column))
    }

    /// `function`, a caller that no class holds or that is in the class
    /// `around`.
    fn caller(&self, function: Syn<'f>, around: Option<&str>) -> Option<Caller<'f>> {
        let name = name_of(function)?;
        if let Some(placed) = self.placed(function) {
            return Some(Caller {
                node: function,
                label: placed.label,
                qualified_name: placed.qualified_name.clone(),
                class: placed.class.as_deref().or(around).map(str::to_owned),
                invoked: &placed.invoked,
            });
        }
        if around.is_none() && class_around(function).is_some() {
            return None;
        }
        let mut outer = function.around();
        let outer = outer.find(|outer| outer.one_of(&DEFINITIONS));
        let is_method = outer.is_some_and(|outer| outer.is(py::CLASS_DEFINITION));
        let label = if is_method {
            Label::Method
        } else {
            Label::Function
        };
        Some(Caller {
            node: function,
            label: label.name(),
            qualified_name: natural_name(function, &name, self.module_qn),
            class: around.map(str::to_owned),
            invoked: &[],
        })
    }

    /// The callers of `nodes` in the order the call pass takes them: the
    /// functions no class holds, then each class's.
    fn callers(&self, nodes: &Nodes<'f>) -> (Vec<Caller<'f>>, Vec<Caller<'f>>) {
        // `_class_pass_owns`: a class without a name holds none, and beside an
        // unclosed bracket a function can be in a class and not in its body.
        let class_of = |function: Syn<'f>| {
            let class = class_around(function)?;
            let body = class.field(py::FIELD_BODY)?;
            let is_in_body = body.start() <= function.start() && function.end() <= body.end();
            let name = name_of(class).filter(|_| is_in_body)?;
            Some((class.id(), natural_name(class, &name, self.module_qn)))
        };
        let mut free = Vec::new();
        let mut held: HashMap<usize, Vec<Caller<'f>>> = HashMap::new();
        for function in &nodes.functions {
            match class_of(*function) {
                None => free.extend(self.caller(*function, None)),
                Some((class, name)) => {
                    let callers = held.entry(class).or_default();
                    callers.extend(self.caller(*function, Some(&name)));
                }
            }
        }
        let classes = nodes.classes.iter();
        let held = classes.flat_map(|class| held.remove(&class.id()).unwrap_or_default());
        (free, held.collect())
    }

    /// `_scope_variable_types`.
    fn lent(&self, function: Syn<'f>, class: Option<String>) -> Lent {
        let key = (function.id(), class);
        if let Some(known) = self.lent.borrow().get(&key) {
            return Rc::clone(known);
        }
        let class = key.1.as_deref();
        let types = self.infer.variable_types(function, self.module_qn, class);
        let twice = names_bound_twice(function);
        let types = types.unwrap_or_default().into_iter().map(|(name, found)| {
            let found = (!twice.contains(&name)).then_some(found);
            (name, found)
        });
        let types = Rc::new(types.collect());
        self.lent.borrow_mut().insert(key, Rc::clone(&types));
        types
    }

    /// `_captured_variable_types`: the types of what `caller` reads of the
    /// functions around it, the nearest first.
    fn captured(&self, caller: &Caller<'f>) -> Types {
        let mut captured = Types::new();
        let mut scope = function_around(caller.node);
        if scope.is_none() {
            return captured;
        }
        let mut hidden = own_names(caller.node);
        while let Some(function) = scope {
            let class = class_seen_by(function, caller.node, caller.class.as_deref());
            let lent = self.lent(function, class);
            for (name, found) in lent.iter() {
                let Some(found) = found else {
                    continue;
                };
                if !hidden.contains(head_and_rest(name).0) && !captured.contains_key(name) {
                    captured.insert(name.clone(), found.clone());
                }
            }
            hidden.extend(lent.keys().cloned());
            hidden.extend(own_names(function));
            scope = function_around(function);
        }
        captured
    }

    /// `_caller_local_types`.
    fn types(&self, caller: &Caller<'f>) -> Types {
        let class = caller.class.as_deref();
        let own = self
            .infer
            .variable_types(caller.node, self.module_qn, class);
        let mut types = self.captured(caller);
        types.extend(own.unwrap_or_default());
        self.name_local_classes(caller, &mut types);
        types
    }

    /// `_py_function_local_class_types`: the types that name a class which the
    /// caller, or a function around it, defines.
    fn name_local_classes(&self, caller: &Caller<'f>, types: &mut Types) {
        let classes = self.callees.names.classes;
        let is_class = |name: &str| classes.label(name) == Some(Label::Class.name());
        let inside = joined(self.module_qn, "");
        let scope = Some(caller.qualified_name.as_str());
        let scopes = std::iter::successors(scope, |scope| Some(scope.rsplit_once(DOT)?.0));
        let scopes = scopes.take_while(|scope| scope.starts_with(&inside));
        let scopes: Vec<&str> = scopes.filter(|scope| !is_class(scope)).collect();
        if scopes.is_empty() {
            return;
        }
        let interpreter = self.infer.view.interpreter;
        for (variable, found) in types.iter_mut() {
            if !is_identifier(found, interpreter) {
                continue;
            }
            let named: Vec<String> = scopes.iter().map(|scope| joined(scope, found)).collect();
            if !named.iter().any(|name| is_class(name)) {
                continue;
            }
            let start = type_depth(caller.node, head_and_rest(variable).0);
            if let Some(class) = named.into_iter().skip(start).find(|name| is_class(name)) {
                *found = class;
            }
        }
    }

    /// `_ingest_function_calls`: what `caller`, which makes `calls`, writes.
    fn written(
        &self,
        resolver: &mut Resolver<'f>,
        caller: &Caller<'f>,
        calls: &[Syn<'f>],
    ) -> Written {
        let types = self.types(caller);
        resolver.enter(&caller.qualified_name, caller.node);
        let name = Some(caller.qualified_name.as_str());
        let class = caller.class.as_deref().filter(|class| !class.is_empty());
        // `process_flow_for_caller` runs before the calls.
        if let Some(io) = &self.io {
            let listed = Listed {
                node: caller.node,
                label: caller.label,
                qualified_name: &caller.qualified_name,
                module_qn: self.module_qn,
                class,
                types: &types,
            };
            io.borrow_mut().push(listed.with_callees(resolver, calls));
        }
        let mut body = Body::new(resolver, caller.node, self.module_qn, name, class, &types);
        body.recorder = Some(Recorder {
            label: caller.label,
            found: &self.handed,
            asked: &self.asked,
        });
        body.note_caller(caller.invoked);
        let mut edges = self.fixtures(caller.node);
        edges.extend(body.properties());
        edges.extend(body.operators());
        edges.extend(body.references());
        for call in calls.iter().filter(|call| !ends_long_chain(**call)) {
            edges.extend(body.call(*call, self.told(*call)));
        }
        edges.extend(body.managers());
        Written {
            label: caller.label,
            qualified_name: caller.qualified_name.clone(),
            edges,
        }
    }

    /// What a type checker says of `call`.
    fn told(&self, call: Syn<'f>) -> Option<&Told> {
        if self.told.is_empty() {
            return None;
        }
        let name = called_name(call)?;
        let place = name.node.start_position();
        let (written, told) = self.told.get(&(place.row, place.column))?;
        name.spells(written).then_some(told)
    }

    /// `_emit_fixture_requests`.
    fn fixtures(&self, caller: Syn<'f>) -> Vec<Edge> {
        let uses = self.infer.fixtures_of(caller, self.module_qn);
        let missed = uses.missed.iter();
        let missed = missed.map(|name| format!("{AWAITED_FIXTURE}{name}"));
        self.awaited.borrow_mut().extend(missed);
        let requested = self.infer.requested_fixtures(&uses);
        let classes = self.callees.names.classes;
        let edges = requested.into_iter().filter_map(|(target, name)| {
            Some(Edge {
                rel_type: CALLS,
                label: classes.label(&target)?.to_owned(),
                target,
                properties: vec![
                    (KEY_VIA, Property::Text(FIXTURE.to_owned())),
                    (KEY_REQUESTED_AS, Property::Text(name)),
                    (
                        KEY_RESOLUTION,
                        Property::Text(Verdict::Exact.label().to_owned()),
                    ),
                ],
            })
        });
        edges.collect()
    }

    /// What the module writes when it is loaded, apart from its calls
    /// (`_ingest_module_scope_references`), and the functions that hold a
    /// class with other names for its methods.
    fn loaded(&self, resolver: &Resolver<'f>, root: Syn<'f>, nodes: &Nodes<'f>) -> Vec<Written> {
        let types = Types::new();
        let class = None;
        let module = Some(self.module_qn);
        let tables = Body::new(resolver, root, self.module_qn, module, class, &types);
        let body = Body::new(resolver, root, self.module_qn, None, class, &types);
        let mut edges = tables.table_references();
        edges.extend(body.stored_references());
        let definitions = nodes.functions.iter().chain(&nodes.classes);
        for definition in definitions {
            edges.extend(body.decorators(*definition));
        }
        let mut written = vec![self.by_module(edges)];
        for class in &nodes.classes {
            written.extend(self.other_names(&body, *class));
        }
        written
    }

    fn by_module(&self, edges: Vec<Edge>) -> Written {
        Written {
            label: MODULE,
            qualified_name: self.module_qn.to_owned(),
            edges,
        }
    }

    /// `_ingest_class_alias_references`: the methods that `class` gives
    /// another name, from the function around it or the module.
    fn other_names(&self, body: &Body<'f, '_>, class: Syn<'f>) -> Option<Written> {
        let block = class.field(py::FIELD_BODY)?;
        let found = references(block.node, class.file.source);
        let mut edges = Vec::new();
        for (site, method) in found {
            if let Some(placed) = self.placed(class.file.at(method)) {
                let mut writing = Writing::new(body, class.file.at(site));
                let target = (placed.label.to_owned(), placed.qualified_name.clone());
                writing.write(REFERENCES, target);
                edges.extend(writing.edges());
            }
        }
        if edges.is_empty() {
            return None;
        }
        let Some(function) = function_around(class) else {
            return Some(self.by_module(edges));
        };
        let placed = self.placed(function)?;
        Some(Written {
            label: placed.label,
            qualified_name: placed.qualified_name.clone(),
            edges,
        })
    }
}

impl<'f> Body<'f, '_> {
    /// `_ingest_decorator_calls`: the calls that the decorators of
    /// `definition` without arguments make when the module is loaded.
    fn decorators(&self, definition: Syn<'f>) -> Vec<Edge> {
        let mut edges = Vec::new();
        let decorated = definition.parent();
        let decorated = decorated.filter(|outer| outer.is(py::DECORATED_DEFINITION));
        let Some(decorated) = decorated.filter(|outer| function_around(*outer).is_none()) else {
            return edges;
        };
        let children = decorated.children().into_iter();
        for decorator in children.filter(|child| child.is(py::DECORATOR)) {
            let name = decorator.first().filter(|name| name.one_of(&NAMES));
            if let Some(name) = name {
                self.decorate(&mut edges, decorator, &name.text());
            }
        }
        edges
    }

    /// `_resolve_decorator_callee` and `_emit_bare_decorator_targets`.
    fn decorate(&self, edges: &mut Vec<Edge>, decorator: Syn<'f>, name: &str) {
        let point = Some(decorator.start());
        let found = self.resolved(name, self.types, point).or_else(|| {
            let alias = (!name.contains(DOT)).then(|| self.alias(name)).flatten()?;
            self.resolved(alias, self.types, point)
        });
        let Some(found) = found else {
            return;
        };
        let runs = [Label::Function.name(), Label::Method.name()];
        let class = Label::Class.name();
        if !runs.contains(&found.label) && found.label != class {
            return;
        }
        let mut writing = Writing::new(self, decorator);
        let variants = writing.variants(&found.qualified_name);
        writing.sure(Writing::of_several(
            &self.resolver.verdict(),
            variants.len(),
        ));
        for variant in variants {
            let label = writing.label(&variant).unwrap_or(found.label);
            if runs.contains(&label) {
                writing.write(CALLS, (label.to_owned(), variant));
            } else if label == class && writing.label(&variant).is_some() {
                let init = joined(&variant, INIT);
                writing.write(CALLS, (label.to_owned(), variant));
                if writing.label(&init).is_some() {
                    writing.write(CALLS, (Label::Method.name().to_owned(), init));
                }
            }
        }
        edges.extend(writing.edges());
    }
}

impl Reading<'_, '_> {
    /// What the run keeps of the file beside its edges, those of `callers`,
    /// and what its callers hand to other files.
    fn finished(
        self,
        root: Syn<'_>,
        awaits_call: bool,
        callers: Vec<Written>,
    ) -> (FileCalls, Handed) {
        let Asked { missed, made_with } = self.asked.into_inner();
        let mut awaited = self.awaited.into_inner();
        if awaits_call {
            awaited.insert(CALL_METHOD.to_owned());
        }
        // Of two classes of one name, the last of the project counts.
        let known = &self.callees.names.classes.view.linked.constructors;
        let own = constructors(root.node, root.file.source).into_iter();
        let own = own.filter_map(|(below, _)| {
            let class = joined(self.module_qn, &below);
            let held = known.get(&class)?.clone();
            Some((class, held))
        });
        let calls = FileCalls {
            callers,
            awaited,
            missed,
            constructors: own.collect(),
            made_with,
            io: self.io.map(RefCell::into_inner).unwrap_or_default(),
        };
        (calls, self.handed.into_inner())
    }
}

/// What the calls of the file `module_qn` write, and what they hand from it to
/// other files; None for a file that cannot be read any more. `told`: what a
/// type checker says of its calls. With `io`, its callers are listed for the
/// I/O group's walks.
pub fn written(
    callees: &Callees<'_>,
    module_qn: &str,
    told: &Answers,
    io: bool,
) -> Option<(FileCalls, Handed)> {
    let opened = Opened::default();
    let view = callees.names.classes.view;
    let infer = Infer::new(view, &opened);
    let file: &File<'_> = infer.file(module_qn)?;
    let reading = Reading {
        callees,
        infer: &infer,
        module_qn,
        places: view.linked.places.get(module_qn),
        told,
        handed: RefCell::default(),
        asked: RefCell::default(),
        awaited: RefCell::default(),
        lent: RefCell::default(),
        io: io.then(RefCell::default),
    };
    let root = file.root();
    let nodes = Nodes::of(root);
    let mut resolver = Resolver::new(callees, &infer, module_qn);
    let calls = |owner: Option<usize>| nodes.calls.get(&owner).map_or(&[][..], Vec::as_slice);
    let (free, held) = reading.callers(&nodes);
    let mut found = Vec::new();
    for caller in &free {
        let calls = calls(Some(caller.node.id()));
        found.push(reading.written(&mut resolver, caller, calls));
    }
    found.extend(reading.loaded(&resolver, root, &nodes));
    for caller in &held {
        let calls = calls(Some(caller.node.id()));
        found.push(reading.written(&mut resolver, caller, calls));
    }
    let module = Caller {
        node: root,
        label: MODULE,
        qualified_name: module_qn.to_owned(),
        class: None,
        invoked: &[],
    };
    found.push(reading.written(&mut resolver, &module, calls(None)));
    Some(reading.finished(root, resolver.awaits_call.get(), found))
}
