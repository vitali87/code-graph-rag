//! What a whole file writes (`_process_calls_in_file` in
//! `call_processor.py`): who its callers are, which calls each one owns, and
//! the edges of all of them in the order Python writes them.
//!
//! A caller is a function or a member with a name, a class or its
//! constructor for the fields it sets up, and the file itself for the rest.
//! A function without a name, such as a callback, is no caller: what it does
//! counts as its surroundings'.
//!
//! A re-export lookup that gives up raises in Python. That costs the caller
//! what it had left to write; where no one caller was being read, the file.

use std::collections::HashSet;
use std::rc::Rc;

use tree_sitter::Node;

use super::accessors::{accessor_uses, candidates, Caller as Reader};
use super::edges::{function_label, CallEdges, Writing};
use super::flow::{Following, JsTsFlow};
use super::locals::FileScopes;
use super::names::Names;
use super::nodes::{field_text, is_static_member, preorder, FIELDS};
use super::receivers::Scene;
use super::resolver::Resolver;
use super::types::{Typer, Types};
use super::CallerTypes;
use crate::engine::go::calls::walk::MODULE;
use crate::engine::go::calls::Row;
use crate::engine::go::extract::{children, named_children};
use crate::engine::io_callers::IoCaller;
use crate::engine::js_ts::extract::{
    ancestor_function_name, arrow_binding_name, body_captures, class_binding_name, class_path,
    kind_in, named_expression_binding, own_name, qualified, same, scoped_name_parts, Captures,
};
use crate::engine::js_ts::syntax as sx;
use crate::engine::merge::registry::last_part;
use crate::engine::merge::Label;

const CALL_NODES: [&str; 2] = [sx::CALL_EXPRESSION, sx::NEW_EXPRESSION];
const CONSTRUCTOR: &str = "constructor";

/// What a file writes: its rows, in order, and the names it leaves for a
/// file that defines them later (`_note_unresolved`).
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct FileEdges {
    pub rows: Vec<Row>,
    pub unresolved: Vec<String>,
    /// What its callers hand on, for the edges that take the whole run.
    pub flow: JsTsFlow,
    /// Its callers as the I/O group's walks take them, where one of those
    /// runs.
    pub io: Vec<IoCaller>,
    /// The md5 of the bytes the walk read; None where it read no file.
    pub digest: Option<String>,
}

/// Who writes an edge: a label and a qualified name.
type Source = (&'static str, String);
/// A first byte, and the byte past a last one.
type Span = (usize, usize);

/// One caller: its node, what its edges start from, and the class its `this`
/// and its bare names are looked up in.
#[derive(Clone)]
struct Caller<'t> {
    node: Node<'t>,
    source: Source,
    class_context: Option<String>,
}

impl<'t> Caller<'t> {
    fn scene<'q>(&'q self, types: &'q CallerTypes) -> Scene<'q, 't> {
        Scene::new(
            self.node,
            &self.source.1,
            self.class_context.as_deref(),
            types,
        )
    }
}

fn sorted_calls<'t>(calls: impl Iterator<Item = Node<'t>>) -> Vec<Node<'t>> {
    let mut calls: Vec<Node<'t>> = calls.filter(|node| kind_in(*node, &CALL_NODES)).collect();
    calls.sort_by_key(|call| (call.start_byte(), call.end_byte()));
    calls
}

/// The bytes of a function that run when it is called: what its parameters
/// default to, and its body (`_func_body_span`); None without a body.
fn deferred(function: Node<'_>) -> Option<Span> {
    let body = function.child_by_field_name(sx::FIELD_BODY)?;
    let first = function
        .child_by_field_name(sx::FIELD_PARAMETERS)
        .unwrap_or(body);
    Some((first.start_byte(), body.end_byte()))
}

/// The calls, sorted by where they start, that no span holds: one sweep, in
/// place of each call against each span.
fn outside<'t>(calls: &[Node<'t>], mut spans: Vec<Span>) -> Vec<Node<'t>> {
    spans.sort_unstable();
    let mut spans = spans.into_iter().peekable();
    let mut within = 0;
    let mut kept = Vec::new();
    for call in calls {
        while let Some((_, end)) = spans.next_if(|(start, _)| *start <= call.start_byte()) {
            within = within.max(end);
        }
        if call.end_byte() > within {
            kept.push(*call);
        }
    }
    kept
}

struct Walk<'w, 'c, 't> {
    resolver: &'w Resolver<'c, 't>,
    scopes: &'w FileScopes<'c, 't>,
    flow: &'w Following<'w, 'c, 't>,
    /// Where each access of an accessor's name starts.
    accessed: Vec<usize>,
    classes: Vec<Node<'t>>,
    /// The functions that are callers, by where they start
    /// (`_attributable_func_nodes`), and the calls.
    owners: Vec<Node<'t>>,
    calls: Vec<Node<'t>>,
    /// The callers walked so far with their variables' types, where the I/O
    /// group's walks take them.
    walked: Option<Vec<(Caller<'t>, CallerTypes)>>,
    out: FileEdges,
}

/// What the file writes; with `io`, its callers for the I/O group's walks.
pub fn file_edges(typer: Typer<'_, '_>, io: bool) -> FileEdges {
    let root = typer.file.root;
    let captures = Captures::of(root, typer.file.grammar);
    let scopes = FileScopes::new(typer, Rc::new(Names::new()));
    let resolver = Resolver::new(typer);
    let flow = Following::new(&scopes);
    let mut walk = Walk {
        resolver: &resolver,
        accessed: candidates(&scopes),
        scopes: &scopes,
        flow: &flow,
        classes: captures.classes,
        owners: Vec::new(),
        calls: sorted_calls(preorder(root)),
        walked: io.then(Vec::new),
        out: FileEdges::default(),
    };
    let named = captures.functions.into_iter();
    walk.owners = named
        .filter(|function| walk.caller_name(*function).is_some())
        .collect();
    walk.run();
    let io = walk.io_callers();
    let written = walk.out;
    FileEdges {
        flow: flow.found(),
        io,
        digest: Some(typer.file.digest.to_owned()),
        ..written
    }
}

impl<'t> Walk<'_, '_, 't> {
    fn source(&self) -> &'t [u8] {
        self.scopes.typer.source()
    }

    /// The file's callers, one after another; None once a lookup gave up
    /// that no caller of its own made.
    fn run(&mut self) -> Option<()> {
        self.resolver.bare_bindings();
        self.ended()?;
        for function in self.owners.clone() {
            if !self.is_of_a_class(function) {
                self.function(function);
            }
        }
        self.top_level_references()?;
        let set_up = self.classes()?;
        self.top_level(&set_up);
        Some(())
    }

    /// None when a lookup gave up since this was last asked.
    fn ended(&self) -> Option<()> {
        (!self.scopes.typer.gave_up()).then_some(())
    }

    /// `_caller_func_name`: the name that makes a function a caller.
    fn caller_name(&self, function: Node<'t>) -> Option<String> {
        let typer = self.scopes.typer;
        let (source, ancestry) = (typer.source(), typer.file.ancestry());
        let is_written = |name: &String| !name.is_empty();
        named_expression_binding(function, source, ancestry)
            .filter(is_written)
            .or_else(|| own_name(function, source))
            .or_else(|| arrow_binding_name(function, source, ancestry).filter(is_written))
            .or_else(|| {
                // `exports.run = function () {}` is a definition with a name
                // that it is not written with.
                let landed = typer.landed(function)?;
                landed
                    .is_named
                    .then(|| last_part(&landed.qualified_name).to_owned())
            })
    }

    /// The class around a node.
    fn class_around(&self, node: Node<'t>) -> Option<Node<'t>> {
        let file = self.scopes.typer.file;
        let mut around = file.parent(node);
        while let Some(node) = around.filter(|node| !self.scopes.kinds.is_class(*node)) {
            around = file.parent(node);
        }
        around
    }

    /// `_class_pass_owns`: whether a class writes what the function does.
    fn is_of_a_class(&self, function: Node<'t>) -> bool {
        self.class_around(function).is_some_and(|class| {
            class.child_by_field_name(sx::FIELD_BODY).is_some() && self.class_name(class).is_some()
        })
    }

    /// `_get_class_name_for_node`, or the name a class expression is bound
    /// by.
    fn class_name(&self, class: Node<'t>) -> Option<String> {
        own_name(class, self.source()).or_else(|| {
            let ancestry = self.scopes.typer.file.ancestry();
            Some(class)
                .filter(|class| class.kind() == sx::CLASS)
                .map(|class| class_binding_name(class, self.source(), ancestry))
                .filter(|name| !name.is_empty())
        })
    }

    /// `_class_qn_for_calls`.
    fn class_qn(&self, class: Node<'t>, name: &str) -> String {
        let typer = self.scopes.typer;
        let (source, ancestry) = (typer.source(), typer.file.ancestry());
        let mut around = scoped_name_parts(typer.file.parent(class), source, ancestry);
        if around.is_empty() {
            around = class_path(class, source, ancestry);
        }
        qualified(typer.module_qn(), &around, name)
    }

    /// `_ingest_func_node_calls`: a function no class holds. One the
    /// definition pass recorded nowhere is named after the functions around
    /// it, and is no caller in a class that has no name.
    fn function(&mut self, function: Node<'t>) {
        let typer = self.scopes.typer;
        let caller = match typer.landed(function) {
            Some(landed) => Caller {
                node: function,
                source: (function_label(landed).name(), landed.qualified_name.clone()),
                class_context: landed.container.clone(),
            },
            None => {
                let Some(qualified_name) = self.nested_name(function) else {
                    return;
                };
                Caller {
                    node: function,
                    source: (Label::Function.name(), qualified_name),
                    class_context: None,
                }
            }
        };
        self.with_own_calls(&caller);
    }

    /// `_build_nested_qualified_name`.
    fn nested_name(&self, function: Node<'t>) -> Option<String> {
        let typer = self.scopes.typer;
        let mut parts = Vec::new();
        let mut around = typer.file.parent(function);
        while let Some(node) = around {
            if self.scopes.kinds.is_function(node) {
                parts.extend(ancestor_function_name(
                    node,
                    typer.source(),
                    typer.file.ancestry(),
                ));
            } else if self.scopes.kinds.is_class(node) {
                return None;
            }
            around = typer.file.parent(node);
        }
        parts.reverse();
        let name = self.caller_name(function)?;
        Some(qualified(typer.module_qn(), &parts, &name))
    }

    /// `_class_member_qn_and_label`: a member by its class, or a function in
    /// a member by that.
    fn member_name(&self, member: Node<'t>, class_qn: &str, name: &str) -> Source {
        let mut parts = Vec::new();
        let mut around = self.scopes.typer.file.parent(member);
        while let Some(node) = around.filter(|node| !self.scopes.kinds.is_class(*node)) {
            if self.scopes.kinds.is_function(node) {
                parts.extend(field_text(node, sx::FIELD_NAME, self.source()));
            }
            around = self.scopes.typer.file.parent(node);
        }
        parts.reverse();
        let label = if parts.is_empty() {
            Label::Method
        } else {
            Label::Function
        };
        (label.name(), qualified(class_qn, &parts, name))
    }

    /// `_ingest_module_references`.
    fn top_level_references(&mut self) -> Option<()> {
        let typer = self.scopes.typer;
        let (root, module_qn) = (typer.file.root, typer.module_qn());
        let types = CallerTypes::default();
        let scene = Scene::new(root, module_qn, None, &types);
        let nameless = Scene::new(root, module_qn, None, &types).for_no_caller();
        let mut writing = Writing::new(self.resolver, &scene);
        writing.module_references(&nameless);
        let written = writing.written();
        self.push(&(MODULE, module_qn.to_owned()), written);
        self.ended()
    }

    /// `_process_calls_in_classes`: where the calls start that a class's
    /// fields make as it is constructed.
    fn classes(&mut self) -> Option<HashSet<usize>> {
        let mut set_up = HashSet::new();
        for class in std::mem::take(&mut self.classes) {
            let Some(name) = self.class_name(class) else {
                continue;
            };
            let Some(body) = class.child_by_field_name(sx::FIELD_BODY) else {
                continue;
            };
            let class_qn = self.class_qn(class, &name);
            self.members(body, &class_qn);
            self.fields(body, &class_qn, &mut set_up)?;
        }
        Some(set_up)
    }

    /// `_process_methods_in_class`: the class's members, and the functions in
    /// them.
    fn members(&mut self, body: Node<'t>, class_qn: &str) {
        let members: Vec<Node<'t>> = body_captures(body, &self.owners).copied().collect();
        for member in members {
            if !self.is_held_by(member, body) {
                continue;
            }
            // `{ (at) {} }` with its name still to be typed is no caller.
            let Some(name) = self.caller_name(member).filter(|name| !name.is_empty()) else {
                continue;
            };
            let typer = self.scopes.typer;
            let (source, class) = match typer.landed(member) {
                Some(landed) => {
                    let class = landed.container.as_deref().unwrap_or(class_qn);
                    let label = function_label(landed).name();
                    ((label, landed.qualified_name.clone()), class)
                }
                None => (self.member_name(member, class_qn, &name), class_qn),
            };
            self.with_own_calls(&Caller {
                node: member,
                source,
                class_context: Some(class.to_owned()),
            });
        }
    }

    /// `_method_in_class_body`: whether the nearest class around a function
    /// is the one with the body.
    fn is_held_by(&self, function: Node<'t>, body: Node<'t>) -> bool {
        self.class_around(function)
            .and_then(|class| class.child_by_field_name(sx::FIELD_BODY))
            .is_some_and(|own| own.byte_range() == body.byte_range())
    }

    /// `_process_field_initializers_in_class`: what the class's fields are
    /// set to, which its constructor does, or the class where it has none. A
    /// static one is set as the file loads, so the file makes its calls.
    fn fields(
        &mut self,
        body: Node<'t>,
        class_qn: &str,
        set_up: &mut HashSet<usize>,
    ) -> Option<()> {
        let source = self.constructor(body, class_qn);
        let mut without_calls = Vec::new();
        for field in children(body) {
            let value = Some(field)
                .filter(|field| kind_in(*field, &FIELDS))
                .and_then(|field| field.child_by_field_name(sx::FIELD_VALUE));
            let Some(value) = value else {
                continue;
            };
            let is_static = is_static_member(field);
            let calls = if is_static {
                Vec::new()
            } else {
                self.calls_run_by(value)
            };
            if calls.is_empty() {
                without_calls.push((value, is_static));
                continue;
            }
            set_up.extend(calls.iter().map(Node::start_byte));
            let caller = Caller {
                node: field,
                source: source.clone(),
                class_context: Some(class_qn.to_owned()),
            };
            self.caller(&caller, &calls);
        }
        for (value, is_static) in without_calls {
            let caller = Caller {
                node: value,
                source: if is_static {
                    self.file()
                } else {
                    source.clone()
                },
                class_context: Some(class_qn.to_owned()),
            };
            self.value(&caller)?;
        }
        Some(())
    }

    /// The file as a caller.
    fn file(&self) -> Source {
        (MODULE, self.scopes.typer.module_qn().to_owned())
    }

    /// `_field_initializer_target`: the one constructor of a class, else the
    /// class.
    fn constructor(&self, body: Node<'t>, class_qn: &str) -> Source {
        let constructors: Vec<Node<'t>> = children(body)
            .into_iter()
            .filter(|member| {
                member.kind() == sx::METHOD_DEFINITION
                    && field_text(*member, sx::FIELD_NAME, self.source()).as_deref()
                        == Some(CONSTRUCTOR)
            })
            .collect();
        let [constructor] = constructors[..] else {
            return (Label::Class.name(), class_qn.to_owned());
        };
        self.scopes.typer.landed(constructor).map_or_else(
            || self.member_name(constructor, class_qn, CONSTRUCTOR),
            |landed| (function_label(landed).name(), landed.qualified_name.clone()),
        )
    }

    /// `_initializer_calls`: the calls a value makes where it is written, not
    /// those a function or a class in it makes when it runs.
    fn calls_run_by(&self, value: Node<'t>) -> Vec<Node<'t>> {
        let kinds = self.scopes.kinds;
        let mut found = Vec::new();
        let mut pending = vec![value];
        while let Some(node) = pending.pop() {
            if !kinds.is_function(node) && !kinds.is_class(node) {
                found.push(node);
                pending.extend(named_children(node));
            }
        }
        sorted_calls(found.into_iter())
    }

    /// `_ingest_js_ts_field_accessor_refs`: the accessors a field's value
    /// runs.
    fn value(&mut self, caller: &Caller<'t>) -> Option<()> {
        let types = CallerTypes::default();
        let scene = caller.scene(&types);
        let mut writing = Writing::new(self.resolver, &scene);
        let ended = self.accesses(&mut writing, caller, None);
        self.push(&caller.source, writing.written());
        ended
    }

    /// The accessors a caller runs; None where a lookup gave up on the way.
    fn accesses(
        &self,
        writing: &mut Writing<'_, '_, '_, 't>,
        caller: &Caller<'t>,
        types: Option<&Types>,
    ) -> Option<()> {
        let found = accessor_uses(
            self.scopes,
            &self.accessed,
            &Reader {
                node: caller.node,
                qualified_name: &caller.source.1,
                class_context: caller.class_context.as_deref(),
                include_root: types.is_none(),
                local_types: types,
            },
        );
        let ended = self.ended();
        for access in &found {
            writing.accessed(access);
        }
        ended
    }

    /// A caller with the calls that are its own and no function's in it
    /// (`_calls_owned_by`).
    fn with_own_calls(&mut self, caller: &Caller<'t>) {
        let calls = self.calls_under(caller.node, deferred);
        self.caller(caller, &calls);
    }

    /// The file itself, with the calls no function makes and no class sets a
    /// field up with (`_module_level_calls`).
    fn top_level(&mut self, set_up: &HashSet<usize>) {
        let functions = self.owners.iter();
        let deferred: Vec<Span> = functions
            .filter_map(|function| deferred(*function))
            .collect();
        let mut calls = outside(&self.calls, deferred);
        calls.retain(|call| !set_up.contains(&call.start_byte()));
        let caller = Caller {
            node: self.scopes.typer.file.root,
            source: self.file(),
            class_context: None,
        };
        self.caller(&caller, &calls);
    }

    /// The file's callers as the I/O group's walks take them, once it is
    /// walked. What they ask is resolved apart from the calls: an answer a
    /// resolver keeps for the file is the first caller's, and the edges of
    /// the calls are the same whether the group is on or off.
    fn io_callers(&self) -> Vec<IoCaller> {
        let Some(walked) = &self.walked else {
            return Vec::new();
        };
        let resolver = Resolver::new(self.scopes.typer);
        walked
            .iter()
            .map(|(caller, types)| {
                // Its walks read what decorates a parameter of a function in
                // it, and leave the function's body to the function.
                let calls = self.calls_under(caller.node, |function| {
                    let body = function.child_by_field_name(sx::FIELD_BODY)?;
                    Some((body.start_byte(), body.end_byte()))
                });
                resolver.io_caller(&caller.scene(types), caller.source.0, &calls)
            })
            .collect()
    }

    /// The calls under a node, but for those in the `left_out` part of a
    /// caller in it.
    fn calls_under(
        &self,
        node: Node<'t>,
        left_out: impl Fn(Node<'t>) -> Option<Span>,
    ) -> Vec<Node<'t>> {
        let held = body_captures(node, &self.owners);
        let functions = held.filter(|function| !same(**function, node));
        let spans: Vec<Span> = functions
            .filter_map(|function| left_out(*function))
            .collect();
        let calls: Vec<Node<'t>> = body_captures(node, &self.calls).copied().collect();
        outside(&calls, spans)
    }

    /// `_ingest_function_calls`: what a caller writes, in Python's order: its
    /// parameters and what it returns, the accessors it runs, what it refers
    /// to, then its calls.
    fn caller(&mut self, caller: &Caller<'t>, calls: &[Node<'t>]) {
        let typer = self.scopes.typer;
        let types = typer.types_or_none(caller.node);
        let scene = caller.scene(&types);
        let mut writing = Writing::new(self.resolver, &scene).following(self.flow);
        writing.caller_flow();
        let ended = self
            .ended()
            .and_then(|()| self.accesses(&mut writing, caller, Some(&types.types)));
        if ended.is_some() {
            writing.references();
            for call in calls {
                if typer.is_giving_up() {
                    break;
                }
                writing.call(*call);
            }
            typer.gave_up();
        }
        let written = writing.written();
        self.push(&caller.source, written);
        if let Some(walked) = &mut self.walked {
            walked.push((caller.clone(), types));
        }
    }

    fn push(&mut self, source: &Source, written: CallEdges) {
        let rows = written.edges.into_iter().map(|edge| Row {
            start: source.clone(),
            rel_type: edge.rel_type,
            end: (edge.label, edge.target),
            properties: edge.properties,
        });
        self.out.rows.extend(rows);
        self.out.unresolved.extend(written.unresolved);
    }
}
