//! Stage 7 for one Go file: its calls walked as `process_calls_in_file`
//! walks a Go file, against the read-only index, into CALLS, INSTANTIATES
//! and REFERENCES rows in the order Python emits them, and the names its
//! calls left unresolved.

use std::collections::{BTreeSet, HashMap};

use tree_sitter::Node;

use super::infer::{
    self, binding_scopes, call_var_bindings, callee_segments, children, declared_type_at, field,
    infer_value_type, local_bindings, local_variable_types, name_text, named_children,
    span_bindings, text, type_identifier_text, unparenthesized, written_type_text, Bindings,
    DeclaredTypes, SpanBinding, ValueType, UNTYPED,
};
use super::io::{flow_call_name, flow_calls, parameter_slots, site_key, IoCaller};
use super::resolve::{Callee, Locals, Resolution, Resolver, EXTERNAL_RESULT};
use super::view::{container_of_or_empty, last, View, DOT};
use super::{Property, Row};
use crate::engine::go::syntax::{
    ARGUMENT_LIST, ASSIGNMENT_STATEMENT, BLOCK, CALL_EXPRESSION, COMMA, COMMENT,
    COMMUNICATION_CASE, COMPOSITE_LITERAL, DEFAULT_CASE, EXPRESSION_CASE, EXPRESSION_LIST,
    FIELD_ARGUMENTS, FIELD_BODY, FIELD_FIELD, FIELD_FUNCTION, FIELD_NAME, FIELD_OPERAND,
    FIELD_PARAMETERS, FIELD_RECEIVER, FIELD_RIGHT, FIELD_TYPE, FIELD_VALUE, FUNCTION_DECLARATION,
    FUNC_LITERAL, GENERIC_TYPE, IDENTIFIER, INDEX_EXPRESSION, KEYED_ELEMENT, LITERAL_ELEMENT,
    LITERAL_VALUE, METHOD_DECLARATION, PARAMETER_DECLARATION, PARENTHESIZED_EXPRESSION,
    POINTER_TYPE, QUALIFIED_TYPE, RETURN_STATEMENT, SELECTOR_EXPRESSION, SHORT_VAR_DECLARATION,
    SOURCE_FILE, TYPE_ALIAS, TYPE_ASSERTION_EXPRESSION, TYPE_CASE, TYPE_CONVERSION_EXPRESSION,
    TYPE_IDENTIFIER, TYPE_INSTANTIATION_EXPRESSION, TYPE_SPEC, UNARY_EXPRESSION, VARIADIC_ARGUMENT,
    VAR_SPEC,
};
use crate::engine::merge::Label;

pub const CALLS: &str = "CALLS";
pub const REFERENCES: &str = "REFERENCES";
pub const INSTANTIATES: &str = "INSTANTIATES";
pub const MODULE: &str = "Module";
pub const KEY_LINE: &str = "line";
pub const KEY_COL: &str = "col";
pub const KEY_END_LINE: &str = "end_line";
pub const KEY_END_COL: &str = "end_col";
pub const KEY_ARG_COUNT: &str = "arg_count";
pub const KEY_KWARG_NAMES: &str = "kwarg_names";
pub const KEY_SPREAD_ARGS: &str = "spread_args";
pub const KEY_RESOLUTION: &str = "resolution";
pub const KEY_CANDIDATES: &str = "candidates";
pub const KEY_HEURISTIC_KIND: &str = "heuristic_kind";
pub const UNIQUE_NAME: &str = "unique_name";
pub const RANKED: &str = "ranked";
pub const BUILD_VARIANT: &str = "build_variant";
pub const DISPATCH: &str = "dispatch";
pub const REDIRECTED: &str = "redirected";
pub const KEY_VIA_PARAM: &str = "via_param";
const BUILTIN_PREFIX: &str = "builtin.";
/// `cs.MAX_RECEIVER_CHAIN_HOPS` and `_CHAIN_SPINE_WALK_LIMIT`.
pub const MAX_RECEIVER_CHAIN_HOPS: usize = 64;
const CHAIN_SPINE_WALK_LIMIT: usize = MAX_RECEIVER_CHAIN_HOPS * 8;
/// The scopes the reference walks stop at (`_flow_scope_boundaries`).
const BOUNDARIES: [&str; 4] = [
    FUNCTION_DECLARATION,
    METHOD_DECLARATION,
    TYPE_SPEC,
    TYPE_ALIAS,
];
/// The nodes whose values the reference passes read (`reference_holders`).
const REFERENCE_HOLDERS: [&str; 6] = [
    VAR_SPEC,
    SHORT_VAR_DECLARATION,
    ASSIGNMENT_STATEMENT,
    RETURN_STATEMENT,
    LITERAL_VALUE,
    COMPOSITE_LITERAL,
];
/// The blocks a type declared in a function is scoped to (`_GO_BLOCK_TYPES`).
const BLOCK_TYPES: [&str; 5] = [
    BLOCK,
    EXPRESSION_CASE,
    TYPE_CASE,
    COMMUNICATION_CASE,
    DEFAULT_CASE,
];
const FUNCTION_SCOPES: [&str; 3] = [FUNCTION_DECLARATION, METHOD_DECLARATION, FUNC_LITERAL];

/// What one file's walk hands back.
#[derive(Debug, Default)]
pub struct FileCalls {
    pub rows: Vec<Row>,
    pub unresolved: BTreeSet<String>,
    pub flow: FileFlow,
    /// Each caller as the I/O group's walks read it, when they run (`io`).
    pub callers: Vec<IoCaller>,
}

/// A call's argument that hands a callable to a callee's parameter
/// (`_CallableFlowArg`): a concrete callable, or a parameter of the caller.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct FlowArg {
    pub callee_qn: String,
    pub position: usize,
    pub source_concrete: String,
    pub source_caller: String,
    pub source_param: String,
}

/// A call of a closure a factory returned (`_FactoryCall`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct FactoryCall {
    pub scope_qn: String,
    pub scope_label: Option<Label>,
    pub factory_qn: String,
    pub positional: Vec<String>,
}

/// A callback handed to a callee's callable parameter, emitted where the
/// callee invokes it (`_PassedCallback`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Passed {
    pub source: (Label, String),
    pub param_name: String,
    pub rel_type: &'static str,
    pub target: (Label, String),
    pub resolution: Resolution,
}

/// One file's callable-flow records (`_FileCallableFlow`).
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct FileFlow {
    /// Each caller's parameter names, in the order the callers ran.
    pub param_names: Vec<(String, Vec<String>)>,
    pub args: Vec<FlowArg>,
    pub returned_callables: Vec<(String, Vec<String>)>,
    pub factory_calls: Vec<FactoryCall>,
    /// Each (function, parameter)'s invocation sites.
    pub invocations: Vec<((String, String), Vec<SiteProperties>)>,
    pub passed: Vec<Passed>,
}

/// The scan context of one caller (`_CallScanContext`).
struct Caller<'t> {
    node: Node<'t>,
    qn: String,
    /// The caller the resolver is told of: None for the module-scope passes,
    /// which name none.
    resolve_as: Option<String>,
    label: Label,
    class_context: Option<String>,
    locals: Option<Locals>,
    spans: Vec<SpanBinding>,
    /// The caller's own declarations, with where each is in scope.
    bindings: Bindings<'t>,
    /// The caller's parameter names (`caller_params`).
    params: Vec<String>,
    /// `x := factory(...)` bindings, read at the first bare call left
    /// unresolved (`factory_aliases`).
    factory_aliases: Option<Vec<(String, (String, bool))>>,
}

pub struct Walk<'r, 'v, 'a, 's> {
    resolver: &'r mut Resolver<'v, 'a>,
    source: &'s [u8],
    module_qn: String,
    site: Option<SiteProps>,
    resolution: Resolution,
    out: FileCalls,
    /// The type declarations of the file by name (`_go_type_declarations_by_name`).
    type_declarations: Option<HashMap<String, DeclarationSpans>>,
    file_vars: Locals,
    indexed_fields: Option<HashMap<(String, String), String>>,
    /// Whether the I/O group's walks run, and so read each caller.
    io: bool,
}

/// A site's edge properties, computed when the site is set.
#[derive(Clone)]
struct SiteProps(Vec<(&'static str, Property)>);

/// `call_site_properties`.
fn site_properties(node: Node<'_>) -> SiteProps {
    let start = node.start_position();
    let end = node.end_position();
    let (row, col) = match member_call_name(node) {
        Some(name) if name.start_byte() > node.start_byte() => {
            let point = name.start_position();
            (point.row, point.column)
        }
        _ => (start.row, start.column),
    };
    let mut props = vec![
        (KEY_LINE, Property::Number(row + 1)),
        (KEY_COL, Property::Number(col)),
        (KEY_END_LINE, Property::Number(end.row + 1)),
        (KEY_END_COL, Property::Number(end.column)),
    ];
    if let Some((args, positional)) = arguments_and_values(node) {
        props.push((KEY_ARG_COUNT, Property::Number(positional.len())));
        props.push((KEY_KWARG_NAMES, Property::List(Vec::new())));
        let spread = positional.iter().any(|arg| arg.kind() == VARIADIC_ARGUMENT)
            || passes_every_result(args, &positional);
        if spread {
            props.push((KEY_SPREAD_ARGS, Property::Bool(true)));
        }
    }
    SiteProps(props)
}

/// `node_site_properties`.
pub fn node_site_properties(node: Node<'_>) -> Vec<(&'static str, Property)> {
    let start = node.start_position();
    let end = node.end_position();
    vec![
        (KEY_LINE, Property::Number(start.row + 1)),
        (KEY_COL, Property::Number(start.column)),
        (KEY_END_LINE, Property::Number(end.row + 1)),
        (KEY_END_COL, Property::Number(end.column)),
    ]
}

/// Set a key of a list kept in a dict's insertion order.
fn set_entry<K: PartialEq, V>(map: &mut Vec<(K, V)>, key: K, value: V) {
    match map.iter_mut().find(|(held, _)| *held == key) {
        Some(entry) => entry.1 = value,
        None => map.push((key, value)),
    }
}

fn instantiated_value(node: Node<'_>) -> Option<Node<'_>> {
    match node.kind() {
        INDEX_EXPRESSION => field(node, FIELD_OPERAND)
            .filter(|base| matches!(base.kind(), IDENTIFIER | SELECTOR_EXPRESSION)),
        TYPE_INSTANTIATION_EXPRESSION => field(node, FIELD_TYPE),
        _ => None,
    }
}

fn instantiated_callee(call: Node<'_>) -> Option<Node<'_>> {
    if call.kind() == TYPE_CONVERSION_EXPRESSION {
        let typ = field(call, FIELD_TYPE).filter(|typ| typ.kind() == GENERIC_TYPE)?;
        return field(typ, FIELD_TYPE);
    }
    instantiated_value(field(call, FIELD_FUNCTION)?)
}

fn function_node(call: Node<'_>) -> Option<Node<'_>> {
    instantiated_callee(call).or_else(|| field(call, FIELD_FUNCTION))
}

fn arguments_and_values(node: Node<'_>) -> Option<(Node<'_>, Vec<Node<'_>>)> {
    if node.kind() == TYPE_CONVERSION_EXPRESSION && instantiated_callee(node).is_some() {
        return Some((node, field(node, FIELD_OPERAND).into_iter().collect()));
    }
    let args = field(node, FIELD_ARGUMENTS).or_else(|| {
        named_children(node)
            .into_iter()
            .find(|child| child.kind() == ARGUMENT_LIST)
    })?;
    Some((args, named_children(args)))
}

fn call_arguments(call: Node<'_>) -> Vec<Node<'_>> {
    arguments_and_values(call)
        .map(|(_, values)| values)
        .unwrap_or_default()
}

/// `member_call_name` for a Go node: the selector's field.
fn member_call_name(node: Node<'_>) -> Option<Node<'_>> {
    let func = function_node(node)?;
    if func.kind() == QUALIFIED_TYPE {
        return field(func, FIELD_NAME);
    }
    field(func, FIELD_FIELD)
}

/// `_passes_every_result`: `f(pair())` under a Go source file.
fn passes_every_result(args: Node<'_>, positional: &[Node<'_>]) -> bool {
    if !matches!(args.kind(), ARGUMENT_LIST | TYPE_CONVERSION_EXPRESSION)
        || positional.len() != 1
        || positional[0].kind() != CALL_EXPRESSION
    {
        return false;
    }
    let mut root = args;
    while let Some(parent) = root.parent() {
        root = parent;
    }
    root.kind() == SOURCE_FILE
}

/// `_exceeds_receiver_chain_cap`.
pub fn exceeds_receiver_chain_cap(call: Node<'_>) -> bool {
    let mut calls = 0;
    let mut node = call;
    for _ in 0..CHAIN_SPINE_WALK_LIMIT {
        let Some(first) = node.child(0) else {
            return false;
        };
        node = first;
        if node.kind() == call.kind() {
            calls += 1;
            if calls >= MAX_RECEIVER_CHAIN_HOPS {
                return true;
            }
        }
    }
    false
}

/// A node's named children that hold named children of their own, as
/// `_collect_returned_callables` walks a function's body.
fn with_named_children(node: Node<'_>) -> Vec<Node<'_>> {
    named_children(node)
        .into_iter()
        .filter(|child| child.named_child_count() > 0)
        .collect()
}

/// A node's named children other than comments.
fn uncommented(node: Node<'_>) -> Vec<Node<'_>> {
    named_children(node)
        .into_iter()
        .filter(|child| child.kind() != COMMENT)
        .collect()
}

/// `_returned_names`: the names and members a return hands back, each the
/// one expression of its list, so `return helper, nil` hands back none.
fn returned_names(node: Node<'_>, source: &[u8]) -> Vec<String> {
    let mut names = Vec::new();
    for returned in named_children(node) {
        let value = if returned.kind() == EXPRESSION_LIST {
            if children(returned).iter().any(|child| child.kind() == COMMA) {
                continue;
            }
            match uncommented(returned).as_slice() {
                [only] => *only,
                _ => continue,
            }
        } else {
            returned
        };
        if matches!(value.kind(), IDENTIFIER | SELECTOR_EXPRESSION) {
            names.extend(name_text(value, source));
        }
    }
    names
}

/// The caller's value types for its span bindings (`value_type` and
/// `span_type` of `collect_go_span_bindings`).
struct SpanTyper<'x, 'v, 'a, 't> {
    resolver: &'x Resolver<'v, 'a>,
    module_qn: &'x str,
    var_types: &'x Locals,
    bindings: &'x Bindings<'t>,
    source: &'x [u8],
    declared: DeclaredTypes,
}

impl ValueType for SpanTyper<'_, '_, '_, '_> {
    fn value_type(&self, value: Node<'_>) -> Option<String> {
        if let Some(typed) = infer_value_type(value, self.source) {
            return Some(typed);
        }
        if value.kind() != CALL_EXPRESSION {
            return None;
        }
        let segments =
            callee_segments(value, self.source).filter(|segments| !segments.is_empty())?;
        let mut receiver_types = self.var_types.clone();
        if segments.len() > 1 {
            if let Some(declared) = declared_type_at(
                self.bindings,
                &segments[0],
                value.start_byte(),
                self,
                self.source,
            ) {
                let in_scope = self.resolver.go_span_type(&declared, self.module_qn);
                if !in_scope.is_empty() {
                    infer::set(&mut receiver_types, segments[0].clone(), in_scope);
                }
            }
        }
        self.resolver
            .go_call_return_type(&segments, self.module_qn, &receiver_types)
    }

    fn span_type(&self, type_name: &str) -> String {
        self.resolver.go_span_type(type_name, self.module_qn)
    }

    fn declared_types(&self) -> &DeclaredTypes {
        &self.declared
    }
}

impl<'r, 'v, 'a, 's> Walk<'r, 'v, 'a, 's> {
    pub fn new(resolver: &'r mut Resolver<'v, 'a>, source: &'s [u8], module_qn: &str) -> Self {
        resolver.start_file();
        Walk {
            resolver,
            source,
            module_qn: module_qn.to_owned(),
            site: None,
            resolution: Resolution::Exact,
            out: FileCalls::default(),
            type_declarations: None,
            file_vars: Vec::new(),
            indexed_fields: None,
            io: false,
        }
    }

    /// The walk, listing each caller for the I/O group's walks too.
    pub fn with_io(mut self, io: bool) -> Self {
        self.io = io;
        self
    }

    fn view(&self) -> &'v View<'a> {
        self.resolver.view
    }

    fn text(&self, node: Node<'_>) -> String {
        text(node, self.source)
    }

    // Edges.

    /// The site of the edges written next. Reading it costs more than most
    /// of the nodes around it, so it is set once there is an edge to write.
    fn set_site(&mut self, node: Node<'_>) {
        #[cfg(test)]
        count_work("site", self.source);
        self.site = Some(site_properties(node));
    }

    /// `_emit_rel`.
    fn emit(
        &mut self,
        caller: (&'static str, &str),
        rel_type: &'static str,
        target: (Label, &str),
    ) {
        let rel_type = if rel_type == CALLS && target.0 == Label::Class {
            INSTANTIATES
        } else {
            rel_type
        };
        let mut properties = self
            .site
            .as_ref()
            .map(|site| site.0.clone())
            .unwrap_or_default();
        add_resolution(&mut properties, self.resolution);
        self.out.rows.push(Row {
            start: (caller.0, caller.1.to_owned()),
            rel_type,
            end: (target.0.name(), target.1.to_owned()),
            properties,
        });
    }

    // The file.

    /// `process_calls_in_file` for a Go file.
    pub fn file(mut self, root: Node<'_>) -> FileCalls {
        for (name, segments) in infer::package_call_bindings(root, self.source) {
            if let Some(ty) =
                self.resolver
                    .go_call_return_type(&segments, &self.module_qn, &Vec::new())
            {
                infer::set(&mut self.file_vars, name, ty);
            }
        }
        let (functions, classes, calls) = captures(root);
        let call_starts: Vec<usize> = calls.iter().map(Node::start_byte).collect();
        let filtering = !functions.is_empty() || !classes.is_empty();
        for function in &functions {
            let Some(name) = field(*function, FIELD_NAME).map(|n| text(n, self.source)) else {
                continue;
            };
            let filtered = filtering.then(|| filter_calls_in(&calls, &call_starts, *function));
            self.function_calls(*function, &name, filtered);
        }
        let module_qn = self.module_qn.clone();
        self.module_references(root, &module_qn);
        if calls.is_empty() {
            return self.out;
        }
        let module_calls = if filtering && !functions.is_empty() {
            top_level_calls(&calls, &call_starts, &functions)
        } else {
            calls.clone()
        };
        let caller = Caller {
            node: root,
            qn: module_qn.clone(),
            resolve_as: Some(module_qn.clone()),
            label: Label::Function,
            class_context: None,
            locals: None,
            spans: Vec::new(),
            bindings: Bindings::default(),
            params: Vec::new(),
            factory_aliases: None,
        };
        self.caller_calls(caller, true, Some(module_calls));
        self.out
    }

    /// `_ingest_func_node_calls` for a function or method declaration.
    fn function_calls<'t>(&mut self, function: Node<'t>, name: &str, calls: Option<Vec<Node<'t>>>) {
        let (line, column) = (
            function.start_position().row + 1,
            function.start_position().column,
        );
        if let Some(location) = self
            .view()
            .location(&(self.module_qn.clone(), line, column))
            .filter(|location| self.view().contains(&location.qualified_name))
        {
            let caller = self.caller(
                function,
                location.qualified_name.clone(),
                location.label,
                location.container.clone(),
            );
            self.caller_calls(caller, false, calls);
            return;
        }
        if let Some((caller_qn, container_qn)) = self.receiver_method_caller(function, name) {
            let caller = self.caller(function, caller_qn, Label::Method, Some(container_qn));
            self.caller_calls(caller, false, calls);
            return;
        }
        let caller = self.caller(
            function,
            format!("{}{DOT}{name}", self.module_qn),
            Label::Function,
            None,
        );
        self.caller_calls(caller, false, calls);
    }

    fn caller<'t>(
        &mut self,
        node: Node<'t>,
        qn: String,
        label: Label,
        class_context: Option<String>,
    ) -> Caller<'t> {
        Caller {
            node,
            resolve_as: Some(qn.clone()),
            qn,
            label,
            class_context,
            locals: None,
            spans: Vec::new(),
            bindings: Bindings::default(),
            params: Vec::new(),
            factory_aliases: None,
        }
    }

    /// `_go_receiver_method_caller`.
    fn receiver_method_caller(
        &mut self,
        function: Node<'_>,
        method_name: &str,
    ) -> Option<(String, String)> {
        if function.kind() != METHOD_DECLARATION || field(function, FIELD_RECEIVER).is_none() {
            return None;
        }
        let receiver_type = receiver_type_name(function, self.source)?;
        if let Some(hit) = self.package_receiver_qn(&receiver_type, method_name) {
            return Some(hit);
        }
        let container_qn = self
            .resolver
            .resolve_class_name(&receiver_type, &self.module_qn)
            .unwrap_or_else(|| format!("{}{DOT}{receiver_type}", self.module_qn));
        let caller_qn = format!("{container_qn}{DOT}{method_name}");
        self.view()
            .contains(&caller_qn)
            .then_some((caller_qn, container_qn))
    }

    /// `_go_package_receiver_qn`.
    fn package_receiver_qn(
        &self,
        receiver_type: &str,
        method_name: &str,
    ) -> Option<(String, String)> {
        let view = self.view();
        let requester = view.module_path(&self.module_qn)?;
        let requester_is_test =
            super::view::file_stem(requester).ends_with(super::view::TEST_SUFFIX);
        let requester_package = view.package(&self.module_qn);
        let mut hits: Vec<(String, String)> = Vec::new();
        for sibling in view.folder_modules(&self.module_qn) {
            let Some(sibling_path) = view.module_path(sibling) else {
                continue;
            };
            if !requester_is_test
                && super::view::file_stem(sibling_path).ends_with(super::view::TEST_SUFFIX)
            {
                continue;
            }
            if requester_package.is_some() && view.package(sibling) != requester_package {
                continue;
            }
            let container_qn = format!("{sibling}{DOT}{receiver_type}");
            let caller_qn = format!("{container_qn}{DOT}{method_name}");
            if view.contains(&caller_qn) {
                hits.push((caller_qn, container_qn));
            }
        }
        (hits.len() == 1).then(|| hits.remove(0))
    }

    /// `_ingest_function_calls`: one caller's types, its reference passes,
    /// then its calls.
    fn caller_calls<'t>(
        &mut self,
        mut caller: Caller<'t>,
        is_module: bool,
        calls: Option<Vec<Node<'t>>>,
    ) {
        let saved_site = self.site.take();
        let saved_resolution = self.resolution;
        let label = if is_module { None } else { Some(caller.label) };
        let bindings = local_bindings(caller.node, self.source);
        self.caller_types(&mut caller, &bindings);
        // `_record_go_local_names`.
        if is_module {
            self.resolver.local_scopes.remove(&caller.qn);
        } else {
            let scopes = binding_scopes(&bindings);
            if scopes.is_empty() {
                self.resolver.local_scopes.remove(&caller.qn);
            } else {
                self.resolver.local_scopes.insert(caller.qn.clone(), scopes);
            }
        }
        caller.bindings = bindings;
        // Where Python runs the I/O group's walks on the caller.
        if self.io {
            let listed = self.io_caller(&caller, label);
            self.out.callers.push(listed);
        }
        let caller_label = label.unwrap_or(Label::Function);
        let spec_label = if is_module { None } else { Some(caller_label) };
        self.record_flow_params(&mut caller);
        self.caller_references(&caller, spec_label);
        let calls = match calls {
            Some(calls) => calls,
            None => all_calls_under(caller.node),
        };
        for call in calls {
            self.call_node(&mut caller, spec_label, call);
        }
        self.site = saved_site;
        self.resolution = saved_resolution;
    }

    /// The caller as the I/O group's walks read it (`io`): `label` is None
    /// for the module-scope pass.
    fn io_caller(&mut self, caller: &Caller<'_>, label: Option<Label>) -> IoCaller {
        let module_qn = self.module_qn.clone();
        let callees = flow_calls(caller.node)
            .into_iter()
            .filter_map(|call| {
                let key = site_key(call, self.source)?;
                let name = flow_call_name(call, self.source)?;
                let (callee, verdict) = self.resolver.for_flow(
                    &name,
                    &module_qn,
                    caller.locals.as_ref(),
                    caller.class_context.as_deref(),
                    caller.resolve_as.as_deref(),
                );
                Some((key, callee, verdict))
            })
            .collect();
        IoCaller {
            kind: caller.node.kind().to_owned(),
            start_byte: caller.node.start_byte(),
            end_byte: caller.node.end_byte(),
            qualified_name: caller.qn.clone(),
            label: label.map_or(MODULE, Label::name),
            class_context: caller.class_context.clone(),
            locals: caller.locals.clone().unwrap_or_default(),
            slots: parameter_slots(caller.node, self.source),
            callees,
        }
    }

    /// `_caller_local_types`: the flat map and the span bindings.
    fn caller_types(&mut self, caller: &mut Caller<'_>, bindings: &Bindings<'_>) {
        let mut locals = local_variable_types(caller.node, self.source);
        // `_resolve_go_qualified_locals`.
        for (_, type_name) in locals.iter_mut() {
            if type_name.contains(DOT) {
                *type_name = self
                    .resolver
                    .go_written_type(type_name, &self.module_qn)
                    .unwrap_or_else(|| last(type_name).to_owned());
            }
        }
        if let Some(class_context) = &caller.class_context {
            let fields = self.resolver.collect_field_types(class_context);
            if !fields.is_empty() {
                let mut merged = fields;
                for (name, ty) in locals {
                    infer::set(&mut merged, name, ty);
                }
                locals = merged;
            }
        }
        // `_enrich_go_call_locals`.
        let mut scopes: Option<HashMap<String, Vec<(usize, usize)>>> = None;
        for (name, segments, call_point) in call_var_bindings(caller.node, self.source) {
            if infer::get(&locals, &name).is_some() {
                continue;
            }
            if segments.len() == 2 && infer::get(&locals, &segments[0]).is_none_or(str::is_empty) {
                let scopes = scopes.get_or_insert_with(|| binding_scopes(bindings));
                if infer::bound_at(scopes, &segments[0], call_point) {
                    continue;
                }
            }
            let concrete = match segments.as_slice() {
                [base, method] => {
                    self.specialized_result(caller.node, bindings, base, method, call_point)
                }
                _ => None,
            };
            if let Some(return_type) = concrete.or_else(|| {
                self.resolver
                    .go_call_return_type(&segments, &self.module_qn, &locals)
            }) {
                infer::set(&mut locals, name, return_type);
            }
        }
        // `_span_bindings`.
        let module_qn = self.module_qn.clone();
        let spans = {
            let typer = SpanTyper {
                resolver: &*self.resolver,
                module_qn: &module_qn,
                var_types: &locals,
                bindings,
                source: self.source,
                declared: DeclaredTypes::default(),
            };
            span_bindings(caller.node, bindings, &typer, self.source)
        };
        caller.locals = Some(locals);
        caller.spans = spans;
    }

    // Reference passes.

    /// `_ingest_go_module_references`, before the no-calls return.
    fn module_references(&mut self, root: Node<'_>, module_qn: &str) {
        let caller = Caller {
            node: root,
            qn: module_qn.to_owned(),
            resolve_as: None,
            label: Label::Function,
            class_context: None,
            locals: None,
            spans: Vec::new(),
            bindings: Bindings::default(),
            params: Vec::new(),
            factory_aliases: None,
        };
        let holders = self.reference_holders(root);
        self.composite_function_references(&caller, None, &holders);
        self.composite_literal_instantiations(&caller, None, &holders);
        self.assignment_references(&caller, None, &holders);
    }

    /// `_ingest_caller_references` for Go.
    fn caller_references(&mut self, caller: &Caller<'_>, label: Option<Label>) {
        let holders = self.reference_holders(caller.node);
        self.assignment_references(caller, label, &holders);
        self.returned_references(caller, label, &holders);
        if label.is_some() {
            self.composite_function_references(caller, label, &holders);
            self.composite_literal_instantiations(caller, label, &holders);
        }
    }

    /// The nodes the reference passes read, in a scope's own code: a nested
    /// declaration's are its own. Each pass walks the scope in this order,
    /// so the four of them share one walk.
    fn reference_holders<'t>(&self, scope: Node<'t>) -> Vec<Node<'t>> {
        #[cfg(test)]
        count_work("scope", self.source);
        let mut cursor = scope.walk();
        let mut holders = Vec::new();
        let mut stack: Vec<Node<'t>> = scope.children(&mut cursor).collect();
        while let Some(node) = stack.pop() {
            let kind = node.kind();
            if BOUNDARIES.contains(&kind) {
                continue;
            }
            if REFERENCE_HOLDERS.contains(&kind) {
                holders.push(node);
            }
            stack.extend(node.children(&mut cursor));
        }
        holders
    }

    fn spec<'c>(&self, caller: &'c Caller<'_>, label: Option<Label>) -> (&'static str, &'c str) {
        (label.map_or(MODULE, Label::name), caller.qn.as_str())
    }

    /// `_ingest_assignment_function_references`.
    fn assignment_references(
        &mut self,
        caller: &Caller<'_>,
        label: Option<Label>,
        holders: &[Node<'_>],
    ) {
        for node in holders {
            let rhs = match node.kind() {
                VAR_SPEC => FIELD_VALUE,
                SHORT_VAR_DECLARATION | ASSIGNMENT_STATEMENT => FIELD_RIGHT,
                _ => continue,
            };
            let values: Vec<Node<'_>> = match field(*node, rhs) {
                Some(right) if right.kind() == EXPRESSION_LIST => named_children(right),
                Some(right) => vec![right],
                None => Vec::new(),
            };
            for value in values {
                self.callback_edge(caller, label, peel_parens(value));
            }
        }
    }

    /// `_ingest_returned_function_references`.
    fn returned_references(
        &mut self,
        caller: &Caller<'_>,
        label: Option<Label>,
        holders: &[Node<'_>],
    ) {
        for node in holders {
            if node.kind() != RETURN_STATEMENT {
                continue;
            }
            for value in named_children(*node) {
                for expanded in first_class_values(value) {
                    self.callback_edge(caller, label, expanded);
                }
            }
        }
    }

    /// `_ingest_go_composite_function_references`.
    fn composite_function_references(
        &mut self,
        caller: &Caller<'_>,
        label: Option<Label>,
        holders: &[Node<'_>],
    ) {
        for node in holders {
            if node.kind() != LITERAL_VALUE {
                continue;
            }
            for inner in named_children(*node)
                .into_iter()
                .filter_map(literal_element_inner)
            {
                // Resolved in its caller, whose local of the name makes
                // the package's function only a guess.
                self.callback_edge_as(caller, label, inner, Some(&caller.qn));
            }
        }
    }

    /// `_ingest_go_composite_literal_instantiations`.
    fn composite_literal_instantiations(
        &mut self,
        caller: &Caller<'_>,
        label: Option<Label>,
        holders: &[Node<'_>],
    ) {
        for node in holders {
            if node.kind() != COMPOSITE_LITERAL {
                continue;
            }
            let Some(type_name) = composite_type_name(field(*node, FIELD_TYPE), self.source) else {
                continue;
            };
            let Some(class_qn) = self.struct_class(&type_name) else {
                continue;
            };
            self.set_site(*node);
            for variant in self.visible_class_variants(&class_qn, *node) {
                if self.view().label(&variant) != Some(Label::Class) {
                    continue;
                }
                let spec = self.spec(caller, label);
                self.emit((spec.0, spec.1), INSTANTIATES, (Label::Class, &variant));
            }
        }
    }

    /// `_go_struct_class`.
    fn struct_class(&self, type_name: &str) -> Option<String> {
        let (alias, name) = match type_name.rfind(DOT) {
            Some(at) => (&type_name[..at], &type_name[at + 1..]),
            None => ("", type_name),
        };
        let import_map = self.view().imports_of(&self.module_qn);
        let packages: Vec<Option<String>> = if !alias.is_empty() {
            vec![import_map.and_then(|map| map.get(alias)).cloned()]
        } else {
            let mut packages = vec![Some(container_of_or_empty(&self.module_qn).to_owned())];
            if let Some(map) = import_map {
                packages.extend(
                    sorted_import_items(map)
                        .into_iter()
                        .filter(|(key, _)| key.starts_with(DOT))
                        .map(|(_, path)| Some(path.clone())),
                );
            }
            packages
        };
        for package_qn in packages.into_iter().flatten() {
            if package_qn.is_empty() {
                continue;
            }
            if let Some(found) = self.class_in_package(&package_qn, name) {
                return Some(found);
            }
        }
        None
    }

    /// `_go_class_in_package`.
    fn class_in_package(&self, package_qn: &str, name: &str) -> Option<String> {
        let view = self.view();
        let depth = package_qn.matches(DOT).count() + 2;
        let mut candidates: Vec<String> = view
            .with_prefix_and_suffix(package_qn, name)
            .into_iter()
            .filter(|qn| {
                view.label(qn) == Some(Label::Class)
                    && qn.matches(DOT).count() == depth
                    && view.declaration_visible(qn, &self.module_qn)
            })
            .collect();
        if candidates.len() > 1 {
            let own_prefix = format!("{}{DOT}", self.module_qn);
            let own: Vec<String> = candidates
                .iter()
                .filter(|qn| qn.starts_with(&own_prefix))
                .cloned()
                .collect();
            if !own.is_empty() {
                candidates = own;
            }
        }
        (candidates.len() == 1).then(|| candidates.remove(0))
    }

    /// `_go_visible_class_variants`.
    fn visible_class_variants(&mut self, class_qn: &str, literal: Node<'_>) -> Vec<String> {
        let variants = self.view().variants(class_qn);
        if variants.len() < 2 || !class_qn.starts_with(&format!("{}{DOT}", self.module_qn)) {
            return variants;
        }
        let name = last(class_qn).to_owned();
        let declarations = self.type_declaration_scopes(literal, &name);
        let Some(spans) = variant_spans(&variants, &declarations) else {
            return variants;
        };
        let point = (
            literal.start_position().row,
            literal.start_position().column,
        );
        let local: Vec<String> = variants
            .iter()
            .zip(&spans)
            .filter(|(_, span)| span.is_some_and(|(start, end)| start <= point && point <= end))
            .map(|(variant, _)| variant.clone())
            .collect();
        let package_level: Vec<String> = variants
            .iter()
            .zip(&spans)
            .filter(|(_, span)| span.is_none())
            .map(|(variant, _)| variant.clone())
            .collect();
        if local.len() == 1 {
            return local;
        }
        if local.is_empty() && package_level.len() == 1 {
            return package_level;
        }
        variants
    }

    fn type_declaration_scopes(&mut self, node: Node<'_>, name: &str) -> DeclarationSpans {
        if self.type_declarations.is_none() {
            let mut root = node;
            while let Some(parent) = root.parent() {
                root = parent;
            }
            self.type_declarations = Some(type_declarations_by_name(root, self.source));
        }
        self.type_declarations
            .as_ref()
            .and_then(|found| found.get(name))
            .cloned()
            .unwrap_or_default()
    }

    // Callback edges (`_emit_callback_edge`).

    fn callback_edge(&mut self, caller: &Caller<'_>, label: Option<Label>, arg: Node<'_>) {
        let caller_qn = caller.resolve_as.clone();
        self.callback_edge_as(caller, label, arg, caller_qn.as_deref());
    }

    fn callback_edge_as(
        &mut self,
        caller: &Caller<'_>,
        label: Option<Label>,
        arg: Node<'_>,
        caller_qn: Option<&str>,
    ) {
        let whole = arg;
        let base = instantiated_value(arg);
        let arg = base.unwrap_or(arg);
        if (base.is_none() && !matches!(arg.kind(), IDENTIFIER | SELECTOR_EXPRESSION))
            || arg.byte_range().is_empty()
        {
            return;
        }
        let arg_text = self.text(arg);
        // The value's own site, as a call's: with none, a local declared in
        // any block of the caller, before or after the value, would hide the
        // package function it names (PR #3829 review).
        let resolved = self
            .resolver
            .resolve(
                &arg_text,
                &self.module_qn.clone(),
                caller.locals.as_ref(),
                caller.class_context.as_deref(),
                caller_qn,
                Some(arg.start_byte()),
            )
            .filter(|target| base.is_none() || self.exact_function(target));
        if let Some((res_label, res_qn)) = resolved {
            let saved = (self.site.take(), self.resolution);
            self.set_site(whole);
            let target = if res_label == Label::Class {
                let variants = self.view().variants(&res_qn);
                if variants.iter().any(|variant| {
                    matches!(
                        self.view().label(variant),
                        Some(Label::Function | Label::Method)
                    )
                }) {
                    self.callback_targets(caller, label, Label::Class, &res_qn);
                }
                None
            } else {
                Some((res_label, res_qn))
            };
            if let Some((res_label, res_qn)) = target {
                if matches!(res_label, Label::Function | Label::Method)
                    && self.view().contains(&res_qn)
                {
                    self.callback_targets(caller, label, res_label, &res_qn);
                }
            }
            (self.site, self.resolution) = saved;
        }
    }

    /// `_emit_callback_targets`.
    fn callback_targets(
        &mut self,
        caller: &Caller<'_>,
        label: Option<Label>,
        res_label: Label,
        res_qn: &str,
    ) {
        let saved = self.resolution;
        let targets = self.view().variants(res_qn);
        self.resolution = if targets.len() > 1 {
            Resolution::Overload
        } else {
            self.resolver.last_resolution
        };
        for variant in targets {
            let target_label = match self.view().label(&variant) {
                Some(found @ (Label::Function | Label::Method)) => found,
                None => res_label,
                Some(_) => continue,
            };
            let spec = self.spec(caller, label);
            self.emit((spec.0, spec.1), REFERENCES, (target_label, &variant));
        }
        self.resolution = saved;
    }

    /// `_ingest_argument_function_references`, the resolver's verdict kept.
    fn argument_references(&mut self, caller: &Caller<'_>, label: Option<Label>, call: Node<'_>) {
        let saved = self.resolver.last_resolution;
        for arg in call_arguments(call) {
            for value in first_class_values(arg) {
                self.callback_edge(caller, label, value);
            }
        }
        self.resolver.last_resolution = saved;
    }

    // The callable flow (`_record_caller_flow_params` and the records the
    // pass's finalize reads).

    fn record_flow_params(&mut self, caller: &mut Caller<'_>) {
        let names = crate::engine::go::extract::parameter_names(caller.node, self.source);
        self.out
            .flow
            .param_names
            .push((caller.qn.clone(), names.clone()));
        caller.params = names;
        if self
            .view()
            .index
            .go
            .callable_params
            .contains_key(&caller.qn)
        {
            for (name, nodes) in
                crate::engine::go::extract::parameter_invocations(caller.node, self.source)
            {
                let sites = nodes
                    .into_iter()
                    .map(|node| {
                        let mut site = node_site_properties(node);
                        site.push((KEY_VIA_PARAM, Property::Text(name.clone())));
                        site
                    })
                    .collect();
                set_entry(
                    &mut self.out.flow.invocations,
                    (caller.qn.clone(), name),
                    sites,
                );
            }
        }
        // `_collect_returned_callables`: this scope's own returns, each read
        // and not walked into.
        let mut stack: Vec<Node<'_>> = with_named_children(caller.node);
        while let Some(node) = stack.pop() {
            if BOUNDARIES.contains(&node.kind()) {
                continue;
            }
            if node.kind() == RETURN_STATEMENT {
                for name in returned_names(node, self.source) {
                    self.record_returned_callable(caller, &name, node.start_byte());
                }
                continue;
            }
            stack.extend(with_named_children(node));
        }
    }

    /// `_record_returned_callable`, at the return statement's site.
    fn record_returned_callable(&mut self, caller: &Caller<'_>, name: &str, call_point: usize) {
        let nested = format!("{}{DOT}{name}", caller.qn);
        let target = if self.view().contains(&nested) {
            nested
        } else {
            let resolved = self.resolver.resolve(
                name,
                &self.module_qn.clone(),
                caller.locals.as_ref(),
                caller.class_context.as_deref(),
                Some(&caller.qn),
                Some(call_point),
            );
            // A parameter or local of the name makes the package's function
            // only the name trie's guess, which a factory never hands back.
            match resolved {
                Some((Label::Function | Label::Method | Label::Class, qn))
                    if self.resolver.last_resolution == Resolution::Exact =>
                {
                    qn
                }
                _ => return,
            }
        };
        let variants = self.view().variants(&target);
        let flow = &mut self.out.flow.returned_callables;
        match flow.iter_mut().find(|(held, _)| *held == caller.qn) {
            Some((_, found)) => {
                for variant in variants {
                    if !found.contains(&variant) {
                        found.push(variant);
                    }
                }
            }
            None => flow.push((caller.qn.clone(), variants)),
        }
    }

    /// `_collect_callable_flow`, the resolver's verdict kept.
    fn collect_callable_flow(&mut self, caller: &Caller<'_>, call: Node<'_>, callee_qn: &str) {
        let saved = self.resolver.last_resolution;
        let positional = call_arguments(call);
        for (position, raw) in positional.into_iter().enumerate() {
            let base = instantiated_value(raw);
            let arg = base.unwrap_or(raw);
            if base.is_none() && !matches!(arg.kind(), IDENTIFIER | SELECTOR_EXPRESSION) {
                continue;
            }
            let Some(arg_text) = name_text(arg, self.source) else {
                continue;
            };
            if base.is_none() && arg.kind() == IDENTIFIER && caller.params.contains(&arg_text) {
                self.out.flow.args.push(FlowArg {
                    callee_qn: callee_qn.to_owned(),
                    position,
                    source_concrete: String::new(),
                    source_caller: caller.qn.clone(),
                    source_param: arg_text,
                });
                continue;
            }
            let resolved = self
                .resolver
                .resolve(
                    &arg_text,
                    &self.module_qn.clone(),
                    caller.locals.as_ref(),
                    caller.class_context.as_deref(),
                    caller.resolve_as.as_deref(),
                    Some(arg.start_byte()),
                )
                .filter(|target| base.is_none() || self.exact_function(target));
            if let Some((Label::Function | Label::Method | Label::Class, qn)) = resolved {
                self.out.flow.args.push(FlowArg {
                    callee_qn: callee_qn.to_owned(),
                    position,
                    source_concrete: qn,
                    source_caller: String::new(),
                    source_param: String::new(),
                });
            }
        }
        self.resolver.last_resolution = saved;
    }

    /// `_ingest_callable_param_calls`: each callback handed to a callable
    /// parameter, recorded for the finalize, the resolver's verdict kept.
    fn callable_param_calls(
        &mut self,
        caller: &Caller<'_>,
        call: Node<'_>,
        callee_label: Label,
        callee_qn: &str,
    ) {
        let Some(params) = self.view().index.go.callable_params.get(callee_qn).cloned() else {
            return;
        };
        let saved = self.resolver.last_resolution;
        let positional = call_arguments(call);
        for (param_name, index) in params {
            let Some(arg) = positional.get(index).copied() else {
                continue;
            };
            let base = instantiated_value(arg);
            let arg = base.unwrap_or(arg);
            if (base.is_some() || matches!(arg.kind(), IDENTIFIER | SELECTOR_EXPRESSION))
                && !arg.byte_range().is_empty()
            {
                let arg_text = self.text(arg);
                let resolved = self
                    .resolver
                    .resolve(
                        &arg_text,
                        &self.module_qn.clone(),
                        caller.locals.as_ref(),
                        caller.class_context.as_deref(),
                        caller.resolve_as.as_deref(),
                        Some(arg.start_byte()),
                    )
                    .filter(|target| base.is_none() || self.exact_function(target));
                if let Some((res_label, res_qn)) = resolved {
                    self.record_passed(callee_label, callee_qn, &param_name, res_label, &res_qn);
                }
            }
        }
        self.resolver.last_resolution = saved;
    }

    /// `_emit_callback_edge`'s targets for a passed callback, recorded.
    fn record_passed(
        &mut self,
        source_label: Label,
        source_qn: &str,
        param_name: &str,
        res_label: Label,
        res_qn: &str,
    ) {
        let view = self.view();
        let (res_label, res_qn) = if res_label == Label::Class {
            let variants = view.variants(res_qn);
            if variants
                .iter()
                .any(|variant| matches!(view.label(variant), Some(Label::Function | Label::Method)))
            {
                self.record_passed_targets(
                    source_label,
                    source_qn,
                    param_name,
                    Label::Class,
                    res_qn,
                );
            }
            return;
        } else {
            (res_label, res_qn)
        };
        if !matches!(res_label, Label::Function | Label::Method) || !view.contains(res_qn) {
            return;
        }
        self.record_passed_targets(source_label, source_qn, param_name, res_label, res_qn);
    }

    fn record_passed_targets(
        &mut self,
        source_label: Label,
        source_qn: &str,
        param_name: &str,
        res_label: Label,
        res_qn: &str,
    ) {
        let targets = self.view().variants(res_qn);
        let resolution = if targets.len() > 1 {
            Resolution::Overload
        } else {
            self.resolver.last_resolution
        };
        for variant in targets {
            let target_label = match self.view().label(&variant) {
                Some(found @ (Label::Function | Label::Method)) => found,
                None => res_label,
                Some(_) => continue,
            };
            self.out.flow.passed.push(Passed {
                source: (source_label, source_qn.to_owned()),
                param_name: param_name.to_owned(),
                rel_type: CALLS,
                target: (target_label, variant),
                resolution,
            });
        }
    }

    /// `_bare_name_callee`'s factory half: a bare call through a local a
    /// first-party factory returned, recorded for the finalize.
    fn bare_name_factory_call(&mut self, caller: &mut Caller<'_>, call_name: &str, call: Node<'_>) {
        if caller.factory_aliases.is_none() {
            let aliases = self.factory_alias_map(caller);
            caller.factory_aliases = Some(aliases);
        }
        let Some((factory_qn, exact)) = caller
            .factory_aliases
            .as_ref()
            .and_then(|aliases| aliases.iter().find(|(var, _)| var == call_name))
            .map(|(_, found)| found.clone())
        else {
            return;
        };
        let positional = call_arguments(call);
        let mut qns = Vec::new();
        for arg in positional {
            let found = if arg.kind() == IDENTIFIER {
                name_text(arg, self.source).and_then(|text| {
                    self.resolver
                        .resolve(
                            &text,
                            &self.module_qn.clone(),
                            caller.locals.as_ref(),
                            caller.class_context.as_deref(),
                            Some(&caller.qn),
                            Some(arg.start_byte()),
                        )
                        .filter(|(label, _)| {
                            matches!(label, Label::Function | Label::Method | Label::Class)
                        })
                        .map(|(_, qn)| qn)
                })
            } else {
                None
            };
            qns.push(found.unwrap_or_default());
        }
        if !exact && qns.iter().all(String::is_empty) {
            return;
        }
        self.out.flow.factory_calls.push(FactoryCall {
            scope_qn: caller.qn.clone(),
            scope_label: self.view().label(&caller.qn),
            factory_qn,
            positional: qns,
        });
    }

    /// `_build_factory_alias_map`.
    fn factory_alias_map(&mut self, caller: &Caller<'_>) -> Vec<(String, (String, bool))> {
        let mut aliases: Vec<(String, (String, bool))> = Vec::new();
        let mut stack: Vec<Node<'_>> = children(caller.node);
        while let Some(node) = stack.pop() {
            if BOUNDARIES.contains(&node.kind()) {
                continue;
            }
            if node.kind() == SHORT_VAR_DECLARATION {
                if let (Some(left), Some(right)) = (
                    field(node, crate::engine::go::syntax::FIELD_LEFT),
                    field(node, FIELD_RIGHT),
                ) {
                    // `_go_factory_bindings`: each name with the value in its
                    // own position, `n, f := 1, factory()` binding `f`.
                    for (name_node, call) in uncommented(left).into_iter().zip(uncommented(right)) {
                        if name_node.kind() != IDENTIFIER || call.kind() != CALL_EXPRESSION {
                            continue;
                        }
                        let Some(var) = name_text(name_node, self.source) else {
                            continue;
                        };
                        let Some(fn_name) =
                            field(call, FIELD_FUNCTION).and_then(|f| name_text(f, self.source))
                        else {
                            continue;
                        };
                        let resolved = self.resolver.resolve(
                            &fn_name,
                            &self.module_qn.clone(),
                            caller.locals.as_ref(),
                            caller.class_context.as_deref(),
                            Some(&caller.qn),
                            Some(node.start_byte()),
                        );
                        if let Some((_, qn)) = resolved {
                            let exact = self.resolver.last_resolution == Resolution::Exact;
                            if !aliases.iter().any(|(held, _)| *held == var) {
                                aliases.push((var, (qn, exact)));
                            }
                        }
                    }
                }
            }
            stack.extend(children(node));
        }
        aliases
    }

    // Calls.

    /// `_ingest_call_node`.
    fn call_node(&mut self, caller: &mut Caller<'_>, label: Option<Label>, call: Node<'_>) {
        if exceeds_receiver_chain_cap(call) {
            return;
        }
        self.resolution = Resolution::Exact;
        self.resolver.last_resolution = Resolution::Exact;
        let Some(call_name) = self.call_target_name(call) else {
            self.argument_references(caller, label, call);
            return;
        };
        self.string_call(caller, label, call, &call_name);
        let locals = self.overlay_span_binding(caller, &call_name, call);
        let callee = self.go_callee(caller, call, &call_name, locals.as_ref());
        if instantiated_callee(call).is_some()
            && !callee
                .as_ref()
                .is_some_and(|target| self.exact_function(target))
        {
            self.argument_references(caller, label, call);
            return;
        }
        match callee {
            None => {
                if !call_name.contains(DOT) {
                    self.bare_name_factory_call(caller, &call_name, call);
                }
                self.out
                    .unresolved
                    .insert(written_simple_name(&call_name).to_owned());
                self.argument_references(caller, label, call);
            }
            Some(callee) => {
                self.set_site(call);
                self.resolved_call(caller, label, call, &call_name, callee);
            }
        }
    }

    /// `_emit_string_call_edges`: the edges to what a declared dispatcher's
    /// string names, beside the dispatcher's own.
    fn string_call(
        &mut self,
        caller: &Caller<'_>,
        label: Option<Label>,
        call: Node<'_>,
        name: &str,
    ) {
        let strings = self.view().strings;
        if strings.is_empty() {
            return;
        }
        for target in strings.targets(call, name, self.source) {
            self.set_site(call);
            let label_of = if target.is_method {
                Label::Method
            } else {
                Label::Function
            };
            self.emit(
                self.spec(caller, label),
                CALLS,
                (label_of, &target.qualified_name),
            );
        }
    }

    // An index or conversion only counts as a call with an exact function target.
    fn exact_function(&self, target: &Callee) -> bool {
        target.0 == Label::Function && self.resolver.last_resolution == Resolution::Exact
    }

    /// `_get_call_target_name` for a Go call.
    fn call_target_name(&self, call: Node<'_>) -> Option<String> {
        let func = function_node(call)?;
        match func.kind() {
            PARENTHESIZED_EXPRESSION => None,
            SELECTOR_EXPRESSION => {
                if let Some(asserted) = asserted_receiver_call_name(func, self.source) {
                    return Some(asserted);
                }
                Some(self.text(func))
            }
            IDENTIFIER | TYPE_IDENTIFIER | QUALIFIED_TYPE => Some(self.text(func)),
            _ => None,
        }
        .filter(|name| !name.is_empty())
    }

    /// `_overlay_span_binding`.
    fn overlay_span_binding(
        &self,
        caller: &Caller<'_>,
        call_name: &str,
        call: Node<'_>,
    ) -> Option<Locals> {
        let locals = caller.locals.clone();
        if caller.spans.is_empty() {
            return locals;
        }
        let locals = locals?;
        if !call_name.contains(DOT) {
            return Some(locals);
        }
        let base = &call_name[..call_name.find(DOT).unwrap_or(call_name.len())];
        let pos = call.start_byte();
        let mut best: Option<(usize, &str)> = None;
        for (start, end, name, bound) in &caller.spans {
            if name == base && *start <= pos && pos < *end {
                let span = end - start;
                if best.is_none_or(|(held, _)| span < held) {
                    best = Some((span, bound));
                }
            }
        }
        let Some((_, bound)) = best else {
            return Some(locals);
        };
        if infer::get(&locals, base) == Some(bound) {
            return Some(locals);
        }
        if bound == UNTYPED {
            return Some(
                locals
                    .into_iter()
                    .filter(|(name, _)| name != base)
                    .collect(),
            );
        }
        let mut overlaid = locals;
        infer::set(&mut overlaid, base.to_owned(), bound.to_owned());
        Some(overlaid)
    }

    /// `_resolve_go_callee`.
    fn go_callee(
        &mut self,
        caller: &Caller<'_>,
        call: Node<'_>,
        call_name: &str,
        locals: Option<&Locals>,
    ) -> Option<Callee> {
        match self.call_site(call) {
            Some(SiteFact::External) => self.held_function(caller, call, call_name),
            Some(SiteFact::Target(callee)) => Some(callee),
            None => {
                let indexed = indexed_receiver(call);
                if let Some((element, member)) = indexed.and_then(|(receiver, member)| {
                    self.indexed_receiver_type(caller, receiver)
                        .map(|ty| (ty, member))
                }) {
                    let ty = self.resolver.go_written_type(&element, &self.module_qn)?;
                    let owner = self.resolver.resolve_class_name(&ty, &self.module_qn)?;
                    return self
                        .resolver
                        .try_resolve_method(&owner, &text(member, self.source));
                }
                let (decided, callee) = self.value_receiver_callee(caller, call, locals);
                if decided {
                    return callee;
                }
                let overlaid = call_name.split_once(DOT).and_then(|(head, _)| {
                    let ty = infer::get(&self.file_vars, head)?;
                    if self.resolver.local_in_scope(
                        head,
                        caller.resolve_as.as_deref(),
                        Some(call.start_byte()),
                    ) {
                        return None;
                    }
                    let mut types = locals.cloned().unwrap_or_default();
                    infer::set(&mut types, head.to_owned(), ty.to_owned());
                    Some(types)
                });
                self.resolver
                    .resolve(
                        call_name,
                        &self.module_qn.clone(),
                        overlaid.as_ref().or(locals),
                        caller.class_context.as_deref(),
                        caller.resolve_as.as_deref(),
                        Some(call.start_byte()),
                    )
                    .filter(|(_, qn)| indexed.is_none() || *qn != caller.qn)
            }
        }
    }

    /// `_go_held_function`: the function a package variable holds, for a call
    /// the compiler says names no function. A local of that name hides it.
    fn held_function(
        &self,
        caller: &Caller<'_>,
        call: Node<'_>,
        call_name: &str,
    ) -> Option<Callee> {
        let head = call_name.split(DOT).next().unwrap_or(call_name);
        let hidden = self.resolver.local_in_scope(
            head,
            caller.resolve_as.as_deref(),
            Some(call.start_byte()),
        );
        if hidden {
            return None;
        }
        self.resolver.package_var_call(call_name, &self.module_qn)
    }

    /// `resolve_go_call_site`: the type checker's fact for the call.
    fn call_site(&self, call: Node<'_>) -> Option<SiteFact> {
        let view = self.view();
        if view.facts.calls.is_empty() && view.facts.externals.is_empty() {
            return None;
        }
        let name_node = callee_name_node(function_node(call))?;
        let name = name_text(name_node, self.source)?;
        let rel = view.module_path(&self.module_qn)?.to_owned();
        let point = name_node.start_position();
        let key = (rel, point.row + 1, point.column, name);
        if let Some((file, line, col)) = view.facts.calls.get(&key) {
            let module = view.path_to_module.get(file)?;
            let location = view.location(&(module.clone(), *line, *col))?;
            return Some(SiteFact::Target((
                location.label,
                location.qualified_name.clone(),
            )));
        }
        view.facts
            .externals
            .contains(&key)
            .then_some(SiteFact::External)
    }

    /// A return of T on Box[T] names the argument on this receiver only.
    fn specialized_result(
        &self,
        caller: Node<'_>,
        bindings: &Bindings<'_>,
        base: &str,
        method: &str,
        point: usize,
    ) -> Option<String> {
        let (generic, args) = infer::applied_type(bindings, base, point, self.source)?;
        let generic = self
            .resolver
            .go_written_type(&generic, &self.module_qn)
            .unwrap_or_else(|| last(&generic).to_owned());
        let owner = self
            .resolver
            .resolve_class_name(&generic, &self.module_qn)?;
        let pos = self
            .view()
            .method_spec(&format!("{owner}{DOT}{method}"))?
            .result_parameter?;
        let written = args.get(pos)?;
        if infer::is_type_parameter(caller, written, self.source) {
            return Some(EXTERNAL_RESULT.to_owned());
        }
        self.resolver.go_written_type(written, &self.module_qn)
    }

    /// The element type of the slice, array or field `receiver` indexes.
    fn indexed_receiver_type(&mut self, caller: &Caller<'_>, receiver: Node<'_>) -> Option<String> {
        let indexed = field(receiver, FIELD_OPERAND)?;
        if indexed.kind() == IDENTIFIER {
            let name = text(indexed, self.source);
            return infer::visible_element(
                &caller.bindings,
                &name,
                indexed.start_byte(),
                self.source,
            )
            .filter(|element| !infer::is_type_parameter(caller.node, element, self.source));
        }
        let owner = last(caller.class_context.as_deref()?);
        let base = field(indexed, FIELD_OPERAND)?;
        let receiver = field(caller.node, FIELD_RECEIVER)?;
        let binding = named_children(receiver)
            .into_iter()
            .find_map(|p| field(p, FIELD_NAME))?;
        if text(base, self.source) != text(binding, self.source) {
            return None;
        }
        let name = text(field(indexed, FIELD_FIELD)?, self.source);
        self.indexed_fields
            .get_or_insert_with(|| infer::indexed_fields(caller.node, self.source))
            .get(&(owner.to_owned(), name))
            .cloned()
            .filter(|element| !infer::is_type_parameter(caller.node, element, self.source))
    }

    /// `_go_value_receiver_callee`: (decided, callee).
    fn value_receiver_callee(
        &mut self,
        caller: &Caller<'_>,
        call: Node<'_>,
        locals: Option<&Locals>,
    ) -> (bool, Option<Callee>) {
        let Some((root, methods)) = call_receiver_chain(call, self.source) else {
            return (false, None);
        };
        if let [member] = methods.as_slice() {
            if let Some(ty) = self.specialized_root(caller, root) {
                let found = self
                    .resolver
                    .resolve_class_name(&ty, &self.module_qn)
                    .and_then(|qn| self.resolver.try_resolve_method(&qn, member));
                return (true, found);
            }
        }
        let (owned, mut class_qn) =
            if matches!(root.kind(), COMPOSITE_LITERAL | TYPE_ASSERTION_EXPRESSION) {
                let (class_qn, owned) = self.literal_receiver_class(go_written_type_node(root));
                (owned, class_qn)
            } else {
                let (owned, class_qn) = self.package_function_root(root);
                if owned {
                    (owned, class_qn)
                } else {
                    match self.resolved_root_class(caller, root, locals) {
                        None => return (false, None),
                        Some(found) => found,
                    }
                }
            };
        let (method, hops) = methods.split_last().expect("a chain has a method");
        for hop in hops {
            let Some(current) = class_qn.clone() else {
                break;
            };
            let found = self.resolver.try_resolve_method(&current, hop);
            class_qn = self.result_class(found);
        }
        let callee = class_qn
            .as_deref()
            .and_then(|class_qn| self.resolver.try_resolve_method(class_qn, method));
        (owned || callee.is_some(), callee)
    }

    /// What `b.Get()`, the root of a chain, gives a receiver `b Box[Widget]`.
    fn specialized_root(&self, caller: &Caller<'_>, root: Node<'_>) -> Option<String> {
        if root.kind() != CALL_EXPRESSION {
            return None;
        }
        let segments = callee_segments(root, self.source)?;
        let [base, method] = segments.as_slice() else {
            return None;
        };
        self.specialized_result(
            caller.node,
            &caller.bindings,
            base,
            method,
            root.start_byte(),
        )
    }

    /// `_go_resolved_root_class`.
    fn resolved_root_class(
        &mut self,
        caller: &Caller<'_>,
        root: Node<'_>,
        locals: Option<&Locals>,
    ) -> Option<(bool, Option<String>)> {
        let root_name = self.call_target_name(root)?;
        let callee = self.go_callee(caller, root, &root_name, locals)?;
        if !matches!(callee.0, Label::Function | Label::Method) {
            return None;
        }
        let owned = callee.0 == Label::Function;
        if self.resolver.last_resolution != Resolution::Exact {
            return Some((owned, None));
        }
        Some((owned, self.result_class(Some(callee))))
    }

    /// `_go_package_function_root`: (owned, class).
    fn package_function_root(&self, root: Node<'_>) -> (bool, Option<String>) {
        let Some(function) = field(root, FIELD_FUNCTION) else {
            return (false, None);
        };
        let import_map = self.view().imports_of(&self.module_qn);
        let lookup = match function.kind() {
            IDENTIFIER => self.bare_function_lookup(root, function, import_map),
            SELECTOR_EXPRESSION => self.imported_function_lookup(root, function, import_map),
            _ => None,
        };
        match lookup {
            None => (false, None),
            Some((name, packages)) => (true, self.package_function_class(&name, &packages)),
        }
    }

    fn bare_function_lookup(
        &self,
        root: Node<'_>,
        function: Node<'_>,
        import_map: Option<&HashMap<String, String>>,
    ) -> Option<(String, Vec<(String, bool)>)> {
        let name = name_text(function, self.source)?;
        if infer::binds_locally(root, &name, self.source) {
            return Some((name, Vec::new()));
        }
        let mut packages = vec![(container_of_or_empty(&self.module_qn).to_owned(), true)];
        if let Some(map) = import_map {
            packages.extend(
                sorted_import_items(map)
                    .into_iter()
                    .filter(|(key, _)| key.starts_with(DOT))
                    .map(|(_, path)| (path.clone(), false)),
            );
        }
        Some((name, packages))
    }

    fn imported_function_lookup(
        &self,
        root: Node<'_>,
        function: Node<'_>,
        import_map: Option<&HashMap<String, String>>,
    ) -> Option<(String, Vec<(String, bool)>)> {
        let operand = field(function, FIELD_OPERAND)?;
        let field_node = field(function, FIELD_FIELD)?;
        if operand.kind() != IDENTIFIER {
            return None;
        }
        let alias = name_text(operand, self.source)?;
        let name = name_text(field_node, self.source)?;
        if infer::binds_locally(root, &alias, self.source) {
            return None;
        }
        let target = import_map?
            .get(&alias)
            .filter(|target| !target.is_empty())?;
        if self.import_is_external(target) {
            return Some((name, Vec::new()));
        }
        Some((name, vec![(target.clone(), false)]))
    }

    fn import_is_external(&self, target: &str) -> bool {
        let project = self.view().project;
        !(target == project || target.starts_with(&format!("{project}{DOT}")))
    }

    /// `_go_package_function_class`.
    fn package_function_class(&self, name: &str, packages: &[(String, bool)]) -> Option<String> {
        for (package_qn, own_package) in packages {
            let mut results: Vec<Option<String>> = Vec::new();
            for qn in self.package_functions(package_qn, name) {
                if self.function_visible_to(container_of_or_empty(&qn), *own_package) {
                    let class = self.result_class(Some((Label::Function, qn)));
                    if !results.contains(&class) {
                        results.push(class);
                    }
                }
            }
            if !results.is_empty() {
                return if results.len() == 1 {
                    results.remove(0)
                } else {
                    None
                };
            }
        }
        None
    }

    fn function_visible_to(&self, declaring_qn: &str, own_package: bool) -> bool {
        let view = self.view();
        let Some(declaring_path) = view.module_path(declaring_qn) else {
            return false;
        };
        let requester_is_test = view
            .module_path(&self.module_qn)
            .is_some_and(|path| super::view::file_stem(path).ends_with(super::view::TEST_SUFFIX));
        if super::view::file_stem(declaring_path).ends_with(super::view::TEST_SUFFIX)
            && !(requester_is_test && own_package)
        {
            return false;
        }
        if !own_package {
            return true;
        }
        match view.package(&self.module_qn) {
            None => true,
            Some(requester) => view.package(declaring_qn) == Some(requester),
        }
    }

    fn package_functions(&self, package_qn: &str, name: &str) -> Vec<String> {
        let view = self.view();
        let depth = package_qn.matches(DOT).count() + 2;
        view.with_prefix_and_suffix(package_qn, name)
            .into_iter()
            .filter(|qn| {
                view.label(qn) == Some(Label::Function) && qn.matches(DOT).count() == depth
            })
            .collect()
    }

    /// `_go_literal_receiver_class`: (class, owned).
    fn literal_receiver_class(&self, type_node: Option<Node<'_>>) -> (Option<String>, bool) {
        let Some(type_name) = composite_type_name(type_node, self.source) else {
            return (None, false);
        };
        if let Some(class_qn) = self.struct_class(&type_name) {
            return (Some(class_qn), false);
        }
        let alias = container_of_or_empty(&type_name);
        let target = (!alias.is_empty())
            .then(|| {
                self.view()
                    .imports_of(&self.module_qn)
                    .and_then(|map| map.get(alias))
            })
            .flatten();
        match target.filter(|target| !target.is_empty()) {
            None => (None, false),
            Some(target) => (None, self.import_is_external(target)),
        }
    }

    /// `_go_result_class`.
    fn result_class(&self, callee: Option<Callee>) -> Option<String> {
        let (label, callee_qn) = callee?;
        let result = self
            .view()
            .chain_return(&callee_qn)
            .filter(|ty| !ty.is_empty())?
            .to_owned();
        let depth = if label == Label::Method { 2 } else { 1 };
        let mut declaring = callee_qn.as_str();
        for _ in 0..depth {
            declaring = match declaring.rfind(DOT) {
                Some(at) => &declaring[..at],
                None => declaring,
            };
        }
        let saved = self.module_qn.clone();
        let walk_module = declaring.to_owned();
        let _ = saved;
        self.struct_class_from(&result, &walk_module)
    }

    /// `_go_struct_class(type_name, module_qn)` for another module.
    fn struct_class_from(&self, type_name: &str, module_qn: &str) -> Option<String> {
        let (alias, name) = match type_name.rfind(DOT) {
            Some(at) => (&type_name[..at], &type_name[at + 1..]),
            None => ("", type_name),
        };
        let view = self.view();
        let import_map = view.imports_of(module_qn);
        let packages: Vec<Option<String>> = if !alias.is_empty() {
            vec![import_map.and_then(|map| map.get(alias)).cloned()]
        } else {
            let mut packages = vec![Some(container_of_or_empty(module_qn).to_owned())];
            if let Some(map) = import_map {
                packages.extend(
                    sorted_import_items(map)
                        .into_iter()
                        .filter(|(key, _)| key.starts_with(DOT))
                        .map(|(_, path)| Some(path.clone())),
                );
            }
            packages
        };
        for package_qn in packages.into_iter().flatten() {
            if package_qn.is_empty() {
                continue;
            }
            let depth = package_qn.matches(DOT).count() + 2;
            let mut candidates: Vec<String> = view
                .with_prefix_and_suffix(&package_qn, name)
                .into_iter()
                .filter(|qn| {
                    view.label(qn) == Some(Label::Class)
                        && qn.matches(DOT).count() == depth
                        && view.declaration_visible(qn, module_qn)
                })
                .collect();
            if candidates.len() > 1 {
                let own_prefix = format!("{module_qn}{DOT}");
                let own: Vec<String> = candidates
                    .iter()
                    .filter(|qn| qn.starts_with(&own_prefix))
                    .cloned()
                    .collect();
                if !own.is_empty() {
                    candidates = own;
                }
            }
            if candidates.len() == 1 {
                return Some(candidates.remove(0));
            }
        }
        None
    }

    /// `_ingest_resolved_call`.
    fn resolved_call(
        &mut self,
        caller: &Caller<'_>,
        label: Option<Label>,
        call: Node<'_>,
        call_name: &str,
        callee: Callee,
    ) {
        let (callee_label, callee_qn) = self.own_family_callee(callee);
        let defined_qn = self.defined_qn(&callee_qn);
        if callee_qn.starts_with(BUILTIN_PREFIX) {
            self.argument_references(caller, label, call);
            return;
        }
        self.collect_callable_flow(caller, call, &defined_qn);
        self.argument_references(caller, label, call);
        // `_ingest_first_party_call`.
        self.callable_param_calls(caller, call, callee_label, &defined_qn);
        if callee_label == Label::Class {
            let variants = self.view().variants(&callee_qn);
            self.resolution = if variants.len() > 1 {
                Resolution::Overload
            } else {
                self.resolver.last_resolution
            };
            for variant in variants {
                if self
                    .view()
                    .label(&variant)
                    .is_some_and(|found| found != Label::Class)
                {
                    continue;
                }
                let spec = self.spec(caller, label);
                self.emit((spec.0, spec.1), INSTANTIATES, (Label::Class, &variant));
            }
            return;
        }
        self.callee_targets(caller, label, call_name, callee_label, &callee_qn);
        self.callee_fanouts(
            caller,
            label,
            callee_label,
            &callee_qn,
            indexed_receiver(call).is_some(),
        );
    }

    /// `_own_family_callee`: a name resolves to whatever holds it, and
    /// another language's definition can hold the natural name of Go's own
    /// (a C# class `Helper` of `namespace Util` beside `func Helper`, Go's
    /// `Helper@3`). The call means Go's definitions, so it takes the label
    /// of Go's first, or it would read as constructing the class, and keeps
    /// the natural name, which `variants` answers with every Go variant
    /// (#3954).
    fn own_family_callee(&self, callee: Callee) -> Callee {
        let view = self.view();
        let own = view.variants(&callee.1);
        if own.contains(&callee.1) {
            return callee;
        }
        match view.label(&own[0]) {
            Some(label) => (label, callee.1),
            None => callee,
        }
    }

    /// `_defined_qn`: the definition a call bound by `callee_qn` names, for
    /// what is read under one definition (its callable parameters): the
    /// callee itself, or Go's first variant of a natural name another
    /// language holds.
    fn defined_qn(&self, callee_qn: &str) -> String {
        self.view().variants(callee_qn).swap_remove(0)
    }

    /// `_emit_resolved_callee_targets`.
    fn callee_targets(
        &mut self,
        caller: &Caller<'_>,
        label: Option<Label>,
        call_name: &str,
        callee_label: Label,
        callee_qn: &str,
    ) {
        let _ = call_name;
        let mut targets = self.view().variants(callee_qn);
        self.resolution = self.resolver.last_resolution;
        let mut exact_everywhere: HashMap<String, bool> = HashMap::new();
        let variants = if callee_label == Label::Method {
            self.resolver
                .variant_callees(callee_qn, &self.module_qn)
                .filter(|found| !found.is_empty())
        } else {
            None
        };
        match variants {
            Some(found) => {
                targets = found.iter().map(|(qn, _)| qn.clone()).collect();
                exact_everywhere = found.into_iter().collect();
            }
            None => {
                for target in &targets {
                    let everywhere = self.resolver.reaches_everywhere(&self.module_qn, &[target]);
                    exact_everywhere.insert(target.clone(), everywhere);
                }
            }
        }
        if targets.len() > 1 {
            self.resolution = Resolution::Overload;
        }
        let call_resolution = self.resolution;
        for target in targets {
            self.resolution = if exact_everywhere.get(&target).copied().unwrap_or(true) {
                call_resolution
            } else {
                Resolution::Heuristic(BUILD_VARIANT)
            };
            let target_label = match self.view().label(&target) {
                Some(found @ (Label::Function | Label::Method)) => found,
                Some(_) => continue,
                None => callee_label,
            };
            let spec = self.spec(caller, label);
            self.emit((spec.0, spec.1), CALLS, (target_label, &target));
        }
        self.resolution = call_resolution;
    }

    /// `_emit_callee_fanouts` for Go.
    fn callee_fanouts(
        &mut self,
        caller: &Caller<'_>,
        label: Option<Label>,
        callee_label: Label,
        callee_qn: &str,
        indexed: bool,
    ) {
        if callee_label == Label::Function {
            self.build_variant_siblings(caller, label, callee_qn);
        }
        if callee_label == Label::Method {
            let variants = self
                .resolver
                .variant_callees(callee_qn, &self.module_qn)
                .filter(|found| !found.is_empty())
                .unwrap_or_else(|| vec![(callee_qn.to_owned(), true)]);
            for (method_qn, exact) in variants {
                self.interface_dispatch(caller, label, &method_qn, !exact, indexed);
            }
        }
    }

    /// `_emit_go_build_variant_siblings`.
    fn build_variant_siblings(
        &mut self,
        caller: &Caller<'_>,
        label: Option<Label>,
        callee_qn: &str,
    ) {
        let call_resolution = self.resolution;
        for (sibling_label, sibling_qn) in self.resolver.package_sibling_targets(callee_qn) {
            for variant in self.view().variants(&sibling_qn) {
                if self.resolver.apart_from_caller(&self.module_qn, &variant) {
                    continue;
                }
                self.resolution = if self
                    .resolver
                    .reaches_everywhere(&self.module_qn, &[&variant])
                {
                    // The count belongs to the original target, not its siblings.
                    match call_resolution {
                        Resolution::ByName(_) => Resolution::Heuristic(REDIRECTED),
                        other => other,
                    }
                } else {
                    Resolution::Heuristic(BUILD_VARIANT)
                };
                let spec = self.spec(caller, label);
                self.emit((spec.0, spec.1), CALLS, (sibling_label, &variant));
            }
        }
        self.resolution = call_resolution;
    }

    /// `_emit_go_interface_dispatch`.
    fn interface_dispatch(
        &mut self,
        caller: &Caller<'_>,
        label: Option<Label>,
        callee_qn: &str,
        guessed: bool,
        indexed: bool,
    ) {
        if matches!(
            self.resolution,
            Resolution::Heuristic(_) | Resolution::ByName(_)
        ) {
            return;
        }
        let mut edges: Vec<(Label, String, bool)> = Vec::new();
        for ((target_label, target_qn), implementers) in
            self.resolver.interface_dispatch_targets(callee_qn)
        {
            for variant in self.view().variants(&target_qn) {
                if let Some(target_guessed) =
                    self.dispatch_guess(callee_qn, &variant, &implementers)
                {
                    edges.push((target_label, variant, target_guessed));
                }
            }
        }
        let previous = self.resolution;
        let proven = if edges.len() > 1 {
            Resolution::Overload
        } else {
            previous
        };
        for (target_label, target_qn, target_guessed) in edges {
            if indexed && target_qn == caller.qn {
                continue;
            }
            self.resolution = if guessed || target_guessed {
                Resolution::Heuristic(DISPATCH)
            } else {
                proven
            };
            let spec = self.spec(caller, label);
            self.emit((spec.0, spec.1), CALLS, (target_label, &target_qn));
        }
        self.resolution = previous;
    }

    /// `_go_dispatch_guess`.
    fn dispatch_guess(
        &self,
        callee_qn: &str,
        variant: &str,
        implementers: &[(String, bool)],
    ) -> Option<bool> {
        let interface_qn = container_of_or_empty(callee_qn);
        let builds: Vec<(&String, bool, bool, bool)> = implementers
            .iter()
            .map(|(implementer, guessed)| {
                let (reachable, everywhere) = self.resolver.dispatch_builds(
                    &self.module_qn,
                    interface_qn,
                    implementer,
                    variant,
                );
                (implementer, *guessed, reachable, everywhere)
            })
            .collect();
        let read = self.resolver.declaration_read(variant);
        let reachable: Vec<&(&String, bool, bool, bool)> =
            builds.iter().filter(|found| found.2).collect();
        let proven: Vec<&&(&String, bool, bool, bool)> =
            reachable.iter().filter(|found| !found.1 && read).collect();
        if reachable.is_empty()
            || !(!proven.is_empty() || self.resolver.declaration_satisfies(variant, callee_qn))
        {
            return None;
        }
        Some(!proven.iter().any(|found| found.3))
    }
}

enum SiteFact {
    External,
    Target(Callee),
}

/// `written_simple_name`.
pub fn written_simple_name(name: &str) -> &str {
    match name.rfind([DOT, ':']) {
        Some(at) => &name[at + 1..],
        None => name,
    }
}

/// The file's function, type and call captures, each sorted by start and
/// end byte.
fn captures(root: Node<'_>) -> (Vec<Node<'_>>, Vec<Node<'_>>, Vec<Node<'_>>) {
    let mut functions = Vec::new();
    let mut classes = Vec::new();
    let mut calls = Vec::new();
    let mut stack = vec![root];
    while let Some(node) = stack.pop() {
        match node.kind() {
            FUNCTION_DECLARATION | METHOD_DECLARATION => functions.push(node),
            TYPE_SPEC | TYPE_ALIAS => classes.push(node),
            CALL_EXPRESSION => calls.push(node),
            TYPE_CONVERSION_EXPRESSION if instantiated_callee(node).is_some() => calls.push(node),
            _ => {}
        }
        stack.extend(children(node).into_iter().rev());
    }
    for nodes in [&mut functions, &mut classes, &mut calls] {
        nodes.sort_by_key(|node| (node.start_byte(), node.end_byte()));
    }
    (functions, classes, calls)
}

/// The calls under a node, sorted (`calls` query on the caller).
fn all_calls_under(node: Node<'_>) -> Vec<Node<'_>> {
    let (_, _, calls) = captures(node);
    calls
}

/// `_filter_calls_in_node`.
fn filter_calls_in<'t>(calls: &[Node<'t>], starts: &[usize], container: Node<'_>) -> Vec<Node<'t>> {
    let (start, end) = (container.start_byte(), container.end_byte());
    let lo = starts.partition_point(|s| *s < start);
    let hi = starts.partition_point(|s| *s <= end);
    calls[lo..hi]
        .iter()
        .filter(|call| call.end_byte() <= end)
        .copied()
        .collect()
}

/// `_filter_top_level_calls`: the calls in no function's body.
fn top_level_calls<'t>(
    calls: &[Node<'t>],
    starts: &[usize],
    functions: &[Node<'_>],
) -> Vec<Node<'t>> {
    let mut nested: std::collections::HashSet<usize> = std::collections::HashSet::new();
    for function in functions {
        let Some(body) = field(*function, FIELD_BODY) else {
            continue;
        };
        for call in filter_calls_in(calls, starts, body) {
            nested.insert(call.start_byte());
        }
    }
    calls
        .iter()
        .filter(|call| !nested.contains(&call.start_byte()))
        .copied()
        .collect()
}

/// `_expand_py_first_class_values` for Go: expression lists and
/// parentheses opened.
fn first_class_values(value: Node<'_>) -> Vec<Node<'_>> {
    let mut out = Vec::new();
    let mut stack = vec![value];
    while let Some(node) = stack.pop() {
        if matches!(node.kind(), EXPRESSION_LIST | PARENTHESIZED_EXPRESSION) {
            stack.extend(named_children(node).into_iter().rev());
        } else {
            out.push(node);
        }
    }
    out
}

/// `_peel_bound_callable(value, peel_parens=True)` for Go.
fn peel_parens(mut node: Node<'_>) -> Node<'_> {
    while node.kind() == PARENTHESIZED_EXPRESSION {
        match node.named_child(0) {
            Some(inner) => node = inner,
            None => break,
        }
    }
    node
}

/// `_go_literal_element_inner`.
fn literal_element_inner(element: Node<'_>) -> Option<Node<'_>> {
    let value = if element.kind() == KEYED_ELEMENT {
        field(element, FIELD_VALUE)?
    } else {
        element
    };
    if value.kind() != LITERAL_ELEMENT {
        return None;
    }
    named_children(value).first().copied()
}

/// `_go_composite_type_name`.
fn composite_type_name(type_node: Option<Node<'_>>, source: &[u8]) -> Option<String> {
    let type_node = type_node?;
    match type_node.kind() {
        GENERIC_TYPE => composite_type_name(field(type_node, FIELD_TYPE), source),
        TYPE_IDENTIFIER => name_text(type_node, source),
        QUALIFIED_TYPE => {
            let package = field(type_node, crate::engine::go::syntax::FIELD_PACKAGE)?;
            let name = field(type_node, FIELD_NAME)?;
            Some(format!("{}.{}", text(package, source), text(name, source)))
        }
        _ => None,
    }
}

/// `_go_written_type`: a literal's or an assertion's type, pointers off
/// the assertion's.
fn go_written_type_node(value: Node<'_>) -> Option<Node<'_>> {
    let mut type_node = field(value, FIELD_TYPE);
    if value.kind() != TYPE_ASSERTION_EXPRESSION {
        return type_node;
    }
    while let Some(node) = type_node.filter(|node| node.kind() == POINTER_TYPE) {
        type_node = node.named_child(0);
    }
    type_node
}

/// `_go_asserted_receiver_call_name`: `x.(T).M` named `T.M`.
fn asserted_receiver_call_name(selector: Node<'_>, source: &[u8]) -> Option<String> {
    let operand = unparenthesized(field(selector, FIELD_OPERAND))?;
    let method = field(selector, FIELD_FIELD)?;
    if operand.kind() != TYPE_ASSERTION_EXPRESSION {
        return None;
    }
    let type_node = go_written_type_node(operand)?;
    let type_name = if type_node.kind() == QUALIFIED_TYPE {
        text(type_node, source)
    } else {
        type_identifier_text(type_node, source)?
    };
    if type_name.is_empty() {
        return None;
    }
    Some(format!("{type_name}.{}", text(method, source)))
}

/// `_callee_name_node`: the callee's name token.
pub(super) fn callee_name_node(node: Option<Node<'_>>) -> Option<Node<'_>> {
    let node = node?;
    match node.kind() {
        IDENTIFIER | TYPE_IDENTIFIER => Some(node),
        QUALIFIED_TYPE => field(node, FIELD_NAME),
        SELECTOR_EXPRESSION => field(node, FIELD_FIELD),
        INDEX_EXPRESSION => callee_name_node(field(node, FIELD_OPERAND)),
        PARENTHESIZED_EXPRESSION => callee_name_node(named_children(node).first().copied()),
        _ => None,
    }
}

fn indexed_receiver(call: Node<'_>) -> Option<(Node<'_>, Node<'_>)> {
    let selector = field(call, FIELD_FUNCTION)?;
    let base = field(selector, FIELD_OPERAND)?;
    if base.kind() != INDEX_EXPRESSION {
        return None;
    }
    Some((base, field(selector, FIELD_FIELD)?))
}

/// `call_receiver_chain`.
fn call_receiver_chain<'t>(call: Node<'t>, source: &[u8]) -> Option<(Node<'t>, Vec<String>)> {
    let mut methods = Vec::new();
    let mut node = call;
    while node.kind() == CALL_EXPRESSION {
        let Some(selector) =
            field(node, FIELD_FUNCTION).filter(|f| f.kind() == SELECTOR_EXPRESSION)
        else {
            break;
        };
        let field_node = field(selector, FIELD_FIELD);
        let receiver = value_receiver(field(selector, FIELD_OPERAND));
        let (Some(field_node), Some(receiver)) = (field_node, receiver) else {
            break;
        };
        let Some(name) = name_text(field_node, source) else {
            break;
        };
        methods.push(name);
        node = receiver;
    }
    if methods.is_empty() {
        return None;
    }
    methods.reverse();
    Some((node, methods))
}

fn value_receiver(operand: Option<Node<'_>>) -> Option<Node<'_>> {
    let node = unparenthesized(operand)?;
    if node.kind() == UNARY_EXPRESSION {
        let inner = unparenthesized(field(node, FIELD_OPERAND))?;
        return (inner.kind() == COMPOSITE_LITERAL).then_some(inner);
    }
    matches!(
        node.kind(),
        CALL_EXPRESSION | COMPOSITE_LITERAL | TYPE_ASSERTION_EXPRESSION
    )
    .then_some(node)
}

/// `extract_receiver_type_name`.
fn receiver_type_name(node: Node<'_>, source: &[u8]) -> Option<String> {
    let receiver = field(node, FIELD_RECEIVER)?;
    children(receiver)
        .into_iter()
        .filter(|param| param.kind() == PARAMETER_DECLARATION)
        .find_map(|param| field(param, FIELD_TYPE))
        .and_then(|type_node| type_identifier_text(type_node, source))
}

/// An import map's items in the order Python's dict holds them. The run's
/// maps are hash maps; the dot imports of one file are few, and any order
/// of them gives the same first hit unless two declare the name, which
/// the walk-order map Python reads decides by its order.
fn sorted_import_items(map: &HashMap<String, String>) -> Vec<(&String, &String)> {
    let mut items: Vec<(&String, &String)> = map.iter().collect();
    items.sort();
    items
}

/// A declaration's scope as (start, end) points.
type ScopeSpan = ((usize, usize), (usize, usize));
/// Each declaration of a type by its line, with its scope when it has one.
type DeclarationSpans = Vec<(usize, Option<ScopeSpan>)>;
/// A call site's properties, in the order Python sets them.
pub type SiteProperties = Vec<(&'static str, Property)>;

/// Each source `type_declarations_by_name` walked, by its hash: the test
/// holding a file to one walk counts its own among the other tests'.
#[cfg(test)]
pub(super) static WALKED_SOURCES: std::sync::Mutex<Vec<u64>> = std::sync::Mutex::new(Vec::new());

#[cfg(test)]
pub(super) fn source_key(source: &[u8]) -> u64 {
    use std::hash::{Hash, Hasher};
    let mut hasher = std::collections::hash_map::DefaultHasher::new();
    source.hash(&mut hasher);
    hasher.finish()
}

/// Each piece of work a file's walk did, by its hash: the tests holding a
/// file to one of each count its own among the other tests'.
#[cfg(test)]
pub(super) static WORK_DONE: std::sync::Mutex<Vec<(&str, u64)>> = std::sync::Mutex::new(Vec::new());

#[cfg(test)]
pub(super) fn count_work(work: &'static str, source: &[u8]) {
    WORK_DONE.lock().unwrap().push((work, source_key(source)));
}

/// `_go_type_declarations_by_name`.
fn type_declarations_by_name(root: Node<'_>, source: &[u8]) -> HashMap<String, DeclarationSpans> {
    #[cfg(test)]
    WALKED_SOURCES.lock().unwrap().push(source_key(source));
    let mut found: HashMap<String, DeclarationSpans> = HashMap::new();
    let mut stack: Vec<(Node<'_>, Option<(usize, usize)>)> = vec![(root, None)];
    while let Some((node, block_end)) = stack.pop() {
        let block_end = if FUNCTION_SCOPES.contains(&node.kind())
            || (block_end.is_some() && BLOCK_TYPES.contains(&node.kind()))
        {
            Some((node.end_position().row, node.end_position().column))
        } else {
            block_end
        };
        if node.kind() == TYPE_SPEC {
            if let Some(name) = field(node, FIELD_NAME).and_then(|n| name_text(n, source)) {
                let start = (node.start_position().row, node.start_position().column);
                found
                    .entry(name)
                    .or_default()
                    .push((start.0 + 1, block_end.map(|end| (start, end))));
            }
        }
        stack.extend(children(node).into_iter().map(|child| (child, block_end)));
    }
    for declarations in found.values_mut() {
        declarations.sort_by_key(|(line, _)| *line);
    }
    found
}

/// `_go_variant_spans`.
fn variant_spans(
    variants: &[String],
    declarations: &DeclarationSpans,
) -> Option<Vec<Option<ScopeSpan>>> {
    if declarations.len() != variants.len() {
        return None;
    }
    let by_line: HashMap<usize, Option<ScopeSpan>> = declarations.iter().cloned().collect();
    let mut spans = Vec::new();
    for (index, variant) in variants.iter().enumerate() {
        let marker = last(variant);
        match marker.find(super::view::DUP_MARKER) {
            None => {
                if index != 0 {
                    return None;
                }
                spans.push(declarations[0].1);
            }
            Some(at) => {
                let tail = &marker[at + 1..];
                let line_text = tail.split('_').next().unwrap_or_default();
                let line: usize = line_text.parse().ok()?;
                spans.push(*by_line.get(&line)?);
            }
        }
    }
    Some(spans)
}

#[allow(dead_code)]
fn unused(_: &[&str]) -> (&'static str, &'static str) {
    (FIELD_PARAMETERS, written_type_text_marker())
}

fn written_type_text_marker() -> &'static str {
    let _ = written_type_text;
    ""
}

/// Keep callable-parameter and direct sites on the same property schema, with
/// no room to spare: a run holds every row until it has walked the last file,
/// and a push onto a copied list doubles it.
pub(super) fn add_resolution(
    properties: &mut Vec<(&'static str, Property)>,
    resolution: Resolution,
) {
    let (kind, candidates) = match resolution {
        Resolution::ByName(1) => (Some(UNIQUE_NAME), Some(1)),
        Resolution::ByName(count) => (Some(RANKED), Some(count)),
        Resolution::Heuristic(kind) => (Some(kind), None),
        Resolution::Exact | Resolution::Overload => (None, None),
    };
    properties.reserve_exact(1 + usize::from(kind.is_some()) + usize::from(candidates.is_some()));
    properties.push((KEY_RESOLUTION, Property::Text(resolution.name().to_owned())));
    if let Some(count) = candidates {
        properties.push((KEY_CANDIDATES, Property::Number(count)));
    }
    if let Some(kind) = kind {
        properties.push((KEY_HEURISTIC_KIND, Property::Text(kind.to_owned())));
    }
}
