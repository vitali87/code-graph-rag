//! Go's local types and scopes read off a caller's tree, as
//! `parsers/go/utils.py` and `parsers/go/type_inference.py` read them: the
//! names a function binds and where each is in scope, the flat map of
//! their written types, and the span bindings that tell two declarations of
//! one name apart. Every walk keeps a stack of its own.

use std::cell::RefCell;
use std::collections::{HashMap, HashSet};
use std::rc::Rc;

use tree_sitter::Node;

use crate::engine::go::syntax::{
    ARRAY_TYPE, BLOCK, CALL_EXPRESSION, CHANNEL_TYPE, COMMENT, COMMUNICATION_CASE,
    COMPOSITE_LITERAL, CONST_DECLARATION, CONST_SPEC, DECLARE_ASSIGN, DEFAULT_CASE,
    EXPRESSION_CASE, EXPRESSION_SWITCH_STATEMENT, FIELD_ALIAS, FIELD_BODY, FIELD_DECLARATION,
    FIELD_DECLARATION_LIST, FIELD_ELEMENT, FIELD_FIELD, FIELD_FUNCTION, FIELD_IDENTIFIER,
    FIELD_INITIALIZER, FIELD_KEY, FIELD_LEFT, FIELD_NAME, FIELD_OPERAND, FIELD_PACKAGE,
    FIELD_PARAMETERS, FIELD_RECEIVER, FIELD_RESULT, FIELD_RIGHT, FIELD_TYPE, FIELD_TYPE_ARGUMENTS,
    FIELD_TYPE_PARAMETERS, FIELD_VALUE, FOR_CLAUSE, FOR_STATEMENT, FUNCTION_DECLARATION,
    FUNCTION_TYPE, FUNC_LITERAL, GENERIC_TYPE, IDENTIFIER, IF_STATEMENT, MAP_TYPE,
    METHOD_DECLARATION, PARAMETER_DECLARATION, PARAMETER_LIST, PARENTHESIZED_EXPRESSION,
    POINTER_TYPE, QUALIFIED_TYPE, RANGE_CLAUSE, RECEIVE_STATEMENT, SELECTOR_EXPRESSION,
    SELECT_STATEMENT, SHORT_VAR_DECLARATION, SLICE_TYPE, SOURCE_FILE, STRUCT_TYPE,
    TYPE_ASSERTION_EXPRESSION, TYPE_CASE, TYPE_ELEM, TYPE_IDENTIFIER, TYPE_SPEC,
    TYPE_SWITCH_STATEMENT, UNARY_EXPRESSION, VARIADIC_PARAMETER_DECLARATION, VAR_DECLARATION,
    VAR_SPEC, VAR_SPEC_LIST,
};

/// A span-scoped binding: from byte `start` to `end`, `name` has the type
/// (`SpanBinding`); "" is a binding with no type the resolver can read.
pub type SpanBinding = (usize, usize, String, String);
/// `cs.UNTYPED_SPAN_BINDING`.
pub const UNTYPED: &str = "";
/// `cs.GO_BLANK_IDENTIFIER`.
const BLANK: &str = "_";
/// What a container's element types are written in (`cs.TS_GO_CONTAINER_TYPES`).
const CONTAINER_TYPES: [&str; 5] = [
    SLICE_TYPE,
    ARRAY_TYPE,
    MAP_TYPE,
    CHANNEL_TYPE,
    FUNCTION_TYPE,
];
const FUNCTION_TYPES: [&str; 3] = [FUNCTION_DECLARATION, METHOD_DECLARATION, FUNC_LITERAL];
const SCOPE_TYPES: [&str; 13] = [
    FUNCTION_DECLARATION,
    METHOD_DECLARATION,
    FUNC_LITERAL,
    BLOCK,
    IF_STATEMENT,
    FOR_STATEMENT,
    EXPRESSION_SWITCH_STATEMENT,
    TYPE_SWITCH_STATEMENT,
    SELECT_STATEMENT,
    EXPRESSION_CASE,
    TYPE_CASE,
    COMMUNICATION_CASE,
    DEFAULT_CASE,
];

pub fn text(node: Node<'_>, source: &[u8]) -> String {
    String::from_utf8_lossy(&source[node.byte_range()]).into_owned()
}

/// `safe_decode_text`, None for an empty node.
pub fn name_text(node: Node<'_>, source: &[u8]) -> Option<String> {
    (!node.byte_range().is_empty()).then(|| text(node, source))
}

pub fn children(node: Node<'_>) -> Vec<Node<'_>> {
    let mut cursor = node.walk();
    node.children(&mut cursor).collect()
}

pub fn named_children(node: Node<'_>) -> Vec<Node<'_>> {
    let mut cursor = node.walk();
    node.named_children(&mut cursor).collect()
}

pub fn field<'t>(node: Node<'t>, name: &str) -> Option<Node<'t>> {
    node.child_by_field_name(name)
}

pub fn fields<'t>(node: Node<'t>, name: &str) -> Vec<Node<'t>> {
    let mut cursor = node.walk();
    node.children_by_field_name(name, &mut cursor).collect()
}

/// `unparenthesized`.
pub fn unparenthesized(mut node: Option<Node<'_>>) -> Option<Node<'_>> {
    while let Some(current) = node.filter(|node| node.kind() == PARENTHESIZED_EXPRESSION) {
        node = named_children(current).first().copied();
    }
    node
}

// Written types.

/// `type_identifier_text`: the first type identifier, depth first.
pub fn type_identifier_text(type_node: Node<'_>, source: &[u8]) -> Option<String> {
    let mut stack = vec![type_node];
    while let Some(node) = stack.pop() {
        if node.kind() == TYPE_IDENTIFIER && !node.byte_range().is_empty() {
            return Some(text(node, source));
        }
        stack.extend(children(node).into_iter().rev());
    }
    None
}

fn qualified_type_text(node: Node<'_>, source: &[u8]) -> Option<String> {
    let package = field(node, FIELD_PACKAGE)?;
    let name = field(node, FIELD_NAME)?;
    Some(format!("{}.{}", text(package, source), text(name, source)))
}

/// `written_type_text`: `type_identifier_text` keeping a package qualifier.
pub fn written_type_text(type_node: Node<'_>, source: &[u8]) -> Option<String> {
    let mut stack = vec![type_node];
    while let Some(node) = stack.pop() {
        if node.kind() == QUALIFIED_TYPE {
            match qualified_type_text(node, source) {
                Some(found) => return Some(found),
                None => continue,
            }
        }
        if node.kind() == TYPE_IDENTIFIER && !node.byte_range().is_empty() {
            return Some(text(node, source));
        }
        stack.extend(children(node).into_iter().rev());
    }
    None
}

/// `infer_value_type`: the type a composite literal, `&T{}` or `x.(T)`
/// builds.
pub fn infer_value_type(value: Node<'_>, source: &[u8]) -> Option<String> {
    let mut value = value;
    loop {
        match value.kind() {
            COMPOSITE_LITERAL | TYPE_ASSERTION_EXPRESSION => {
                return field(value, FIELD_TYPE).and_then(|ty| written_type_text(ty, source));
            }
            UNARY_EXPRESSION => value = field(value, FIELD_OPERAND)?,
            _ => return None,
        }
    }
}

/// `_selector_segments`.
fn selector_segments(selector: Node<'_>, source: &[u8]) -> Option<Vec<String>> {
    let mut segments = Vec::new();
    let mut current = Some(selector);
    while let Some(node) = current.filter(|node| node.kind() == SELECTOR_EXPRESSION) {
        let field_node = field(node, FIELD_FIELD).filter(|f| f.kind() == FIELD_IDENTIFIER)?;
        segments.push(text(field_node, source));
        current = field(node, FIELD_OPERAND);
    }
    let root = current.filter(|node| node.kind() == IDENTIFIER && !node.byte_range().is_empty())?;
    segments.push(text(root, source));
    segments.reverse();
    Some(segments)
}

/// `callee_segments`: a call's callee as identifier segments.
pub fn callee_segments(call: Node<'_>, source: &[u8]) -> Option<Vec<String>> {
    let func = field(call, FIELD_FUNCTION)?;
    if func.kind() == IDENTIFIER {
        return (!func.byte_range().is_empty()).then(|| vec![text(func, source)]);
    }
    if func.kind() != SELECTOR_EXPRESSION {
        return None;
    }
    let segments = selector_segments(func, source)?;
    (!segments.is_empty() && segments.iter().all(|segment| !segment.is_empty())).then_some(segments)
}

// Bindings and scopes (`go/utils.py`).

/// Each name a function binds, with every declaration of it and the byte
/// span it is in scope over, in the order the walk meets them; `order` is
/// the order the walk first met each name, as Python's dict holds them.
/// A declaration of a name, with the byte span it is in scope over.
pub type Declared<'t> = ((usize, usize), Node<'t>);

#[derive(Default)]
pub struct Bindings<'t> {
    pub map: HashMap<String, Vec<Declared<'t>>>,
    pub order: Vec<String>,
    /// Each name's declarations (`_declarations`), worked out at its first
    /// ask: every RHS that reads a redeclared name asks again.
    declared: RefCell<HashMap<String, Rc<[Declared<'t>]>>>,
}

impl<'t> Bindings<'t> {
    pub fn get(&self, name: &str) -> Option<&Vec<((usize, usize), Node<'t>)>> {
        self.map.get(name)
    }

    /// `_declarations(bindings[name])`.
    fn declarations(&self, name: &str) -> Rc<[Declared<'t>]> {
        if let Some(found) = self.declared.borrow().get(name) {
            return Rc::clone(found);
        }
        let found: Rc<[Declared<'t>]> =
            declarations(self.get(name).map_or(&[], Vec::as_slice)).into();
        self.declared
            .borrow_mut()
            .insert(name.to_owned(), Rc::clone(&found));
        found
    }
}

fn bound_names(node: Node<'_>, source: &[u8]) -> Vec<String> {
    let list_field = match node.kind() {
        SHORT_VAR_DECLARATION | RANGE_CLAUSE | RECEIVE_STATEMENT => Some(FIELD_LEFT),
        TYPE_SWITCH_STATEMENT => Some(FIELD_ALIAS),
        _ => None,
    };
    let candidates: Vec<Node<'_>> = if let Some(list_field) = list_field {
        field(node, list_field)
            .map(named_children)
            .unwrap_or_default()
    } else if matches!(
        node.kind(),
        VAR_SPEC | CONST_SPEC | PARAMETER_DECLARATION | VARIADIC_PARAMETER_DECLARATION
    ) {
        fields(node, FIELD_NAME)
    } else {
        return Vec::new();
    };
    candidates
        .into_iter()
        .filter(|child| child.kind() == IDENTIFIER)
        .filter_map(|child| name_text(child, source))
        .collect()
}

/// `binding_scope`.
pub fn binding_scope(node: Node<'_>) -> Option<Node<'_>> {
    if matches!(
        node.kind(),
        PARAMETER_DECLARATION | VARIADIC_PARAMETER_DECLARATION
    ) {
        let owner = node.parent()?.parent()?;
        if !FUNCTION_TYPES.contains(&owner.kind()) {
            return None;
        }
        return field(owner, FIELD_BODY);
    }
    if node.kind() == TYPE_SWITCH_STATEMENT {
        return Some(node);
    }
    let mut scope = node.parent();
    while let Some(current) = scope {
        if SCOPE_TYPES.contains(&current.kind()) {
            return Some(current);
        }
        scope = current.parent();
    }
    None
}

fn binding_span(node: Node<'_>) -> Option<(usize, usize)> {
    let scope = binding_scope(node)?;
    if matches!(
        node.kind(),
        PARAMETER_DECLARATION | VARIADIC_PARAMETER_DECLARATION
    ) {
        return Some((scope.start_byte(), scope.end_byte()));
    }
    if node.kind() == TYPE_SWITCH_STATEMENT {
        let guard = field(node, FIELD_VALUE).or_else(|| field(node, FIELD_ALIAS));
        let start = guard.map_or(node.start_byte(), |guard| guard.end_byte());
        return Some((start, node.end_byte()));
    }
    Some((node.end_byte(), scope.end_byte()))
}

/// `local_bindings`.
pub fn local_bindings<'t>(func: Node<'t>, source: &[u8]) -> Bindings<'t> {
    #[cfg(test)]
    super::walk::count_work("bindings", source);
    let mut bindings = Bindings::default();
    let mut cursor = func.walk();
    let mut stack = vec![func];
    while let Some(node) = stack.pop() {
        let names = bound_names(node, source);
        if !names.is_empty() {
            if let Some(span) = binding_span(node) {
                for name in names {
                    let held = bindings.map.entry(name.clone()).or_default();
                    if held.is_empty() {
                        bindings.order.push(name);
                    }
                    held.push((span, node));
                }
            }
        }
        stack.extend(node.named_children(&mut cursor));
    }
    bindings
}

/// `local_binding_scopes`: each bound name's spans.
pub fn binding_scopes(bindings: &Bindings<'_>) -> HashMap<String, Vec<(usize, usize)>> {
    bindings
        .map
        .iter()
        .map(|(name, found)| (name.clone(), found.iter().map(|(span, _)| *span).collect()))
        .collect()
}

/// `declaration_at`: of the declarations of `name` in scope at `point`,
/// the innermost (the first that starts last).
pub fn declaration_at<'t>(bindings: &Bindings<'t>, name: &str, point: usize) -> Option<Node<'t>> {
    let mut best: Option<(usize, Node<'t>)> = None;
    for (span, declaration) in bindings.get(name).into_iter().flatten() {
        if span.0 <= point && point < span.1 && best.is_none_or(|(start, _)| span.0 > start) {
            best = Some((span.0, *declaration));
        }
    }
    best.map(|(_, declaration)| declaration)
}

/// `bound_at`.
pub fn bound_at(scopes: &HashMap<String, Vec<(usize, usize)>>, name: &str, point: usize) -> bool {
    scopes
        .get(name)
        .into_iter()
        .flatten()
        .any(|(start, end)| *start <= point && point < *end)
}

// The flat type map (`build_local_variable_type_map`).

fn collect_parameter_list(list: Node<'_>, source: &[u8], var_types: &mut Vec<(String, String)>) {
    for param in children(list) {
        if param.kind() != PARAMETER_DECLARATION {
            continue;
        }
        let Some(type_name) = field(param, FIELD_TYPE).and_then(|ty| written_type_text(ty, source))
        else {
            continue;
        };
        for child in children(param) {
            if child.kind() == IDENTIFIER {
                if let Some(name) = name_text(child, source) {
                    set(var_types, name, type_name.clone());
                }
            }
        }
    }
}

/// Insert or overwrite, keeping a dict's insertion order.
pub fn set(map: &mut Vec<(String, String)>, key: String, value: String) {
    match map.iter_mut().find(|(held, _)| *held == key) {
        Some(held) => held.1 = value,
        None => map.push((key, value)),
    }
}

pub fn get<'m>(map: &'m [(String, String)], key: &str) -> Option<&'m str> {
    map.iter()
        .find(|(held, _)| held == key)
        .map(|(_, value)| value.as_str())
}

/// The receiver's, parameters' and body declarations' written types.
pub fn local_variable_types(caller: Node<'_>, source: &[u8]) -> Vec<(String, String)> {
    let mut var_types = Vec::new();
    if let Some(receiver) = field(caller, FIELD_RECEIVER) {
        collect_parameter_list(receiver, source, &mut var_types);
    }
    if let Some(params) = field(caller, FIELD_PARAMETERS) {
        collect_parameter_list(params, source, &mut var_types);
    }
    if let Some(body) = field(caller, FIELD_BODY) {
        let mut stack = vec![body];
        while let Some(current) = stack.pop() {
            match current.kind() {
                VAR_DECLARATION => {
                    for spec in children(current) {
                        if spec.kind() != VAR_SPEC {
                            continue;
                        }
                        let Some(type_name) =
                            field(spec, FIELD_TYPE).and_then(|ty| written_type_text(ty, source))
                        else {
                            continue;
                        };
                        for child in children(spec) {
                            if child.kind() == IDENTIFIER {
                                if let Some(name) = name_text(child, source) {
                                    set(&mut var_types, name, type_name.clone());
                                }
                            }
                        }
                    }
                }
                SHORT_VAR_DECLARATION => {
                    if let (Some(left), Some(right)) =
                        (field(current, FIELD_LEFT), field(current, FIELD_RIGHT))
                    {
                        let names: Vec<Option<String>> = children(left)
                            .into_iter()
                            .filter(|child| child.kind() == IDENTIFIER)
                            .map(|child| name_text(child, source))
                            .collect();
                        let values: Vec<Node<'_>> =
                            children(right).into_iter().filter(Node::is_named).collect();
                        for (name, value) in names.into_iter().zip(values) {
                            let Some(name) = name else { continue };
                            if let Some(type_name) = infer_value_type(value, source) {
                                set(&mut var_types, name, type_name);
                            }
                        }
                    }
                }
                _ => {}
            }
            stack.extend(children(current).into_iter().rev());
        }
    }
    var_types
}

/// File-level factories such as `var engine = web.New()`.
pub fn package_call_bindings(root: Node<'_>, source: &[u8]) -> Vec<(String, Vec<String>)> {
    let mut bindings = Vec::new();
    for declaration in named_children(root)
        .into_iter()
        .filter(|node| node.kind() == VAR_DECLARATION)
    {
        let specs = named_children(declaration)
            .into_iter()
            .find(|child| child.kind() == VAR_SPEC_LIST)
            .unwrap_or(declaration);
        for spec in named_children(specs) {
            if spec.kind() != VAR_SPEC || field(spec, FIELD_TYPE).is_some() {
                continue;
            }
            let Some(values) = field(spec, FIELD_VALUE) else {
                continue;
            };
            let names = fields(spec, FIELD_NAME);
            let calls: Vec<_> = named_children(values)
                .into_iter()
                .filter(|node| node.kind() != COMMENT)
                .collect();
            if names.len() != calls.len() {
                continue;
            }
            for (ident, call) in names.into_iter().zip(calls) {
                if call.kind() != CALL_EXPRESSION {
                    continue;
                }
                if let (Some(name), Some(segments)) =
                    (name_text(ident, source), callee_segments(call, source))
                {
                    bindings.push((name, segments));
                }
            }
        }
    }
    bindings
}

/// `collect_call_var_bindings`: each `x := callee(...)` with its callee's
/// segments and the call's start byte.
pub fn call_var_bindings(caller: Node<'_>, source: &[u8]) -> Vec<(String, Vec<String>, usize)> {
    let mut bindings = Vec::new();
    let Some(body) = field(caller, FIELD_BODY) else {
        return bindings;
    };
    let mut stack = vec![body];
    while let Some(current) = stack.pop() {
        if current.kind() == SHORT_VAR_DECLARATION {
            if let (Some(left), Some(right)) =
                (field(current, FIELD_LEFT), field(current, FIELD_RIGHT))
            {
                let names: Vec<Option<String>> = children(left)
                    .into_iter()
                    .filter(|child| child.kind() == IDENTIFIER)
                    .map(|child| name_text(child, source))
                    .collect();
                let values: Vec<Node<'_>> =
                    children(right).into_iter().filter(Node::is_named).collect();
                for (name, value) in names.into_iter().zip(values) {
                    let Some(name) = name else { continue };
                    if value.kind() != CALL_EXPRESSION {
                        continue;
                    }
                    if let Some(segments) = callee_segments(value, source) {
                        bindings.push((name, segments, value.start_byte()));
                    }
                }
            }
        }
        stack.extend(children(current).into_iter().rev());
    }
    bindings
}

// Span bindings (`go/type_inference.py`).

type Slots = (Option<String>, Option<String>);

fn element_name(type_node: Option<Node<'_>>, source: &[u8]) -> Option<String> {
    let type_node = type_node?;
    if CONTAINER_TYPES.contains(&type_node.kind()) {
        return None;
    }
    written_type_text(type_node, source)
}

/// The type a declaration writes for `name`: a parameter's, a `var`'s or the
/// one of the literal in `name := Box[Widget]{}`.
fn type_written_for<'t>(declaration: Node<'t>, name: &str, source: &[u8]) -> Option<Node<'t>> {
    if declaration.kind() == VARIADIC_PARAMETER_DECLARATION {
        return None;
    }
    if let Some(ty) = field(declaration, FIELD_TYPE) {
        return Some(ty);
    }
    let left = named_children(field(declaration, FIELD_LEFT)?);
    let at = left.into_iter().position(|n| text(n, source) == name)?;
    let mut value = *named_children(field(declaration, FIELD_RIGHT)?).get(at)?;
    if value.kind() == UNARY_EXPRESSION {
        value = field(value, FIELD_OPERAND)?;
    }
    if value.kind() != COMPOSITE_LITERAL {
        return None;
    }
    field(value, FIELD_TYPE)
}

/// The type written for the declaration of `name` that a read at `point`
/// sees, so an inner `b := Other[T]{}` hides the parameter `b Box[T]`.
fn visible_type<'t>(
    bindings: &Bindings<'t>,
    name: &str,
    point: usize,
    source: &[u8],
) -> Option<Node<'t>> {
    let declarations = bindings.declarations(name);
    let (_, declaration) = declarations
        .iter()
        .rev()
        .find(|((start, end), _)| *start <= point && point < *end)?;
    type_written_for(*declaration, name, source)
}

/// The generic type `name` is declared with where `point` reads it, and the
/// type arguments written for it, in order.
pub fn applied_type(
    bindings: &Bindings<'_>,
    name: &str,
    point: usize,
    source: &[u8],
) -> Option<(String, Vec<String>)> {
    let mut ty = visible_type(bindings, name, point, source)?;
    if ty.kind() == POINTER_TYPE {
        ty = ty.named_child(0)?;
    }
    if ty.kind() != GENERIC_TYPE {
        return None;
    }
    let args = named_children(field(ty, FIELD_TYPE_ARGUMENTS)?)
        .into_iter()
        .filter(|node| node.kind() == TYPE_ELEM)
        .map(|node| text(node, source))
        .collect();
    Some((text(field(ty, FIELD_TYPE)?, source), args))
}

/// Whether `name` is a type parameter of `caller` or of its receiver's type,
/// which no declared type of the package is.
pub fn is_type_parameter(caller: Node<'_>, name: &str, source: &[u8]) -> bool {
    let own = field(caller, FIELD_TYPE_PARAMETERS)
        .map(named_children)
        .unwrap_or_default()
        .into_iter()
        .flat_map(|declaration| fields(declaration, FIELD_NAME));
    let receiver = field(caller, FIELD_RECEIVER)
        .map(named_children)
        .unwrap_or_default()
        .into_iter()
        .filter_map(|param| field(param, FIELD_TYPE))
        .filter_map(|ty| match ty.kind() {
            POINTER_TYPE => ty.named_child(0),
            _ => Some(ty),
        })
        .filter_map(|ty| field(ty, FIELD_TYPE_ARGUMENTS))
        .flat_map(named_children);
    own.chain(receiver).any(|node| text(node, source) == name)
}

fn range_slots(type_node: Node<'_>, source: &[u8]) -> Option<Slots> {
    match type_node.kind() {
        // Go permits *[N]T in a range clause, but not *[]T or *map[K]T.
        POINTER_TYPE => named_children(type_node)
            .into_iter()
            .find(|child| child.kind() == ARRAY_TYPE)
            .and_then(|array| range_slots(array, source)),
        SLICE_TYPE | ARRAY_TYPE => {
            Some((None, element_name(field(type_node, FIELD_ELEMENT), source)))
        }
        MAP_TYPE => Some((
            element_name(field(type_node, FIELD_KEY), source),
            element_name(field(type_node, FIELD_VALUE), source),
        )),
        CHANNEL_TYPE => Some((element_name(field(type_node, FIELD_VALUE), source), None)),
        _ => None,
    }
}

/// Declared slice and array elements for this file. The ordinary
/// field type table strips the container, so it cannot distinguish T from []T.
pub fn indexed_fields(mut node: Node<'_>, source: &[u8]) -> HashMap<(String, String), String> {
    while let Some(parent) = node.parent() {
        node = parent;
    }
    let mut found = HashMap::new();
    for spec in named_children(node)
        .into_iter()
        .flat_map(named_children)
        .filter(|n| n.kind() == TYPE_SPEC)
    {
        let Some(body) = field(spec, FIELD_TYPE).filter(|n| n.kind() == STRUCT_TYPE) else {
            continue;
        };
        let Some(owner) = field(spec, FIELD_NAME).and_then(|n| name_text(n, source)) else {
            continue;
        };
        let Some(list) = named_children(body)
            .into_iter()
            .find(|n| n.kind() == FIELD_DECLARATION_LIST)
        else {
            continue;
        };
        for decl in named_children(list)
            .into_iter()
            .filter(|n| n.kind() == FIELD_DECLARATION)
        {
            let Some(element) = indexed_element(decl, source) else {
                continue;
            };
            for name in fields(decl, FIELD_NAME) {
                found.insert((owner.clone(), text(name, source)), element.clone());
            }
        }
    }
    found
}

fn indexed_element(decl: Node<'_>, source: &[u8]) -> Option<String> {
    written_element(field(decl, FIELD_TYPE)?, source)
}

fn written_element(ty: Node<'_>, source: &[u8]) -> Option<String> {
    if !matches!(ty.kind(), SLICE_TYPE | ARRAY_TYPE) {
        return None;
    }
    range_slots(ty, source)?.1
}

/// The element type of the slice or array `name` is declared as where
/// `point` reads it.
pub fn visible_element(
    bindings: &Bindings<'_>,
    name: &str,
    point: usize,
    source: &[u8],
) -> Option<String> {
    written_element(visible_type(bindings, name, point, source)?, source)
}

fn declared_slots(declaration: Node<'_>, source: &[u8]) -> Option<Slots> {
    let type_node = field(declaration, FIELD_TYPE)?;
    if declaration.kind() == VARIADIC_PARAMETER_DECLARATION {
        return Some((None, element_name(Some(type_node), source)));
    }
    if matches!(declaration.kind(), PARAMETER_DECLARATION | VAR_SPEC) {
        return range_slots(type_node, source);
    }
    None
}

fn range_clauses(body: Node<'_>) -> Vec<Node<'_>> {
    let mut clauses = Vec::new();
    let mut stack = vec![body];
    while let Some(node) = stack.pop() {
        if node.kind() == RANGE_CLAUSE {
            clauses.push(node);
        }
        stack.extend(named_children(node));
    }
    clauses
}

fn declares(clause: Node<'_>) -> bool {
    children(clause)
        .iter()
        .any(|child| child.kind() == DECLARE_ASSIGN)
}

fn ranged_slots(clause: Node<'_>, bindings: &Bindings<'_>, source: &[u8]) -> Option<Slots> {
    let ranged = field(clause, FIELD_RIGHT).filter(|node| node.kind() == IDENTIFIER)?;
    let name = name_text(ranged, source).unwrap_or_default();
    let declaration = declaration_at(bindings, &name, ranged.start_byte())?;
    declared_slots(declaration, source)
}

fn bound_types(left: Node<'_>, slots: &Slots, source: &[u8]) -> Vec<(String, String)> {
    let slots = [slots.0.clone(), slots.1.clone()];
    named_children(left)
        .into_iter()
        .zip(slots)
        .filter(|(bound, _)| bound.kind() == IDENTIFIER)
        .filter_map(|(bound, type_name)| {
            let name = name_text(bound, source)?;
            (name != BLANK).then(|| (name, type_name.unwrap_or_default()))
        })
        .collect()
}

/// `_declarations`: in source order, the bindings that declare a variable.
fn declarations<'t>(found: &[((usize, usize), Node<'t>)]) -> Vec<((usize, usize), Node<'t>)> {
    let mut sorted: Vec<((usize, usize), Node<'t>)> = found.to_vec();
    sorted.sort_by_key(|(_, declaration)| declaration.start_byte());
    let mut scopes: HashSet<usize> = HashSet::new();
    let mut out = Vec::new();
    for (span, declaration) in sorted {
        let Some(scope) = binding_scope(declaration) else {
            continue;
        };
        if scopes.insert(scope.id()) {
            out.push((span, declaration));
        }
    }
    out
}

/// What a value is built as, for a span binding (`value_type`), with the
/// types already inferred for the caller's declarations.
pub trait ValueType {
    fn value_type(&self, value: Node<'_>) -> Option<String>;
    fn span_type(&self, type_name: &str) -> String;
    fn declared_types(&self) -> &DeclaredTypes;
}

/// The type inferred for each declaration of a caller, by its node and the
/// name: `x := x.Next()` in a nested block reads the enclosing block's `x`,
/// so without it each declaration infers every one above it again.
#[derive(Default)]
pub struct DeclaredTypes(RefCell<HashMap<(usize, String), Option<String>>>);

fn declared_type(
    declaration: Node<'_>,
    name: &str,
    typer: &dyn ValueType,
    source: &[u8],
) -> Option<String> {
    let key = (declaration.id(), name.to_owned());
    if let Some(found) = typer.declared_types().0.borrow().get(&key) {
        return found.clone();
    }
    let found = infer_declared_type(declaration, name, typer, source);
    typer
        .declared_types()
        .0
        .borrow_mut()
        .insert(key, found.clone());
    found
}

fn infer_declared_type(
    declaration: Node<'_>,
    name: &str,
    typer: &dyn ValueType,
    source: &[u8],
) -> Option<String> {
    if matches!(declaration.kind(), PARAMETER_DECLARATION | VAR_SPEC) {
        return field(declaration, FIELD_TYPE).and_then(|ty| written_type_text(ty, source));
    }
    if declaration.kind() != SHORT_VAR_DECLARATION {
        return None;
    }
    let left = field(declaration, FIELD_LEFT)?;
    let right = field(declaration, FIELD_RIGHT)?;
    let names: Vec<Option<String>> = named_children(left)
        .into_iter()
        .map(|child| name_text(child, source))
        .collect();
    let values = named_children(right);
    let index = names
        .iter()
        .position(|held| held.as_deref() == Some(name))
        .unwrap_or(values.len());
    values.get(index).and_then(|value| typer.value_type(*value))
}

/// `declared_type_at`.
pub fn declared_type_at(
    bindings: &Bindings<'_>,
    name: &str,
    point: usize,
    typer: &dyn ValueType,
    source: &[u8],
) -> Option<String> {
    let found = bindings.declarations(name);
    if found.len() < 2 {
        return None;
    }
    let mut best: Option<(usize, Node<'_>)> = None;
    for (span, declaration) in found.iter() {
        if span.0 <= point && point < span.1 && best.is_none_or(|(start, _)| span.0 > start) {
            best = Some((span.0, *declaration));
        }
    }
    let (_, declaration) = best?;
    if declaration.kind() == RANGE_CLAUSE {
        let left = field(declaration, FIELD_LEFT);
        let slots = ranged_slots(declaration, bindings, source).unwrap_or((None, None));
        let bound = left
            .map(|left| bound_types(left, &slots, source))
            .unwrap_or_default();
        return get(&bound, name)
            .filter(|ty| !ty.is_empty())
            .map(str::to_owned);
    }
    declared_type(declaration, name, typer, source)
}

/// `conflicting_declaration_spans` with no assignments.
fn conflicting_spans(name: &str, spans: Vec<(usize, usize, String)>) -> Vec<SpanBinding> {
    let distinct: std::collections::HashSet<&String> = spans
        .iter()
        .map(|(_, _, ty)| ty)
        .filter(|ty| !ty.is_empty())
        .collect();
    if distinct.len() < 2 {
        return Vec::new();
    }
    spans
        .into_iter()
        .map(|(start, end, ty)| (start, end, name.to_owned(), ty))
        .collect()
}

fn without(scope: (usize, usize), mut holes: Vec<(usize, usize)>) -> Vec<(usize, usize)> {
    holes.sort();
    let mut remaining = Vec::new();
    let mut start = scope.0;
    for (hole_start, hole_end) in holes {
        if hole_start > start {
            remaining.push((start, hole_start));
        }
        start = start.max(hole_end);
    }
    if start < scope.1 {
        remaining.push((start, scope.1));
    }
    remaining
}

/// `local_span_bindings`: the range variables' bindings and the
/// redeclared names' bindings, over the caller's `bindings`.
pub fn span_bindings(
    caller: Node<'_>,
    bindings: &Bindings<'_>,
    typer: &dyn ValueType,
    source: &[u8],
) -> Vec<SpanBinding> {
    let mut spans: Vec<SpanBinding> = Vec::new();
    // range_span_bindings
    if let Some(body) = field(caller, FIELD_BODY) {
        for clause in range_clauses(body)
            .into_iter()
            .filter(|clause| declares(*clause))
        {
            let (Some(left), Some(parent)) = (field(clause, FIELD_LEFT), clause.parent()) else {
                continue;
            };
            let slots = ranged_slots(clause, bindings, source).unwrap_or((None, None));
            let scope = (clause.end_byte(), parent.end_byte());
            for (name, type_name) in bound_types(left, &slots, source) {
                let shadows: Vec<((usize, usize), Node<'_>)> = bindings
                    .get(&name)
                    .into_iter()
                    .flatten()
                    .filter(|(span, declaration)| {
                        declaration.id() != clause.id() && scope.0 <= span.0 && span.0 < scope.1
                    })
                    .copied()
                    .collect();
                let holes = shadows.iter().map(|(span, _)| *span).collect();
                let span_type = typer.span_type(&type_name);
                for (start, end) in without(scope, holes) {
                    spans.push((start, end, name.clone(), span_type.clone()));
                }
                for (span, declaration) in &shadows {
                    let declared = declared_type(*declaration, &name, typer, source)
                        .unwrap_or_else(|| UNTYPED.to_owned());
                    spans.push((span.0, span.1, name.clone(), typer.span_type(&declared)));
                }
            }
        }
    }
    // redeclared_span_bindings, in the bindings' order.
    for (name, _) in iter_in_walk_order(bindings) {
        let declared = bindings.declarations(name);
        if declared.len() < 2 {
            for &(span, declaration) in declared.iter() {
                if declaration.kind() == PARAMETER_DECLARATION
                    && declaration
                        .parent()
                        .and_then(|list| list.parent())
                        .is_some_and(|owner| owner.kind() == FUNC_LITERAL)
                {
                    if let Some(ty) = declared_type(declaration, name, typer, source) {
                        spans.push((span.0, span.1, name.clone(), typer.span_type(&ty)));
                    }
                }
            }
            continue;
        }
        let typed: Vec<(usize, usize, String)> = declared
            .iter()
            .filter(|(_, declaration)| declaration.kind() != RANGE_CLAUSE)
            .map(|(span, declaration)| {
                let ty = declared_type(*declaration, name, typer, source).unwrap_or_default();
                (span.0, span.1, typer.span_type(&ty))
            })
            .collect();
        spans.extend(conflicting_spans(name, typed));
    }
    spans
}

/// A bindings map's names in the order Python's dict holds them.
pub fn iter_in_walk_order<'b, 't>(
    bindings: &'b Bindings<'t>,
) -> Vec<(&'b String, &'b [Declared<'t>])> {
    bindings
        .order
        .iter()
        .filter_map(|name| bindings.map.get_key_value(name))
        .map(|(name, found)| (name, found.as_slice()))
        .collect()
}

// Local names (`binds_locally`, `_signature_names`, `_declared_names`).

fn signature_names(function: Node<'_>, source: &[u8]) -> Vec<String> {
    let mut names = Vec::new();
    for name in [FIELD_RECEIVER, FIELD_PARAMETERS, FIELD_RESULT] {
        let Some(params) = field(function, name).filter(|p| p.kind() == PARAMETER_LIST) else {
            continue;
        };
        for param in named_children(params) {
            if matches!(
                param.kind(),
                PARAMETER_DECLARATION | VARIADIC_PARAMETER_DECLARATION
            ) {
                names.extend(identifier_texts(&fields(param, FIELD_NAME), source));
            }
        }
    }
    names
}

fn identifier_texts(nodes: &[Node<'_>], source: &[u8]) -> Vec<String> {
    nodes
        .iter()
        .filter(|node| node.kind() == IDENTIFIER)
        .filter_map(|node| name_text(*node, source))
        .collect()
}

fn declared_names(parent: Node<'_>, statement: Node<'_>, source: &[u8]) -> Vec<String> {
    match statement.kind() {
        SHORT_VAR_DECLARATION | RANGE_CLAUSE | RECEIVE_STATEMENT => {
            return field(statement, FIELD_LEFT)
                .map(|left| identifier_texts(&named_children(left), source))
                .unwrap_or_default();
        }
        VAR_DECLARATION | CONST_DECLARATION => {
            let mut names = Vec::new();
            for child in named_children(statement) {
                let specs = if child.kind() == VAR_SPEC_LIST {
                    named_children(child)
                } else {
                    vec![child]
                };
                for spec in specs {
                    if matches!(spec.kind(), VAR_SPEC | CONST_SPEC) {
                        names.extend(identifier_texts(&fields(spec, FIELD_NAME), source));
                    }
                }
            }
            return names;
        }
        FOR_CLAUSE => {
            return field(statement, FIELD_INITIALIZER)
                .map(|initializer| declared_names(statement, initializer, source))
                .unwrap_or_default();
        }
        _ => {}
    }
    if parent.kind() == TYPE_SWITCH_STATEMENT && field(parent, FIELD_ALIAS) == Some(statement) {
        return identifier_texts(&named_children(statement), source);
    }
    Vec::new()
}

/// `binds_locally`: whether `name`, used at `node`, is bound inside its
/// function rather than at package level.
pub fn binds_locally(node: Node<'_>, name: &str, source: &[u8]) -> bool {
    let mut child = node;
    let mut parent = node.parent();
    while let Some(current) = parent.filter(|p| p.kind() != SOURCE_FILE) {
        if FUNCTION_TYPES.contains(&current.kind()) {
            if signature_names(current, source)
                .iter()
                .any(|held| held == name)
            {
                return true;
            }
            if current.kind() != FUNC_LITERAL {
                return false;
            }
        } else if children(current)
            .into_iter()
            .filter(|sibling| sibling.end_byte() <= child.start_byte())
            .any(|sibling| {
                declared_names(current, sibling, source)
                    .iter()
                    .any(|held| held == name)
            })
        {
            return true;
        }
        child = current;
        parent = current.parent();
    }
    false
}
