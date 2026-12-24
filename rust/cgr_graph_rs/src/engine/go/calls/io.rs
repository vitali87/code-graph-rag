//! What the I/O group's walks read of a Go caller until phase 5
//! (docs/reports/PHASE3_GO.md, section 5): with the `io` group on, Python's
//! I/O access, RPC exposure and flow walks still run on each Go caller,
//! but read what Go's analysis knows of it from the engine. The call pass
//! lists each caller as `process_calls_in_file` reaches it, with where its
//! node lies, its local variable types, its positional parameter slots, and
//! the callee the flow walk's `resolve_function_call` would bind each call
//! under it to.

use tree_sitter::Node;

use super::infer::{children, field, named_children, text};
use super::resolve::{Callee, Locals, Resolution};
use super::walk::callee_name_node;
use crate::engine::go::syntax::{
    CALL_EXPRESSION, FIELD_FUNCTION, FIELD_PARAMETERS, FUNCTION_DECLARATION, IDENTIFIER,
    METHOD_DECLARATION, PARAMETER_DECLARATION, VARIADIC_PARAMETER_DECLARATION,
};

/// A caller's positional parameter slots (`go_positional_parameter_slots`):
/// one per formal slot, None where it binds no name, and the index of its
/// variadic slot.
pub type Slots = (Vec<Option<String>>, Option<usize>);

/// Where a call sits, as the type checker keys its sites: the line from 1
/// and byte column of its callee's name token, and that name. A callee
/// with no name token (a function literal, a call's result) is keyed by
/// where it starts and its whole text.
pub type SiteKey = (usize, usize, String);

/// One Go caller as the I/O group's walks take it.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct IoCaller {
    /// The caller node's kind and byte span, by which Python finds it.
    pub kind: String,
    pub start_byte: usize,
    pub end_byte: usize,
    pub qualified_name: String,
    /// `Module` for the file's own module-scope pass, else the caller's
    /// label.
    pub label: &'static str,
    /// The type a method's calls are made in (`class_context`).
    pub class_context: Option<String>,
    /// The flat map `_caller_local_types` builds, in its order.
    pub locals: Locals,
    pub slots: Slots,
    /// The callee of each call under the caller that the flow walk may
    /// ask of, with its verdict, in source order.
    pub callees: Vec<(SiteKey, Option<Callee>, Resolution)>,
}

/// `go_positional_parameter_slots`.
pub fn parameter_slots(function: Node<'_>, source: &[u8]) -> Slots {
    let Some(params) = field(function, FIELD_PARAMETERS) else {
        return (Vec::new(), None);
    };
    let mut names = Vec::new();
    let mut variadic = None;
    for declaration in named_children(params) {
        let identifiers = || {
            children(declaration)
                .into_iter()
                .filter(|child| child.kind() == IDENTIFIER)
        };
        match declaration.kind() {
            PARAMETER_DECLARATION => {
                // `a, b int` is one declaration of two slots; `int` alone
                // is one unnamed slot.
                let before = names.len();
                names.extend(identifiers().map(|ident| Some(text(ident, source))));
                if names.len() == before {
                    names.push(None);
                }
            }
            VARIADIC_PARAMETER_DECLARATION => {
                variadic.get_or_insert(names.len());
                names.push(identifiers().next().map(|ident| text(ident, source)));
            }
            _ => {}
        }
    }
    (names, variadic)
}

/// The calls the flow walk reads under `caller`, in source order: every
/// call but those inside a nested function declaration, which is a caller
/// of its own (`has_own_pass`); a function literal is walked with its
/// enclosing caller.
pub fn flow_calls(caller: Node<'_>) -> Vec<Node<'_>> {
    let mut found = Vec::new();
    let mut stack = vec![caller];
    while let Some(node) = stack.pop() {
        if node != caller && matches!(node.kind(), FUNCTION_DECLARATION | METHOD_DECLARATION) {
            continue;
        }
        if node.kind() == CALL_EXPRESSION {
            found.push(node);
        }
        stack.extend(children(node).into_iter().rev());
    }
    found
}

/// The text the flow walk resolves a call by (`call_name`): its callee's.
pub fn flow_call_name(call: Node<'_>, source: &[u8]) -> Option<String> {
    field(call, FIELD_FUNCTION).map(|callee| text(callee, source))
}

/// A call's key (`SiteKey`).
pub fn site_key(call: Node<'_>, source: &[u8]) -> Option<SiteKey> {
    let callee = field(call, FIELD_FUNCTION)?;
    let (node, name) = match callee_name_node(Some(callee)) {
        Some(token) => (token, text(token, source)),
        None => (callee, text(callee, source)),
    };
    let point = node.start_position();
    Some((point.row + 1, point.column, name))
}
