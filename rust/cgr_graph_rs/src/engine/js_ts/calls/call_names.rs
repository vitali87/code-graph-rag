//! What a call is written as (`_get_call_target_name` in
//! `call_processor.py`): the name its callee spells, a cast's type in place
//! of the receiver it is made on, the bound function in place of its `bind`.

use tree_sitter::Node;

use super::annotations::{is_member_preserving, named_type_text};
use super::nodes::{constructor_of, field_name, method_call, name_of, CASTS, DOT};
use super::receivers::{cast_type, member_name};
use super::types::{member_of, Typer};
use crate::engine::go::extract::{children, named_children};
use crate::engine::js_ts::extract::kind_in;
use crate::engine::js_ts::syntax as sx;

/// The operators a call with type arguments is parsed under
/// (`cs.TS_JS_PREFIXED_CALLEES`).
const PREFIXES: [&str; 2] = [sx::AWAIT_EXPRESSION, sx::UNARY_EXPRESSION];
/// The functions that can be invoked where they are written.
const INVOCABLE: [&str; 2] = [sx::FUNCTION_EXPRESSION, sx::GENERATOR_FUNCTION];
/// `cs.JS_FUNCTION_PROTOTYPE_METHODS`.
pub(super) const BINDERS: [&str; 3] = ["bind", "call", "apply"];

/// What an invoked function's name starts with: a function or an arrow in
/// parentheses, and a function without (`cs.IIFE_FUNC_PREFIX` and its like).
const INVOKED_FUNCTION: &str = "iife_func_";
const INVOKED_ARROW: &str = "iife_arrow_";
const INVOKED_DIRECT: &str = "iife_direct_";
pub(super) const INVOKED: [&str; 3] = [INVOKED_FUNCTION, INVOKED_ARROW, INVOKED_DIRECT];

/// The name a function invoked where it is written registers under, by its
/// place.
fn invoked_name(prefix: &str, function: Node<'_>) -> String {
    let start = function.start_position();
    format!("{prefix}{}_{}", start.row, start.column)
}

/// `_unwrap_bound_function`: the `fn` of `fn.bind(ctx)`.
fn bound_function<'t>(node: Node<'t>, source: &[u8]) -> Option<Node<'t>> {
    if node.kind() != sx::CALL_EXPRESSION {
        return None;
    }
    node.child_by_field_name(sx::FIELD_FUNCTION)
        .filter(|callee| callee.kind() == sx::MEMBER_EXPRESSION)
        .filter(|callee| {
            member_name(*callee, source).is_some_and(|member| BINDERS.contains(&member.as_str()))
        })?
        .child_by_field_name(sx::FIELD_OBJECT)
}

/// `_peel_bound_callable`: the function under every `bind` and cast.
fn unbound<'t>(node: Node<'t>, source: &[u8]) -> Node<'t> {
    let mut node = node;
    loop {
        while let Some(inner) = node.named_child(0).filter(|_| kind_in(node, &CASTS)) {
            node = inner;
        }
        match bound_function(node, source) {
            Some(bound) => node = bound,
            None => return node,
        }
    }
}

/// `_prefixed_generic_callee`: `client.call` of `await client.call<number>(x)`,
/// which the grammar reads as a call of `await client.call`.
fn under_prefixes(callee: Node<'_>) -> Option<Node<'_>> {
    callee
        .parent()?
        .child_by_field_name(sx::FIELD_TYPE_ARGUMENTS)?;
    let mut operand = callee;
    while kind_in(operand, &PREFIXES) {
        operand = if operand.kind() == sx::UNARY_EXPRESSION {
            operand.child_by_field_name(sx::FIELD_ARGUMENT)?
        } else {
            named_children(operand).pop()?
        };
    }
    Some(operand)
}

impl<'t> Typer<'_, 't> {
    /// `_read_call_name`: the name a call calls; None for one that has none.
    pub fn call_name(self, call: Node<'t>) -> Option<String> {
        let name = self.written_name(call)?;
        Some(self.without_utility_cast(call, &name).unwrap_or(name))
    }

    /// `_get_call_target_name`.
    fn written_name(self, call: Node<'t>) -> Option<String> {
        let source = self.source();
        if let Some(callee) = call.child_by_field_name(sx::FIELD_FUNCTION) {
            if callee.kind() == sx::PARENTHESIZED_EXPRESSION {
                return self.invoked_in_parentheses(callee);
            }
            if kind_in(callee, &INVOCABLE) {
                // A named one is known by its own name, which the graph
                // finds by its place.
                let is_named = callee.child_by_field_name(sx::FIELD_NAME).is_some();
                return (!is_named).then(|| invoked_name(INVOKED_DIRECT, callee));
            }
            let name = self.callee_name(callee);
            if name.is_some() {
                return name;
            }
        }
        if call.kind() == sx::NEW_EXPRESSION {
            let constructed = constructor_of(call).and_then(|node| name_of(node, source));
            if constructed.is_some() {
                return constructed;
            }
        }
        field_name(call, sx::FIELD_NAME, source)
    }

    /// `_get_iife_target_name`.
    fn invoked_in_parentheses(self, callee: Node<'t>) -> Option<String> {
        children(callee).into_iter().find_map(|child| {
            if child.kind() == sx::ARROW_FUNCTION {
                return Some(Some(invoked_name(INVOKED_ARROW, child)));
            }
            kind_in(child, &INVOCABLE).then(|| {
                let is_named = child.child_by_field_name(sx::FIELD_NAME).is_some();
                (!is_named).then(|| invoked_name(INVOKED_FUNCTION, child))
            })
        })?
    }

    /// `_function_field_call_name`.
    fn callee_name(self, callee: Node<'t>) -> Option<String> {
        let source = self.source();
        match callee.kind() {
            sx::MEMBER_EXPRESSION => self
                .cast_call_name(callee)
                .or_else(|| method_call(callee, source)),
            sx::IDENTIFIER => name_of(callee, source),
            sx::AWAIT_EXPRESSION | sx::UNARY_EXPRESSION => {
                self.callee_name(under_prefixes(callee)?)
            }
            sx::CALL_EXPRESSION => {
                bound_function(callee, source)?;
                name_of(unbound(callee, source), source)
            }
            _ => None,
        }
    }

    /// `_js_member_callee`: the member a call reads its function from.
    pub fn member_callee(self, call: Node<'t>) -> Option<Node<'t>> {
        let mut callee = call.child_by_field_name(sx::FIELD_FUNCTION)?;
        if kind_in(callee, &PREFIXES) {
            callee = under_prefixes(callee)?;
        }
        (callee.kind() == sx::MEMBER_EXPRESSION).then_some(callee)
    }

    /// `_ts_cast_receiver_call_name`: `(s as Service).handle` is
    /// `Service.handle`; None for a cast to no class of the module.
    pub fn cast_call_name(self, member: Node<'t>) -> Option<String> {
        let target = cast_type(member)?;
        self.typed_call_name(member, target)
    }

    fn typed_call_name(self, member: Node<'t>, target: Node<'t>) -> Option<String> {
        let class = named_type_text(target, self.source())?;
        let head = class.split(DOT).next().unwrap_or(&class);
        if self.names_scoped_type(target, head) {
            return None;
        }
        Some(member_of(&class, &member_name(member, self.source())?))
    }

    /// `_ts_utility_cast_call_name`: `(s as Readonly<Service>).handle()`
    /// calls `Service.handle`, unless the name is a type of the module's.
    fn without_utility_cast(self, call: Node<'t>, name: &str) -> Option<String> {
        let head = name.split(DOT).next().unwrap_or(name);
        if !is_member_preserving(head) {
            return None;
        }
        let member = call
            .child_by_field_name(sx::FIELD_FUNCTION)
            .filter(|callee| callee.kind() == sx::MEMBER_EXPRESSION)?;
        let target = self.without_utilities(cast_type(member)?)?;
        self.typed_call_name(member, target)
    }
}
