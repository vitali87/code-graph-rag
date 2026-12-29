//! The class a JS/TS callable with no return annotation returns, as its
//! `return` statements tell (`_analyze_return_statements`): `return new C()`,
//! `return this`, or `return x` where the callable's own body constructs `x`
//! (the cache-then-construct factory, issue #992).

use std::cell::OnceCell;
use std::collections::{BTreeSet, HashMap};

use tree_sitter::Node;

use super::nodes::{constructor_name, name_of, pattern_names, preorder, CALLABLES, CASTS, DOT};
use super::scopes::{is_lexical, scope_span, span_of, Span};
use super::types::Typer;
use crate::engine::go::extract::{children, text};
use crate::engine::js_ts::extract::{kind_in, same};
use crate::engine::js_ts::syntax as sx;
use crate::engine::merge::registry::last_part;

/// How the JavaScript grammar reads the `await` of `await (X)()`: an
/// identifier called with `X` (`cs.JS_AWAIT_IDENTIFIER`).
const AWAIT: &str = "await";
const RETURN: &str = "return";

/// A declaration of a name: the scope it governs, and the `new` that
/// initialises it.
struct Declared<'t> {
    span: Span,
    constructed: Option<Node<'t>>,
}

/// `_js_ctor_binding_index`: every declaration of every name of a callable's
/// own body, and every `x = new C(..)`, with where it is written.
#[derive(Default)]
struct Constructions<'t> {
    declared: HashMap<String, Vec<Declared<'t>>>,
    assigned: HashMap<String, Vec<(usize, Node<'t>)>>,
}

/// The one class every return of `callable` hands back; None where they
/// differ or name none.
pub fn analyzed<'t>(
    typer: Typer<'_, 't>,
    callable: Node<'t>,
    qualified_name: &str,
) -> Option<String> {
    let reading = Reading {
        typer,
        callable,
        qualified_name,
        constructions: OnceCell::new(),
    };
    let found: BTreeSet<String> = preorder(callable)
        .filter(|node| node.kind() == sx::RETURN_STATEMENT)
        .filter_map(|node| reading.return_type(node))
        .collect();
    let mut found = found.into_iter();
    let first = found.next()?;
    found.next().is_none().then_some(first)
}

struct Reading<'c, 't, 'q> {
    typer: Typer<'c, 't>,
    callable: Node<'t>,
    qualified_name: &'q str,
    constructions: OnceCell<Constructions<'t>>,
}

impl<'t> Reading<'_, 't, '_> {
    /// What a return hands back, when it is the callable's own or that of a
    /// function it calls on the spot and returns the value of.
    fn return_type(&self, node: Node<'t>) -> Option<String> {
        let is_own = self
            .typer
            .returns_from(node)
            .is_some_and(|owner| same(owner, self.callable));
        if !is_own && !self.is_invoked_return(node) {
            return None;
        }
        children(node)
            .into_iter()
            .filter(|child| child.kind() != RETURN)
            .find_map(|child| {
                self.child_type(child, is_own)
                    .filter(|found| !found.is_empty())
            })
    }

    /// `_return_child_type`.
    fn child_type(&self, child: Node<'t>, is_own: bool) -> Option<String> {
        let source = self.typer.source();
        if let Some(evident) = self.evident_type(child) {
            if child.kind() == sx::NEW_EXPRESSION {
                return Some(self.typer.scoped_class(child, &evident).unwrap_or(evident));
            }
            return Some(evident);
        }
        // An immediately called function's `return x` reads its own locals.
        if !is_own || child.kind() != sx::IDENTIFIER {
            return None;
        }
        let name = name_of(child, source)?;
        let constructions = self.constructions.get_or_init(|| self.constructions());
        let constructed = constructions.reaching(&name, child.start_byte(), source)?;
        let class = constructor_name(constructed, source)?;
        Some(
            self.typer
                .scoped_class(constructed, &class)
                .unwrap_or(class),
        )
    }

    /// `analyze_return_expression`: a construction's class, or the
    /// callable's own class for `this` and a member of it or of the class
    /// itself.
    fn evident_type(&self, value: Node<'t>) -> Option<String> {
        let source = self.typer.source();
        let class = || {
            let (class, _) = self.qualified_name.rsplit_once(DOT)?;
            Some(class.to_owned())
        };
        match value.kind() {
            sx::NEW_EXPRESSION => constructor_name(value, source),
            sx::THIS => class(),
            sx::MEMBER_EXPRESSION => {
                let object = value.child_by_field_name(sx::FIELD_OBJECT)?;
                match object.kind() {
                    sx::THIS => class(),
                    sx::IDENTIFIER => {
                        class().filter(|class| text(object, source) == last_part(class))
                    }
                    _ => None,
                }
            }
            _ => None,
        }
    }

    /// `_iife_return_of`: whether the function a return belongs to is
    /// called on the spot and the callable itself returns that call's value.
    fn is_invoked_return(&self, node: Node<'t>) -> bool {
        self.typer
            .returns_from(node)
            .and_then(|owner| self.invocation_of(owner))
            .and_then(|call| self.consuming_return(call))
            .and_then(|consumer| self.typer.returns_from(consumer))
            .is_some_and(|owner| same(owner, self.callable))
    }

    /// `_js_enclosing_invocation`: the call whose callee `owner` is, under
    /// wrappers that keep its value.
    fn invocation_of(&self, owner: Node<'t>) -> Option<Node<'t>> {
        let file = self.typer.file;
        let mut node = owner;
        let mut current = file.parent(owner);
        while let Some(here) = current {
            if is_transparent(here) {
                node = here;
            } else if here.kind() == sx::ARGUMENTS {
                node = self.await_call(here)?;
            } else {
                let is_callee = here.kind() == sx::CALL_EXPRESSION
                    && here
                        .child_by_field_name(sx::FIELD_FUNCTION)
                        .is_some_and(|callee| same(callee, node));
                return is_callee.then_some(here);
            }
            current = file.parent(node);
        }
        None
    }

    /// `_js_await_call`: the call of an identifier spelled `await` these
    /// arguments are of.
    fn await_call(&self, arguments: Node<'t>) -> Option<Node<'t>> {
        let call = self
            .typer
            .file
            .parent(arguments)
            .filter(|call| call.kind() == sx::CALL_EXPRESSION)?;
        let callee = call
            .child_by_field_name(sx::FIELD_FUNCTION)
            .filter(|callee| callee.kind() == sx::IDENTIFIER)?;
        (text(callee, self.typer.source()) == AWAIT).then_some(call)
    }

    /// `_js_value_consumer_return`: the return a call's value goes to.
    fn consuming_return(&self, call: Node<'t>) -> Option<Node<'t>> {
        let file = self.typer.file;
        let mut current = file.parent(call);
        while let Some(here) =
            current.filter(|here| is_transparent(*here) || here.kind() == sx::AWAIT_EXPRESSION)
        {
            current = file.parent(here);
        }
        current.filter(|here| here.kind() == sx::RETURN_STATEMENT)
    }

    fn constructions(&self) -> Constructions<'t> {
        let source = self.typer.source();
        let mut found = Constructions::default();
        let mut pending = children(self.callable);
        while let Some(node) = pending.pop() {
            match node.kind() {
                kind if CALLABLES.contains(&kind) => continue,
                sx::VARIABLE_DECLARATOR => self.declare_variables(node, &mut found),
                sx::ASSIGNMENT_EXPRESSION => {
                    let target = node
                        .child_by_field_name(sx::FIELD_LEFT)
                        .filter(|target| target.kind() == sx::IDENTIFIER)
                        .and_then(|target| name_of(target, source));
                    if let (Some(name), Some(value)) = (target, constructed(node, sx::FIELD_RIGHT))
                    {
                        found
                            .assigned
                            .entry(name)
                            .or_default()
                            .push((node.start_byte(), value));
                    }
                }
                sx::FOR_IN_STATEMENT => {
                    let span = node.child_by_field_name(sx::FIELD_KIND).map(|kind| {
                        if kind.kind() == sx::VAR {
                            span_of(self.callable)
                        } else {
                            span_of(node)
                        }
                    });
                    let left = node.child_by_field_name(sx::FIELD_LEFT);
                    if let (Some(span), Some(left)) = (span, left) {
                        found.declare(left, span, None, source);
                    }
                }
                sx::CATCH_CLAUSE => {
                    if let Some(parameter) = node.child_by_field_name(sx::FIELD_PARAMETER) {
                        found.declare(parameter, span_of(node), None, source);
                    }
                }
                _ => {}
            }
            pending.extend(children(node));
        }
        found
    }

    /// `_index_ctor_declarator`. A pattern introduces its names with values
    /// no construction can be told of.
    fn declare_variables(&self, node: Node<'t>, found: &mut Constructions<'t>) {
        let Some(target) = node.child_by_field_name(sx::FIELD_NAME) else {
            return;
        };
        let span = if is_lexical(self.typer.file, node) {
            scope_span(self.typer.file, node, self.callable)
        } else {
            span_of(self.callable)
        };
        let value = (target.kind() == sx::IDENTIFIER)
            .then(|| constructed(node, sx::FIELD_VALUE))
            .flatten();
        found.declare(target, span, value, self.typer.source());
    }
}

/// The `new` a node's field holds.
fn constructed<'t>(node: Node<'t>, field: &str) -> Option<Node<'t>> {
    node.child_by_field_name(field)
        .filter(|value| value.kind() == sx::NEW_EXPRESSION)
}

fn is_transparent(node: Node<'_>) -> bool {
    node.kind() == sx::PARENTHESIZED_EXPRESSION || kind_in(node, &CASTS)
}

impl<'t> Constructions<'t> {
    fn declare(
        &mut self,
        target: Node<'t>,
        span: Span,
        constructed: Option<Node<'t>>,
        source: &[u8],
    ) {
        for name in pattern_names(target, source) {
            self.declared
                .entry(name)
                .or_default()
                .push(Declared { span, constructed });
        }
    }

    /// `_js_constructed_for`: the construction that reaches a read of the
    /// name at a byte, when every one of the variable's names one class. One
    /// whose class cannot be named disagrees with any.
    fn reaching(&self, name: &str, at: usize, source: &[u8]) -> Option<Node<'t>> {
        let declared = self.declared.get(name).map_or(&[][..], Vec::as_slice);
        let scope = innermost(declared, at);
        let initial = declared
            .iter()
            .filter(|entry| scope == Some(entry.span))
            .filter_map(|entry| entry.constructed);
        let assigned = self.assigned.get(name).into_iter().flatten();
        let written = assigned
            .filter(|(site, _)| innermost(declared, *site) == scope)
            .map(|(_, value)| *value);
        let mut constructions = initial.chain(written);
        let first = constructions.next()?;
        let class = constructor_name(first, source)?;
        constructions
            .all(|value| constructor_name(value, source).as_ref() == Some(&class))
            .then_some(first)
    }
}

/// `_js_innermost_scope`: of the scopes a name's declarations govern, the
/// innermost around a byte.
fn innermost(declared: &[Declared<'_>], at: usize) -> Option<Span> {
    declared
        .iter()
        .map(|entry| entry.span)
        .filter(|(start, end)| *start <= at && at < *end)
        .min_by_key(|(start, end)| (std::cmp::Reverse(*start), *end))
}
