//! The names a JS/TS callable binds, and where in it each holds: the
//! binding indexes of `JsTypeInferenceEngine` (`_js_build_binding_index`,
//! `_js_bound_by_enclosing_callable`, `_js_bound_by_enclosing_scope`), which
//! say whether a name read somewhere is the module's or a nearer one.

use std::collections::HashMap;

use tree_sitter::Node;

use super::file::File;
use super::nodes::{
    field_name, inner_children, pattern_names, CALLABLES, CLASSES, CLASS_DECLARATIONS, HOISTED,
    SELF_NAMED,
};
use crate::engine::go::extract::{named_children, text};
use crate::engine::js_ts::extract::{kind_in, same};
use crate::engine::js_ts::syntax as sx;

/// The nodes that bound a `let` or `const` (`_JS_SCOPE_CONTAINER_TYPES`): a
/// for header's declaration governs the loop, a case's the whole switch.
const SCOPE_CONTAINERS: [&str; 4] = [
    sx::STATEMENT_BLOCK,
    sx::SWITCH_BODY,
    sx::FOR_STATEMENT,
    sx::FOR_IN_STATEMENT,
];
const REQUIRE: &str = "require";
const USE_STRICT: &str = "use strict";

/// The bytes from a scope's start to its end.
pub type Span = (usize, usize);

/// Where one declaration's name holds, and for `const x = require(..)` where
/// the declaration starts, line from 1.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Held {
    pub start: usize,
    pub end: usize,
    required_at: Option<(usize, usize)>,
}

impl Held {
    pub fn covers(&self, at: usize) -> bool {
        self.start <= at && at < self.end
    }
}

/// Each name a callable binds itself, with the spans it holds in.
pub type BindingIndex = HashMap<String, Vec<Held>>;

pub fn span_of(node: Node<'_>) -> Span {
    (node.start_byte(), node.end_byte())
}

/// `_js_parameter_names`: the names a callable's parameters bind.
pub fn parameter_names(callable: Node<'_>, source: &[u8]) -> Vec<String> {
    [sx::FIELD_PARAMETERS, sx::FIELD_PARAMETER]
        .into_iter()
        .filter_map(|field| callable.child_by_field_name(field))
        .flat_map(|parameters| pattern_names(parameters, source))
        .collect()
}

/// `_js_scope_span`: what a `let` or `const` governs, the nearest block-like
/// node around it or the whole callable.
pub fn scope_span<'t>(file: &File<'t>, node: Node<'t>, callable: Node<'t>) -> Span {
    let mut current = file.parent(node);
    while let Some(here) = current.filter(|here| !same(*here, callable)) {
        if kind_in(here, &SCOPE_CONTAINERS) {
            return span_of(here);
        }
        current = file.parent(here);
    }
    span_of(callable)
}

/// `_js_declarator_span`: a `var` holds in the whole callable.
pub fn declarator_span<'t>(file: &File<'t>, node: Node<'t>, callable: Node<'t>) -> Span {
    if is_lexical(file, node) {
        return scope_span(file, node, callable);
    }
    span_of(callable)
}

/// Whether a declarator is a `let`'s or a `const`'s.
pub fn is_lexical<'t>(file: &File<'t>, declarator: Node<'t>) -> bool {
    file.parent(declarator)
        .is_some_and(|parent| parent.kind() == sx::LEXICAL_DECLARATION)
}

/// `_js_loop_span`: where a `for (.. of ..)` loop's variable holds; None
/// where the loop writes one declared before it.
pub fn loop_span(node: Node<'_>, callable: Node<'_>) -> Option<Span> {
    let kind = node.child_by_field_name(sx::FIELD_KIND)?;
    Some(if kind.kind() == sx::VAR {
        span_of(callable)
    } else {
        span_of(node)
    })
}

/// `_js_build_binding_index`: every name `callable` binds, a nested callable
/// or class keeping what it declares inside.
pub fn binding_index<'t>(file: &File<'t>, callable: Node<'t>, strict: bool) -> BindingIndex {
    let mut index = BindingIndex::new();
    let mut hold = |name: String, (start, end): Span, required_at| {
        index.entry(name).or_default().push(Held {
            start,
            end,
            required_at,
        });
    };
    for name in parameter_names(callable, file.source) {
        hold(name, span_of(callable), None);
    }
    let mut pending = inner_children(callable);
    while let Some(node) = pending.pop() {
        if let Some((names, span)) = node_bindings(file, node, callable, strict) {
            let required_at = required_at(file, node);
            for name in names {
                hold(name, span, required_at);
            }
        }
        if !kind_in(node, &CALLABLES) && !kind_in(node, &CLASSES) {
            pending.extend(inner_children(node));
        }
    }
    index
}

/// `_js_node_bindings`: the names one node declares, and where they hold.
fn node_bindings<'t>(
    file: &File<'t>,
    node: Node<'t>,
    callable: Node<'t>,
    strict: bool,
) -> Option<(Vec<String>, Span)> {
    let source = file.source;
    let names_in = |field: &str| -> Option<Vec<String>> {
        let target = node.child_by_field_name(field)?;
        Some(pattern_names(target, source).into_iter().collect())
    };
    let kind = node.kind();
    if HOISTED.contains(&kind) {
        let name = field_name(node, sx::FIELD_NAME, source)?;
        return Some((vec![name], function_span(file, node, callable, strict)));
    }
    if CLASS_DECLARATIONS.contains(&kind) {
        let name = field_name(node, sx::FIELD_NAME, source)?;
        return Some((vec![name], scope_span(file, node, callable)));
    }
    match kind {
        sx::VARIABLE_DECLARATOR => Some((
            names_in(sx::FIELD_NAME)?,
            declarator_span(file, node, callable),
        )),
        sx::FOR_IN_STATEMENT => Some((names_in(sx::FIELD_LEFT)?, loop_span(node, callable)?)),
        sx::CATCH_CLAUSE => Some((names_in(sx::FIELD_PARAMETER)?, span_of(node))),
        _ => None,
    }
}

/// `_js_function_declaration_span`: a function declared at the top of the
/// callable's body holds in all of it, one inside a block in that block
/// alone when the code is strict.
fn function_span<'t>(file: &File<'t>, node: Node<'t>, callable: Node<'t>, strict: bool) -> Span {
    let top_level = file
        .parent(node)
        .and_then(|body| file.parent(body))
        .is_some_and(|holder| same(holder, callable));
    if top_level || !strict {
        return span_of(callable);
    }
    scope_span(file, node, callable)
}

/// `_js_require_decl_start`: where the declaration of a local that a bare
/// `require(..)` initialises starts.
fn required_at<'t>(file: &File<'t>, node: Node<'t>) -> Option<(usize, usize)> {
    if node.kind() != sx::VARIABLE_DECLARATOR {
        return None;
    }
    let held = |field: &str, kind: &str| {
        node.child_by_field_name(field)
            .filter(|held| held.kind() == kind)
    };
    held(sx::FIELD_NAME, sx::IDENTIFIER)?;
    let callee = held(sx::FIELD_VALUE, sx::CALL_EXPRESSION)?
        .child_by_field_name(sx::FIELD_FUNCTION)
        .filter(|callee| callee.kind() == sx::IDENTIFIER)?;
    if text(callee, file.source) != REQUIRE {
        return None;
    }
    let start = file.parent(node)?.start_position();
    Some((start.row + 1, start.column))
}

/// `_js_module_is_strict`: a module's code is strict, a script's when it
/// opens with the directive.
pub fn module_is_strict(root: Node<'_>, source: &[u8]) -> bool {
    named_children(root)
        .into_iter()
        .any(|statement| kind_in(statement, &[sx::IMPORT_STATEMENT, sx::EXPORT_STATEMENT]))
        || opens_strict(root, source)
}

/// `_js_callable_is_strict`: a class's body is strict, and so is what a
/// function opening with the directive holds.
pub fn callable_is_strict<'t>(file: &File<'t>, callable: Node<'t>) -> bool {
    let mut current = Some(callable);
    while let Some(here) = current {
        if here.kind() == sx::CLASS_BODY {
            return true;
        }
        let opens = kind_in(here, &CALLABLES)
            && here
                .child_by_field_name(sx::FIELD_BODY)
                .is_some_and(|body| opens_strict(body, file.source));
        if opens {
            return true;
        }
        current = file.parent(here);
    }
    false
}

/// `_js_has_use_strict`: whether a script's or a body's directive prologue,
/// the string statements it opens with, holds `"use strict"`.
fn opens_strict(scope: Node<'_>, source: &[u8]) -> bool {
    for statement in named_children(scope) {
        if statement.kind() == sx::COMMENT {
            continue;
        }
        let literal = (statement.kind() == sx::EXPRESSION_STATEMENT
            && statement.named_child_count() == 1)
            .then(|| statement.named_child(0))
            .flatten()
            .filter(|literal| literal.kind() == sx::STRING);
        let Some(literal) = literal else {
            return false;
        };
        let written = text(literal, source);
        let mut inner = written.chars();
        inner.next();
        inner.next_back();
        if inner.as_str() == USE_STRICT {
            return true;
        }
    }
    false
}

/// `_js_bound_by_enclosing_callable`: whether a name read at `site` is one a
/// callable around it binds, below `limit` when a block declares the name
/// itself.
pub fn bound_by_callable<'t>(
    file: &File<'t>,
    site: Node<'t>,
    name: &str,
    limit: Option<Node<'t>>,
) -> bool {
    let at = site.start_byte();
    let mut current = file.parent(site);
    while let Some(here) = current {
        if limit.is_some_and(|limit| same(limit, here)) {
            return false;
        }
        if names_itself(here, name, file.source) {
            return true;
        }
        if kind_in(here, &CALLABLES) && holds_at(&file.bindings_of(here), name, at, None) {
            return true;
        }
        current = file.parent(here);
    }
    false
}

/// `_js_bound_by_enclosing_scope`: whether anything around `site` below the
/// module binds the name, a block, loop, switch or catch of the module's
/// own included, but for the declaration that starts at `import_start`.
pub fn bound_by_scope<'t>(
    file: &File<'t>,
    site: Node<'t>,
    name: &str,
    import_start: Option<(usize, usize)>,
) -> bool {
    let at = site.start_byte();
    let mut current = file.parent(site);
    while let Some(here) = current {
        if names_itself(here, name, file.source) {
            return true;
        }
        let is_scope = kind_in(here, &CALLABLES) || here.kind() == sx::CLASS_STATIC_BLOCK;
        if is_scope && holds_at(&file.bindings_of(here), name, at, import_start) {
            return true;
        }
        current = file.parent(here);
    }
    holds_at(file.module_block_bindings(), name, at, import_start)
}

/// Whether an expression binds its own name inside itself.
pub fn names_itself(node: Node<'_>, name: &str, source: &[u8]) -> bool {
    kind_in(node, &SELF_NAMED)
        && node
            .child_by_field_name(sx::FIELD_NAME)
            .is_some_and(|own| text(own, source) == name)
}

/// Whether the index holds the name at the byte, a declaration starting at
/// `but` left out.
pub fn holds_at(index: &BindingIndex, name: &str, at: usize, but: Option<(usize, usize)>) -> bool {
    index.get(name).is_some_and(|spans| {
        spans
            .iter()
            .any(|held| held.covers(at) && (but.is_none() || held.required_at != but))
    })
}
