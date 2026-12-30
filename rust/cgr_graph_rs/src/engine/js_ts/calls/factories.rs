//! The function a module's `const run = build()` holds, when `build` is the
//! project's own and every return of it names one function in its body
//! (`_js_module_factory`, `_js_factory_return_function` in
//! `call_processor.py`). A call of `run` then runs that function or nothing
//! known: a lookup by name could pick any nested namesake (#3604).

use std::collections::HashMap;
use std::sync::Arc;

use tree_sitter::Node;

use super::nodes::{
    declaring_block, enclosing_value, exported_declaration, name_of, CASTS, DOT, FUNCTION_VALUES,
};
use super::scopes::bound_by_scope;
use super::types::{member_of, Typer};
use super::view::remembered;
use crate::engine::go::extract::{children, named_children};
use crate::engine::js_ts::extract::{kind_in, same};
use crate::engine::js_ts::syntax as sx;
use crate::engine::merge::registry::last_part;
use crate::engine::merge::Label;

/// The factory each module-level `const` is built by, by its name.
pub(super) type Factories = HashMap<String, String>;

/// The keywords of a callable that hands back no plain value
/// (`cs.TS_CHAIN_OPAQUE_CALLABLE_KEYWORDS`).
const OPAQUE: [&str; 4] = [sx::ASYNC, sx::STAR, sx::GET, sx::SET];

/// `_binding_value`: the value under the casts and parentheses around it.
fn plain_value(node: Option<Node<'_>>) -> Option<Node<'_>> {
    let mut node = node;
    while let Some(here) =
        node.filter(|here| kind_in(*here, &CASTS) || here.kind() == sx::PARENTHESIZED_EXPRESSION)
    {
        node = here.named_child(0);
    }
    node
}

/// `_const_declaration`.
fn is_const(declaration: Node<'_>) -> bool {
    declaration.kind() == sx::LEXICAL_DECLARATION
        && declaration
            .child_by_field_name(sx::FIELD_KIND)
            .is_some_and(|kind| kind.kind() == sx::CONST)
}

/// `module_factory_constants`: every module-level `const run = build()`.
fn built_constants(root: Node<'_>, source: &[u8]) -> Factories {
    let mut factories = Factories::new();
    let declarations = named_children(root).into_iter().map(exported_declaration);
    for declarator in declarations
        .filter(|node| is_const(*node))
        .flat_map(named_children)
    {
        if declarator.kind() != sx::VARIABLE_DECLARATOR {
            continue;
        }
        let identifier = |node: Option<Node<'_>>| {
            node.filter(|node| node.kind() == sx::IDENTIFIER)
                .and_then(|node| name_of(node, source))
        };
        let local = identifier(declarator.child_by_field_name(sx::FIELD_NAME));
        let factory = plain_value(declarator.child_by_field_name(sx::FIELD_VALUE))
            .filter(|value| value.kind() == sx::CALL_EXPRESSION)
            .and_then(|call| identifier(call.child_by_field_name(sx::FIELD_FUNCTION)));
        factories.extend(local.zip(factory));
    }
    factories
}

impl<'c, 't> Typer<'c, 't> {
    /// `_js_module_factory`: the project's function that built what a bare
    /// call calls.
    pub(super) fn module_factory(self, call: Node<'t>, name: &str) -> Option<String> {
        call.child_by_field_name(sx::FIELD_FUNCTION)
            .filter(|callee| callee.kind() == sx::IDENTIFIER)?;
        let binding = self.module_binding(self.module_qn(), name)?;
        let (module_qn, local) = binding.rsplit_once(DOT)?;
        let factory = self.factories_of(module_qn)?.get(local)?.clone();
        if bound_by_scope(self.file, call, name, None) {
            return None;
        }
        self.module_binding(module_qn, &factory)
            .filter(|built_by| self.view.label(built_by) == Some(Label::Function))
    }

    fn factories_of(self, module_qn: &str) -> Option<Arc<Factories>> {
        remembered(&self.view.built, module_qn.to_owned(), || {
            let there = self.in_module(module_qn);
            let read = |there: Typer<'c, 't>| built_constants(there.file.root, there.source());
            Some(Arc::new(there.map(read).unwrap_or_default()))
        })
    }

    /// `_js_module_binding`: what a name of the module's own scope is bound
    /// to, through its imports; None for a whole module.
    fn module_binding(self, module_qn: &str, name: &str) -> Option<String> {
        let Some(target) = self.view.imported(module_qn, name) else {
            return Some(member_of(module_qn, name));
        };
        if self.view.binds_whole_module(module_qn, name) {
            return None;
        }
        self.followed(target, false, false)
    }

    /// `_js_factory_return_function`: the function in the factory's body that
    /// it hands back.
    pub(super) fn built_function(self, factory: &str) -> Option<String> {
        let name = remembered(&self.view.returned_functions, factory.to_owned(), || {
            let found = self.function_definition(factory);
            Some(found.and_then(|(there, node)| there.returned_function(node, last_part(factory))))
        })
        .flatten()?;
        Some(member_of(factory, &name))
            .filter(|built| self.view.label(built) == Some(Label::Function))
    }

    /// `returned_local_function`, for a function of the module's own scope
    /// that the module gives no other value.
    fn returned_function(self, factory: Node<'t>, name: &str) -> Option<String> {
        let is_opaque = |factory: Node<'t>| {
            children(factory)
                .into_iter()
                .any(|child| kind_in(child, &OPAQUE))
        };
        if declaring_block(self.file, factory).is_some()
            || self.is_rewritten(name)
            || is_opaque(factory)
        {
            return None;
        }
        let mut returned: Option<String> = None;
        for value in self.own_return_values(factory) {
            let value = plain_value(value).filter(|value| value.kind() == sx::IDENTIFIER)?;
            let name = name_of(value, self.source())?;
            if returned.as_ref().is_some_and(|known| *known != name) {
                return None;
            }
            self.own_function(factory, value, &name)?;
            returned = Some(name);
        }
        returned
    }

    /// Whether the name a return reads is a function bound in the factory's
    /// own body, and still that one.
    fn own_function(self, factory: Node<'t>, value: Node<'t>, name: &str) -> Option<()> {
        let binding = enclosing_value(self.file, value, name)?;
        let body = factory.child_by_field_name(sx::FIELD_BODY)?;
        declaring_block(self.file, binding).filter(|block| same(*block, body))?;
        let is_replaced = self
            .file
            .writes_of(name)
            .iter()
            .filter(|target| is_inside(**target, factory))
            .filter_map(|target| enclosing_value(self.file, *target, name))
            .any(|written| same(written, binding));
        let is_function = || {
            binding.kind() == sx::FUNCTION_DECLARATION
                || (binding.kind() == sx::VARIABLE_DECLARATOR
                    && self.file.parent(binding).is_some_and(is_const)
                    && plain_value(binding.child_by_field_name(sx::FIELD_VALUE))
                        .is_some_and(|value| kind_in(value, &FUNCTION_VALUES)))
        };
        (!is_replaced && is_function()).then_some(())
    }

    /// `_js_module_binding_rewritten`: whether the module gives the name of
    /// its own function another value (`function build() {} build = other`).
    fn is_rewritten(self, name: &str) -> bool {
        let writes = self.file.writes_of(name).iter();
        let mut declared = writes.map(|target| enclosing_value(self.file, *target, name));
        declared.any(|binding| binding.is_none())
    }
}

fn is_inside(node: Node<'_>, outer: Node<'_>) -> bool {
    outer.start_byte() <= node.start_byte() && node.end_byte() <= outer.end_byte()
}
