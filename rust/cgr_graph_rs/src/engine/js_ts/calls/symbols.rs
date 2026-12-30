//! What a call through a Symbol key runs (`_js_symbol_member_targets` in
//! `call_processor.py`): `reply[kHeaders].set()` is a method of a class some
//! file installed under the key `kHeaders`, by `{ [kHeaders]: new Headers() }`
//! or `reply[kHeaders] = new Headers()` (issue #989). The receiver's name
//! says nothing, so without an installation every method of the name is a
//! candidate.

use std::collections::{BTreeSet, HashMap};
use std::sync::Arc;

use tree_sitter::Node;

use super::edges::Target;
use super::nodes::{field_name, name_of, preorder};
use super::resolver::Resolver;
use super::types::{member_of, Typer};
use super::view::remembered;
use crate::engine::js_ts::syntax as sx;
use crate::engine::js_ts::tables::symbol_installation;
use crate::engine::merge::Label;

/// The classes installed under each Symbol constant
/// (`js_symbol_member_types`).
pub(super) type Installed = HashMap<String, BTreeSet<String>>;

/// What a call through a Symbol key can run, and whether that is known.
pub(super) struct SymbolMembers {
    pub targets: Vec<Target>,
    pub is_known: bool,
}

/// `_js_symbol_member_call_parts`: the key and the method of
/// `receiver[key].method()`.
fn call_parts(call: Node<'_>, source: &[u8]) -> Option<(String, String)> {
    let callee = call
        .child_by_field_name(sx::FIELD_FUNCTION)
        .filter(|callee| callee.kind() == sx::MEMBER_EXPRESSION)?;
    let key = callee
        .child_by_field_name(sx::FIELD_OBJECT)
        .filter(|held| held.kind() == sx::SUBSCRIPT_EXPRESSION)?
        .child_by_field_name(sx::FIELD_INDEX)
        .filter(|key| key.kind() == sx::IDENTIFIER)?;
    Some((
        name_of(key, source)?,
        field_name(callee, sx::FIELD_PROPERTY, source)?,
    ))
}

impl<'t> Typer<'_, 't> {
    /// The Symbol constant a bare name of the file is, if it is one.
    fn symbol_constant(self, name: &str) -> Option<String> {
        self.symbol_named(name)
            .filter(|symbol| self.view.symbols().contains(symbol))
    }

    /// `collect_js_symbol_bindings`, `finalize_js_symbol_bindings`: read
    /// from the files that hold a key which names a constant alone.
    fn installed(self) -> Option<Arc<Installed>> {
        remembered(&self.view.installed, (), || {
            let mut installed = Installed::new();
            for (module_qn, keys) in self.view.symbol_keys() {
                let there = self.in_module(module_qn);
                let Some(there) = there
                    .filter(|there| keys.iter().any(|key| there.symbol_constant(key).is_some()))
                else {
                    continue;
                };
                for (key, value) in preorder(there.file.root).filter_map(symbol_installation) {
                    let symbol =
                        name_of(key, there.source()).and_then(|name| there.symbol_constant(&name));
                    let class = symbol.as_ref().and_then(|_| there.instance_class(value, 0));
                    if let Some((symbol, class)) = symbol.zip(class) {
                        installed.entry(symbol).or_default().insert(class);
                    }
                }
            }
            (!self.is_giving_up()).then(|| Arc::new(installed))
        })
    }
}

impl<'t> Resolver<'_, 't> {
    /// What `receiver[key].method()` can run; None for a call of any other
    /// form, whose name says what it calls.
    pub(super) fn symbol_members(&self, call: Node<'t>) -> Option<SymbolMembers> {
        let typer = self.typer;
        let (key, method) = call_parts(call, typer.source())?;
        let symbol = typer.symbol_constant(&key)?;
        let view = self.view();
        let installed = typer.installed()?;
        let labelled = |name: String| Some((view.label(&name)?, name));
        let Some(classes) = installed.get(&symbol) else {
            let named = view.index.registry.named(&method).cloned();
            let is_run = |(label, _): &Target| matches!(label, Label::Function | Label::Method);
            return Some(SymbolMembers {
                targets: named.filter_map(labelled).filter(is_run).collect(),
                is_known: false,
            });
        };
        let targets = classes
            .iter()
            .filter(|class| self.is_exposed(class, &method))
            .filter_map(|class| labelled(member_of(class, &method)))
            .collect();
        Some(SymbolMembers {
            targets,
            is_known: classes.len() == 1,
        })
    }
}
