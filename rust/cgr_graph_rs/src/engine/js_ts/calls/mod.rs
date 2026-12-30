//! Stage 7 for JS/TS: what each caller calls (docs/reports/PHASE4_JSTS.md,
//! section 3, "Stage 7: calls"), a port of what `call_processor.py`,
//! `call_resolver.py` and `parsers/js_ts/type_inference.py` do for the
//! family once stage 6 has run. It is written in parts, each held to
//! Python's answers on every JS/TS source the tests write:
//!
//! 1. The types of a caller's variables (`types`, `closures`, `spans`),
//!    which say what class a receiver is. `scopes` knows what each name is
//!    bound to where it is read, `returns` what a callable hands back,
//!    `reach` how far a write or a test holds. `view` is the registries they
//!    ask, `file` the trees. `codebase_rag/tests/test_js_ts_engine_types.py`
//!    compares them with `CallProcessor._caller_local_types`.
//!
//! The reads of getters, the resolver and the rows follow.

pub mod closures;
pub mod file;
pub mod nodes;
pub mod reach;
pub mod returns;
pub mod scopes;
pub mod spans;
pub mod types;
pub mod view;

#[cfg(test)]
mod tests;

use std::collections::HashMap;
use std::sync::Arc;

use self::file::{Arena, File, Source};
use self::spans::SpanBinding;
use self::types::{Files, Typer, Types};
use self::view::{Facts, Linked, View};
use crate::engine::Engine;

/// A caller by where its node starts and ends and the node's kind.
pub type CallerNode = (usize, usize, String);

/// What `CallProcessor._caller_local_types` answers for a caller: its
/// variables' types, and where they differ.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct CallerTypes {
    pub types: Types,
    pub spans: Vec<SpanBinding>,
}

impl Engine {
    /// The types of the variables of the callers asked for, by module, in
    /// the order asked: None for a module that is no JS/TS file of the run
    /// that can be read, or a node its tree does not hold.
    pub fn js_ts_local_types(
        &self,
        linked: &Linked,
        facts: &Facts,
        asked: &[(String, Vec<CallerNode>)],
    ) -> Vec<Vec<Option<CallerTypes>>> {
        let members = linked.member_names();
        let view = View::new(linked, &members, facts);
        self.map_ordered(asked, |(module_qn, callers)| {
            local_types(&view, module_qn, callers).unwrap_or_else(|| vec![None; callers.len()])
        })
    }
}

/// The types of the callers of one file.
fn local_types(
    view: &View<'_>,
    module_qn: &str,
    callers: &[CallerNode],
) -> Option<Vec<Option<CallerTypes>>> {
    let (module_qn, path, grammar) = view.js_ts_file(module_qn)?;
    let own = view.store.read(path, grammar)?;
    let sources: Arena<Arc<Source>> = Arena::default();
    let file = File::new(&own, path, module_qn, grammar, true);
    let opened: Arena<File<'_>> = Arena::default();
    let files = Files::new(view, &sources, &opened);
    let typer = Typer::new(&files, &file);
    let nodes: HashMap<(usize, usize, &str), _> = nodes::preorder(file.root)
        .map(|node| ((node.start_byte(), node.end_byte(), node.kind()), node))
        .collect();
    Some(
        callers
            .iter()
            .map(|(start, end, kind)| {
                let node = *nodes.get(&(*start, *end, kind.as_str()))?;
                let types = typer.caller_types(node);
                // A lookup that gave up costs the caller its types.
                Some(if files.gave_up() {
                    CallerTypes::default()
                } else {
                    types
                })
            })
            .collect(),
    )
}

impl<'t> Typer<'_, 't> {
    /// `_caller_local_types`: a caller's own variables over those it reads
    /// from the functions around it, and where they hold another type.
    pub fn caller_types(self, caller: tree_sitter::Node<'t>) -> CallerTypes {
        let own = self.variable_types(caller);
        let mut types = self.captured_types(caller);
        types.extend(own);
        let spans = self.span_bindings(caller, &types);
        CallerTypes { types, spans }
    }
}
