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
//! 2. The getters and setters a caller's member accesses run (`accessors`),
//!    by what each variable holds where it is read: `locals` says what a
//!    declaration gives a variable, `loops` what a loop does, `writes` what
//!    is written under a node, `captured` what holds around a caller, and
//!    `classes` which class a type names and which member it has.
//!    `codebase_rag/tests/test_js_ts_engine_accessors.py` compares them with
//!    `CallProcessor._ingest_js_ts_getter_reads`.
//!
//! The resolver and the rows follow.

pub mod accessors;
pub mod captured;
pub mod classes;
pub mod closures;
pub mod file;
pub mod locals;
pub mod loops;
pub mod names;
pub mod nodes;
pub mod reach;
pub mod returns;
pub mod scopes;
pub mod spans;
pub mod types;
pub mod view;
pub mod writes;

#[cfg(test)]
mod tests;

use std::collections::HashMap;
use std::rc::Rc;
use std::sync::Arc;

use tree_sitter::Node;

use self::accessors::{accessor_uses, candidates, AccessorUse, Caller};
use self::file::{Arena, File, Source};
use self::locals::FileScopes;
use self::names::Names;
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

/// A caller whose accesses are asked for: its node, its qualified name, the
/// class it is a member of, whether the node is read itself (a field's
/// value) and whether its variables' types count.
#[derive(Debug, Clone)]
pub struct AccessorCaller {
    pub node: CallerNode,
    pub qualified_name: String,
    pub class_context: Option<String>,
    pub include_root: bool,
    pub is_typed: bool,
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

    /// The getters and setters the callers asked for run, by module, in the
    /// order asked and each caller's in the order it writes them: None as in
    /// `js_ts_local_types`.
    pub fn js_ts_accessor_uses(
        &self,
        linked: &Linked,
        facts: &Facts,
        asked: &[(String, Vec<AccessorCaller>)],
    ) -> Vec<Vec<Option<Vec<AccessorUse>>>> {
        let members = linked.member_names();
        let view = View::new(linked, &members, facts);
        self.map_ordered(asked, |(module_qn, callers)| {
            caller_accessors(&view, module_qn, callers).unwrap_or_else(|| vec![None; callers.len()])
        })
    }
}

/// What `read` makes of a file, given the type inference reading it and its
/// nodes by where they start and end and their kind; None for a module that
/// is no JS/TS file of the run that can be read.
fn in_file<T>(
    view: &View<'_>,
    module_qn: &str,
    read: impl for<'c, 't> FnOnce(Typer<'c, 't>, &dyn Fn(&CallerNode) -> Option<Node<'t>>) -> T,
) -> Option<T> {
    let (module_qn, path, grammar) = view.js_ts_file(module_qn)?;
    let own = view.store.read(path, grammar)?;
    let sources: Arena<Arc<Source>> = Arena::default();
    let file = File::new(&own, path, module_qn, grammar, true);
    let opened: Arena<File<'_>> = Arena::default();
    let files = Files::new(view, &sources, &opened);
    let nodes: HashMap<(usize, usize, &str), Node<'_>> = nodes::preorder(file.root)
        .map(|node| ((node.start_byte(), node.end_byte(), node.kind()), node))
        .collect();
    Some(read(
        Typer::new(&files, &file),
        &|(start, end, kind): &CallerNode| nodes.get(&(*start, *end, kind.as_str())).copied(),
    ))
}

/// The types of the callers of one file.
fn local_types(
    view: &View<'_>,
    module_qn: &str,
    callers: &[CallerNode],
) -> Option<Vec<Option<CallerTypes>>> {
    in_file(view, module_qn, |typer, node_of| {
        callers
            .iter()
            .map(|caller| Some(typer.types_or_none(node_of(caller)?)))
            .collect()
    })
}

/// The accessors the callers of one file run.
fn caller_accessors(
    view: &View<'_>,
    module_qn: &str,
    callers: &[AccessorCaller],
) -> Option<Vec<Option<Vec<AccessorUse>>>> {
    in_file(view, module_qn, |typer, node_of| {
        let scopes = FileScopes::new(typer, Rc::new(Names::new()));
        let candidates = candidates(&scopes);
        callers
            .iter()
            .map(|caller| {
                let node = node_of(&caller.node)?;
                let types = caller.is_typed.then(|| typer.types_or_none(node).types);
                let found = accessor_uses(
                    &scopes,
                    &candidates,
                    &Caller {
                        node,
                        qualified_name: &caller.qualified_name,
                        class_context: caller.class_context.as_deref(),
                        include_root: caller.include_root,
                        local_types: types.as_ref(),
                    },
                );
                // A lookup that gave up costs the caller its accesses.
                Some(if typer.gave_up() { Vec::new() } else { found })
            })
            .collect()
    })
}

impl<'t> Typer<'_, 't> {
    /// `caller_types`, or none when a lookup gave up, which costs the caller
    /// its types.
    fn types_or_none(self, caller: Node<'t>) -> CallerTypes {
        let types = self.caller_types(caller);
        if self.gave_up() {
            CallerTypes::default()
        } else {
            types
        }
    }

    /// `_caller_local_types`: a caller's own variables over those it reads
    /// from the functions around it, and where they hold another type.
    pub fn caller_types(self, caller: Node<'t>) -> CallerTypes {
        let own = self.variable_types(caller);
        let mut types = self.captured_types(caller);
        types.extend(own);
        let spans = self.span_bindings(caller, &types);
        CallerTypes { types, spans }
    }
}
