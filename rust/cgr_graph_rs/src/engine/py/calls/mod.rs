//! What the name of each Python call leads to
//! (docs/reports/PHASE4_PYTHON.md, section 3; step 7):
//! `CallResolver.resolve_function_call` in
//! `codebase_rag/parsers/call_resolver.py` for a Python caller, rule for rule,
//! with what `call_processor.py` records of the caller before.
//!
//! The rules go from what is sure to what is a guess (`resolver`): what the
//! caller itself binds (`callers`, `receivers`), a member of what a call gives
//! (`chains`), a member of a typed variable and what an import binds
//! (`imported`), what a variable of a module holds (`module_names`), and last
//! any definition of that name (`names`). Each asks the classes for their
//! members (`classes`), and what a receiver is (`values`).

use std::collections::HashMap;

mod callers;
mod chains;
mod classes;
mod imported;
mod module_names;
mod names;
mod receivers;
mod resolver;
#[cfg(test)]
mod tests;
mod text;
mod values;

use super::types::infer::{Infer, Opened};
use super::types::syntax_node::Syn;
use super::types::view::View;
use super::types::Types;
use super::visible::Imports;
use crate::engine::js_ts::calls::nodes::preorder;
use crate::engine::Engine;
use classes::Classes;
pub use classes::ForeignBases;
use names::Names;
use resolver::{Held, Resolver, Site};

/// Who a call is made on, as the call pass sees it (`cs.CallReceiver`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum Receiver {
    /// Nobody: the name stands alone in the body.
    Nobody,
    /// The instance or the class around it.
    Own,
    Other,
}

impl Receiver {
    /// By the name the call pass gives it (`cs.CallReceiver`).
    pub fn named(name: &str) -> Self {
        match name {
            "none" => Receiver::Nobody,
            "self" => Receiver::Own,
            _ => Receiver::Other,
        }
    }
}

/// A call by its name as it is written, where it stands, and what the call
/// pass asks of it.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Call {
    pub name: String,
    pub point: Option<usize>,
    /// Whether it makes an instance, so only a class is meant.
    pub constructs: bool,
    pub receiver: Receiver,
    /// Whether nothing but what its receiver is bound to counts.
    pub bound_only: bool,
}

/// The calls of a def, a class or a module, in the order the call pass makes
/// them.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Calls {
    pub caller: Option<String>,
    pub class: Option<String>,
    /// The caller's node by where it starts and ends and its kind; None where
    /// the call pass reads nothing of it, and what it read of the caller of
    /// that name before holds.
    pub node: Option<(usize, usize, String)>,
    /// The types of the caller's variables.
    pub types: Types,
    pub calls: Vec<Call>,
}

/// How sure an answer is (`CallVerdict`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Verdict {
    Exact,
    /// Only a parameter's name says what its receiver is.
    ReceiverName,
    /// A star import may have brought it.
    StarImport,
    /// It is the nearest of so many definitions of the name.
    NameMatch {
        nearest: String,
        count: usize,
    },
}

impl Verdict {
    /// The word for it (`cs.EdgeResolution` and `cs.HeuristicKind`).
    pub fn label(&self) -> &'static str {
        match self {
            Verdict::Exact => "exact",
            Verdict::ReceiverName => "receiver_name",
            Verdict::StarImport => "wildcard_import",
            Verdict::NameMatch { .. } => "heuristic",
        }
    }
}

/// What a call's name leads to: a definition by its label and its qualified
/// name, and how sure that is.
pub type Answer = (Option<(String, String)>, Verdict);

/// A project as its calls see it.
pub struct Callees<'a> {
    pub imports: &'a Imports<'a>,
    pub names: &'a Names<'a>,
    held: Held,
}

impl Engine {
    /// What the name of each call leads to, by module and caller in the order
    /// asked; None for a caller that its module's file does not hold, and for
    /// every one of a module that cannot be read any more. `foreign_bases`:
    /// what the classes of other languages extend.
    pub fn python_callees(
        &self,
        view: &View<'_>,
        foreign_bases: &ForeignBases,
        asked: &[(String, Vec<Calls>)],
    ) -> Vec<Vec<Option<Vec<Answer>>>> {
        let imports = Imports::new(view);
        let classes = Classes::new(view, foreign_bases);
        let names = Names::new(&classes);
        let callees = Callees {
            imports: &imports,
            names: &names,
            held: Held::default(),
        };
        self.map_ordered(asked, |(module_qn, callers)| {
            answers(&callees, module_qn, callers)
        })
    }
}

/// The answers to the calls of one file.
fn answers(callees: &Callees<'_>, module_qn: &str, asked: &[Calls]) -> Vec<Option<Vec<Answer>>> {
    let opened = Opened::default();
    let infer = Infer::new(callees.names.classes.view, &opened);
    let Some(file) = infer.file(module_qn) else {
        return vec![None; asked.len()];
    };
    let nodes: HashMap<(usize, usize, &str), Syn<'_>> = preorder(file.root().node)
        .map(|node| {
            let key = (node.start_byte(), node.end_byte(), node.kind());
            (key, file.at(node))
        })
        .collect();
    let mut resolver = Resolver::new(callees, &infer, module_qn);
    let answer = |asked: &Calls| {
        let caller = asked.caller.as_deref().filter(|name| !name.is_empty());
        if let Some((start, end, kind)) = &asked.node {
            let node = *nodes.get(&(*start, *end, kind.as_str()))?;
            resolver.enter(caller.unwrap_or(module_qn), node);
        }
        let answer = |call: &Call| {
            let site = Site {
                name: &call.name,
                module_qn,
                types: &asked.types,
                class: asked.class.as_deref().filter(|class| !class.is_empty()),
                caller,
                point: call.point,
                constructs: call.constructs,
                receiver: call.receiver,
            };
            let hit = resolver.resolve(&site, call.bound_only);
            let hit = hit.map(|hit| (hit.label.to_owned(), hit.qualified_name));
            (hit, resolver.verdict())
        };
        Some(asked.calls.iter().map(answer).collect())
    };
    asked.iter().map(answer).collect()
}
