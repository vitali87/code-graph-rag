//! The types of a Python function's variables, which the calls made through
//! them are resolved by (docs/reports/PHASE4_PYTHON.md, section 3; step 7):
//! `build_local_variable_type_map` in
//! `codebase_rag/parsers/py/type_inference.py`, rule for rule. What a call
//! gives a variable is read from the callee's own definition, in whichever
//! file that is (`files`, `lookups`), and a question whose answer leans on
//! itself is settled in rounds (`answers`).
//!
//! Where Python's engine gives up in the middle of a function because its
//! interpreter's stack runs out, this one goes on.

pub mod aliases;
pub mod annotations;
pub mod answers;
pub mod arena;
pub mod around;
pub mod attributes;
pub mod containers;
pub mod definitions;
pub mod expressions;
pub mod files;
pub mod fixtures;
pub mod infer;
pub mod inline;
pub mod literals;
pub mod lookups;
pub mod matches;
pub mod members;
pub mod operators;
pub mod pairs;
pub mod parameters;
pub mod receivers;
pub mod returns;
pub mod scopes;
pub mod syntax_node;
pub mod traversal;
pub mod unions;
pub mod unpacking;
pub mod variables;
pub mod view;
pub mod walks;
pub mod withs;
pub mod writes;

use std::collections::{BTreeMap, HashMap};

use self::infer::{Infer, Opened};
use self::syntax_node::Syn;
use self::view::View;
use crate::engine::js_ts::calls::nodes::preorder;
use crate::engine::Engine;

/// The type of each variable, by its name; `self.x` for an attribute.
pub type Types = BTreeMap<String, String>;

/// A caller by where its node starts and ends and the node's kind, and the
/// class whose method it is.
pub type Caller = (usize, usize, String, Option<String>);

impl Engine {
    /// The types of the variables of the callers asked for, by module, in the
    /// order asked: None for one its module's file does not hold, and for
    /// every one of a module that is no Python file of the run or cannot be
    /// read any more.
    pub fn python_local_types(
        &self,
        view: &View<'_>,
        asked: &[(String, Vec<Caller>)],
    ) -> Vec<Vec<Option<Types>>> {
        self.map_ordered(asked, |(module_qn, callers)| {
            local_types(view, module_qn, callers)
        })
    }
}

/// The types of the callers of one file.
fn local_types(view: &View<'_>, module_qn: &str, callers: &[Caller]) -> Vec<Option<Types>> {
    let opened = Opened::default();
    let infer = Infer::new(view, &opened);
    let Some(file) = infer.file(module_qn) else {
        return vec![None; callers.len()];
    };
    let nodes: HashMap<(usize, usize, &str), Syn<'_>> = preorder(file.root().node)
        .map(|node| {
            (
                (node.start_byte(), node.end_byte(), node.kind()),
                file.at(node),
            )
        })
        .collect();
    let types = |(start, end, kind, class): &Caller| {
        let caller = *nodes.get(&(*start, *end, kind.as_str()))?;
        // No question is open here, so none is put off.
        infer
            .variable_types(caller, module_qn, class.as_deref())
            .ok()
    };
    callers.iter().map(types).collect()
}
