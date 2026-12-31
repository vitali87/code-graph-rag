//! What the I/O group's walks read of a JS/TS caller until phase 5
//! (docs/reports/PHASE4_JSTS.md, section 6): with the `io` group on, Python's
//! I/O access and flow walks still run on each caller, but the callee of each
//! call under it is the engine's. The call pass (`walk`) lists each caller
//! where `_ingest_function_calls` reaches it, with where its node lies and
//! what `resolve_function_call` binds each call to that the flow walk may ask
//! of.

use tree_sitter::Node;

use super::nodes::field_text;
use super::receivers::Scene;
use super::resolver::{Receiver, Resolver, Site};
use crate::engine::js_ts::syntax as sx;
use crate::engine::merge::Label;

/// Where a call lies: its first byte, and the one past its last.
pub type CallSpan = (usize, usize);
/// The definition a call reaches: its label and qualified name.
pub type Callee = (Label, String);

/// One JS/TS caller as the I/O group's walks take it.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct IoCaller {
    /// The caller node's kind and byte span, by which Python finds it.
    pub kind: String,
    pub start_byte: usize,
    pub end_byte: usize,
    pub qualified_name: String,
    /// What the caller is: `Module` for the file itself.
    pub label: &'static str,
    /// What each call the flow walk may ask of reaches, None for one that
    /// reaches no definition, in source order.
    pub callees: Vec<(CallSpan, Option<Callee>)>,
}

impl<'t> Resolver<'_, 't> {
    /// The caller of `scene`, of the label `label`, with what each of `calls`
    /// reaches. The flow walk names a call by its callee's whole text, and
    /// does not say where the call stands.
    pub fn io_caller(
        &self,
        scene: &Scene<'_, 't>,
        label: &'static str,
        calls: &[Node<'t>],
    ) -> IoCaller {
        let callees = calls
            .iter()
            .filter(|call| call.kind() == sx::CALL_EXPRESSION)
            .filter_map(|call| {
                let name = field_text(*call, sx::FIELD_FUNCTION, self.typer.source())?;
                let resolved = self.resolve(Site {
                    point: None,
                    receiver: Receiver::Other,
                    ..scene.site(&name, scene.types, call.start_byte())
                });
                let span = (call.start_byte(), call.end_byte());
                Some((span, resolved.and_then(|found| found.target)))
            })
            .collect();
        IoCaller {
            kind: scene.node.kind().to_owned(),
            start_byte: scene.node.start_byte(),
            end_byte: scene.node.end_byte(),
            qualified_name: scene.qualified_name.to_owned(),
            label,
            callees,
        }
    }
}
