//! What the I/O group's walks read of a JS/TS caller (`io_callers`): the call
//! pass (`walk`) lists each caller where `_ingest_function_calls` reaches it,
//! with where its node lies and what `resolve_function_call` binds each call
//! to that the flow walk may ask of.

use tree_sitter::Node;

use super::nodes::field_text;
use super::receivers::Scene;
use super::resolver::{Receiver, Resolver, Site};
use crate::engine::io_callers::IoCaller;
use crate::engine::js_ts::syntax as sx;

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
                let target = resolved.and_then(|found| found.target);
                Some((
                    span,
                    target.map(|(label, name)| (label.name().to_owned(), name)),
                ))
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
