//! What the I/O group's walks read of a Python caller (`io_callers`): the
//! walk of a file (`file`) lists each caller where `_ingest_function_calls`
//! reaches it, with where its node lies and what `resolve_function_call` binds
//! each call to that the flow walk may ask of.

use super::resolver::{Resolver, Site};
use super::Receiver;
use crate::engine::io_callers::IoCaller;
use crate::engine::js_ts::calls::nodes::preorder;
use crate::engine::py::syntax as py;
use crate::engine::py::types::syntax_node::Syn;
use crate::engine::py::types::Types;

/// A caller the resolver has entered, and what its calls are resolved with.
pub struct Listed<'f, 'r> {
    pub node: Syn<'f>,
    pub label: &'static str,
    pub qualified_name: &'r str,
    pub module_qn: &'r str,
    pub class: Option<&'r str>,
    pub types: &'r Types,
}

impl<'f> Listed<'f, '_> {
    /// The caller with what each of `calls` reaches, those its walks may ask
    /// of: one without a body, as an unfinished line leaves it, is walked from
    /// its header (`scope_seed_nodes`), whose calls are another's otherwise.
    /// The flow walk names a call by its callee's whole text, and does not say
    /// where the call stands.
    pub fn with_callees(&self, resolver: &Resolver<'f>, calls: &[Syn<'f>]) -> IoCaller {
        let is_function = self.node.is(py::FUNCTION_DEFINITION);
        let in_header = (is_function && self.node.field(py::FIELD_BODY).is_none()).then(|| {
            let nodes = preorder(self.node.node).map(|node| self.node.file.at(node));
            nodes.filter(|node| node.is(py::CALL)).collect::<Vec<_>>()
        });
        let calls = in_header.as_deref().unwrap_or(calls).iter();
        let callees = calls.filter_map(|call| {
            let name = call.field(py::FIELD_FUNCTION)?.text();
            let found = resolver.resolve(
                &Site {
                    name: &name,
                    module_qn: self.module_qn,
                    types: self.types,
                    class: self.class,
                    caller: Some(self.qualified_name),
                    point: None,
                    constructs: false,
                    receiver: Receiver::Other,
                },
                false,
            );
            let callee = found.map(|found| (found.label.to_owned(), found.qualified_name));
            Some(((call.start(), call.end()), callee))
        });
        let callees = callees.collect();
        IoCaller {
            kind: self.node.kind().to_owned(),
            start_byte: self.node.start(),
            end_byte: self.node.end(),
            qualified_name: self.qualified_name.to_owned(),
            label: self.label,
            callees,
        }
    }
}
