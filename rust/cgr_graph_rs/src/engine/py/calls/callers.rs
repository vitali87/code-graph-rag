//! What the def, the class or the module a call stands in binds itself
//! (`_record_python_shadowed_imports`): a name it binds is not the import or
//! the definition of that name outside it.

use std::collections::HashSet;

use super::receivers::{bound_receiver, hidden_spans, Span};
use crate::engine::py::syntax as py;
use crate::engine::py::types::infer::Infer;
use crate::engine::py::types::returns::{CLS, SELF};
use crate::engine::py::types::syntax_node::Syn;
use crate::engine::py::types::walks::pattern_rebinds;

/// The names a method usually reaches its class by.
pub const RECEIVERS: [&str; 2] = [SELF, CLS];
const FUNCTIONS: [&str; 2] = [py::FUNCTION_DEFINITION, py::LAMBDA];

/// What decides a bare name read in a function (`PythonFunctionScope`).
struct Scope {
    body: usize,
    own: HashSet<String>,
    of_module: HashSet<String>,
}

/// A caller's own bindings.
#[derive(Default)]
pub struct Caller {
    /// The imports whose names it binds.
    shadowed: HashSet<String>,
    /// Every name a function binds, in its comprehensions too.
    local: HashSet<String>,
    scope: Option<Scope>,
    /// Of `self` and `cls` those that it, or a def around it, binds again.
    rebound: HashSet<&'static str>,
    receiver: Option<String>,
    hidden: Vec<Span>,
    /// The parameters that only their name gives a type.
    guessed: HashSet<String>,
}

impl Caller {
    pub fn new<'f>(node: Syn<'f>, module_qn: &str, infer: &Infer<'f>) -> Caller {
        let is_function = node.one_of(&FUNCTIONS);
        let bound = infer.bound_names(node, module_qn).into_iter();
        let is_import = |name: &String| infer.view.target(module_qn, name).is_some();
        let receiver = bound_receiver(node);
        let hidden = receiver.as_deref().map(|name| hidden_spans(node, name));
        Caller {
            shadowed: bound.filter(is_import).collect(),
            local: if is_function {
                infer.local_names(node, module_qn)
            } else {
                HashSet::new()
            },
            scope: is_function.then(|| scope_of(node)).flatten(),
            rebound: if is_function {
                rebound_receivers(node)
            } else {
                HashSet::new()
            },
            hidden: hidden.unwrap_or_default(),
            receiver,
            guessed: infer.guessed_parameters(node, module_qn),
        }
    }

    /// The parameter that the caller has its instance, or its class, in.
    pub fn receiver(&self) -> Option<&str> {
        self.receiver.as_deref()
    }

    pub fn shadows(&self, name: &str) -> bool {
        self.shadowed.contains(name)
    }

    pub fn binds(&self, name: &str) -> bool {
        self.local.contains(name)
    }

    /// Whether what stands at `point`, or anywhere in the def, stands in its
    /// body (`_python_call_in_body`).
    pub fn has_in_body(&self, point: Option<usize>) -> bool {
        let scope = self.scope.as_ref();
        scope.is_some_and(|scope| point.is_none_or(|point| point >= scope.body))
    }

    /// `_python_scope_settles`: whether a bare `name` is the def's own, or the
    /// module's by its word.
    pub fn settles(&self, name: &str) -> bool {
        let scope = self.scope.as_ref();
        scope.is_some_and(|scope| scope.own.contains(name) || scope.of_module.contains(name))
    }

    /// Whether `receiver` is the instance, or the class, of the method around
    /// the call at `point`.
    pub fn reaches_class_by(&self, receiver: &str, point: Option<usize>) -> bool {
        let is_in = |span: &Span| point.is_none_or(|point| span.0 <= point && point < span.1);
        self.receiver.as_deref() == Some(receiver)
            && !self.rebound.contains(receiver)
            && !self.hidden.iter().any(is_in)
    }

    /// The parameter that the caller has its instance, or its class, in, unless
    /// something around `point` hides it.
    pub fn receiver_at(&self, point: usize) -> Option<&str> {
        let is_in = |span: &Span| span.0 <= point && point < span.1;
        let receiver = self.receiver.as_deref();
        receiver.filter(|_| !self.hidden.iter().any(is_in))
    }

    /// Whether `receiver`, `self` or `cls`, is given another value.
    pub fn rebinds(&self, receiver: &str) -> bool {
        self.rebound.contains(receiver)
    }

    pub fn guesses(&self, name: &str) -> bool {
        self.guessed.contains(name)
    }
}

fn scope_of(function: Syn<'_>) -> Option<Scope> {
    let body = function.field(py::FIELD_BODY)?.start();
    let facts = function.facts();
    let conditional = facts.conditional.iter().map(|(name, _)| name);
    let bound = facts.plain.iter().chain(conditional);
    let bound = bound.filter(|name| !facts.declared.contains(name));
    let of_module = facts.declared.iter();
    let of_module = of_module.filter(|name| !facts.is_nonlocal(name));
    Some(Scope {
        body,
        own: facts.params.iter().chain(bound).cloned().collect(),
        of_module: of_module.cloned().collect(),
    })
}

/// `rebound_receivers`: those of `self` and `cls` that the caller, or a def
/// around it up to the class, assigns anew.
fn rebound_receivers(caller: Syn<'_>) -> HashSet<&'static str> {
    let mut names = HashSet::new();
    for scope in std::iter::once(caller).chain(caller.around()) {
        if scope.is(py::CLASS_DEFINITION) {
            break;
        }
        if scope != caller && !scope.is(py::FUNCTION_DEFINITION) {
            continue;
        }
        let facts = scope.facts();
        let binds = |name: &&str| facts.binds(name) || pattern_rebinds(scope, name);
        names.extend(RECEIVERS.into_iter().filter(binds));
    }
    names
}
