//! The generic classes of a Python file and the names of a caller that hold
//! an instance of one (`generic_receivers.py` and `receiver_scopes.py`): what
//! a `Box[Widget]` hands back is read by the rules of every language
//! (`engine::generics`); here is what Python's trees hold of it.

use std::collections::HashSet;
use std::rc::Rc;
use std::sync::Arc;

use super::resolver::Resolver;
use super::text::{joined, DOT};
use crate::engine::generics::{
    all_applied, applied, leading_name, type_text, written_value, Binding, Generics, Instance,
    Placed, Reader, Shape, Shapes,
};
use crate::engine::ignore::python_str::strip;
use crate::engine::py::syntax as py;
use crate::engine::py::types::annotations::is_identifier;
use crate::engine::py::types::syntax_node::Syn;
use crate::engine::py::Interpreter;

/// What is run whenever that around it is.
const SEQUENTIAL: [&str; 3] = [py::BLOCK, py::EXPRESSION_STATEMENT, py::WITH_STATEMENT];

/// `receiver_scopes.text`: a node's text without the space around it.
pub fn written(node: Option<Syn<'_>>) -> String {
    node.map_or_else(String::new, |node| strip(&node.text()).to_owned())
}

/// `type_parameters`: those a class or a function declares.
fn type_parameters(node: Syn<'_>) -> Vec<String> {
    let declared = node.field(py::FIELD_TYPE_PARAMETERS);
    let declared = declared.into_iter().flat_map(Syn::named);
    declared
        .filter_map(|parameter| leading_name(&written(Some(parameter))).map(str::to_owned))
        .collect()
}

/// `visible_type_parameters`: those read in `caller`, which stand for no
/// class of the project.
pub fn visible_type_parameters(caller: Syn<'_>) -> HashSet<String> {
    let around = std::iter::once(caller).chain(caller.around());
    around.flat_map(type_parameters).collect()
}

/// `typed_params`: the caller's parameters written with a type.
pub fn typed_parameters(caller: Syn<'_>) -> Vec<(String, String)> {
    let children = caller.named();
    let list = children.iter().find(|child| child.is(py::PARAMETERS));
    let typed = [py::TYPED_PARAMETER, py::TYPED_DEFAULT_PARAMETER];
    let parameters = list.into_iter().flat_map(|list| list.named());
    parameters
        .filter(|parameter| parameter.one_of(&typed))
        .filter_map(|parameter| {
            let annotation = written(parameter.field(py::FIELD_TYPE));
            let name = written(parameter.first());
            (!annotation.is_empty()).then(|| (name, type_text(&annotation).to_owned()))
        })
        .collect()
}

/// `_identifiers`: every name a parameter list holds, in its defaults and its
/// types too.
pub fn identifiers(parameters: Syn<'_>) -> Vec<String> {
    let mut found = Vec::new();
    let mut waiting = vec![parameters];
    while let Some(node) = waiting.pop() {
        let is_alone = node == parameters && node.node.child_count() == 0;
        if node.is(py::IDENTIFIER) || is_alone {
            found.push(written(Some(node)));
        }
        waiting.extend(node.named());
    }
    found
}

/// One write to a name of a caller, which holds from `start` to `end`, and
/// for certain up to `sure`: past the branch it stands in, it may not have
/// run. A lambda's parameter, which has no node, holds nothing known.
pub struct Local<'f> {
    pub name: String,
    pub node: Option<Syn<'f>>,
    start: usize,
    end: usize,
    sure: usize,
}

impl Placed for Local<'_> {
    fn holds_at(&self, at: usize) -> bool {
        self.start <= at && at < self.end
    }
}

/// `caller_locals`: what a caller's own code binds, in source order.
pub fn caller_locals<'f>(body: Syn<'f>, interpreter: &dyn Interpreter) -> Vec<Local<'f>> {
    let mut found = Vec::new();
    let mut waiting = vec![(body, body.end())];
    while let Some((node, mut sure)) = waiting.pop() {
        match node.kind() {
            py::ASSIGNMENT => {
                let name = written(node.field(py::FIELD_LEFT));
                if is_identifier(&name, interpreter) {
                    found.push(Local {
                        name,
                        node: Some(node),
                        start: node.end(),
                        end: body.end(),
                        sure,
                    });
                }
            }
            py::FUNCTION_DEFINITION => continue,
            py::LAMBDA => {
                sure = node.end();
                let parameters = node.field(py::FIELD_PARAMETERS);
                let names = parameters.into_iter().flat_map(identifiers);
                found.extend(names.map(|name| Local {
                    name,
                    node: None,
                    start: node.start(),
                    end: sure,
                    sure,
                }));
            }
            _ => {}
        }
        let is_always = node == body || node.one_of(&SEQUENTIAL);
        waiting.extend(node.named().into_iter().rev().map(|child| {
            let sure = if is_always {
                sure
            } else {
                sure.min(child.end())
            };
            (child, sure)
        }));
    }
    found
}

/// `_module_shapes`: a file's classes by their qualified names below its
/// module, but for those a function holds.
pub fn module_shapes(root: Syn<'_>) -> Shapes {
    fn below<'f>(node: Syn<'f>, prefix: &Rc<str>) -> Vec<(Syn<'f>, Rc<str>)> {
        let held = node.named().into_iter().rev();
        held.map(|child| (child, Rc::clone(prefix))).collect()
    }
    let mut shapes = Shapes::new();
    let mut waiting = below(root, &"".into());
    while let Some((node, mut prefix)) = waiting.pop() {
        if node.is(py::FUNCTION_DEFINITION) {
            continue;
        }
        if node.is(py::CLASS_DEFINITION) {
            let name = format!("{prefix}{}", written(node.field(py::FIELD_NAME)));
            prefix = format!("{name}{DOT}").into();
            record_class(shapes.entry(name).or_default(), node);
        }
        waiting.extend(below(node, &prefix));
    }
    shapes
}

fn record_class(shape: &mut Shape, class: Syn<'_>) {
    let parameters = type_parameters(class);
    if !parameters.is_empty() {
        shape.parameters = parameters;
    }
    for base in all_applied(&written(class.field(py::FIELD_SUPERCLASSES))) {
        shape.record_base(base);
    }
    if shape.parameters.is_empty() {
        return;
    }
    let body = class.field(py::FIELD_BODY);
    let members = body.into_iter().flat_map(Syn::named);
    for method in members.filter(|member| member.is(py::FUNCTION_DEFINITION)) {
        let name = written(method.field(py::FIELD_NAME));
        let result = written(method.field(py::FIELD_RETURN_TYPE));
        shape.record_return(name, &result, &type_parameters(method));
    }
}

/// The types written in one module.
pub struct Written<'f, 'r, 'm> {
    pub resolver: &'r Resolver<'f>,
    pub module_qn: &'m str,
}

impl<'f: 'm, 'm> Reader for Written<'f, '_, 'm> {
    fn class(&self, name: &str) -> Option<String> {
        let view = self.resolver.view();
        let is_class = |found: &String| view.is_class(found);
        let own = Some(joined(self.module_qn, name)).filter(is_class);
        own.or_else(|| {
            let found = self.resolver.class_of_type(name, self.module_qn);
            found.or_else(|| Some(name.to_owned())).filter(is_class)
        })
    }

    fn shape(&self, owner: &str) -> Option<(Self, Arc<Shapes>, String)> {
        let view = self.resolver.view();
        let module_qn = view.claim(view.module_of(owner)?)?.module_qn.as_str();
        let shapes = self.resolver.shapes_in(module_qn);
        let below = owner[module_qn.len() + DOT.len_utf8()..].to_owned();
        let there = Written {
            resolver: self.resolver,
            module_qn,
        };
        shapes
            .contains_key(&below)
            .then_some((there, shapes, below))
    }

    fn parents(&self, owner: &str) -> Vec<String> {
        let parents = self.resolver.view().parents(owner).iter();
        parents.map(|parent| (*parent).to_owned()).collect()
    }
}

/// `_local_receiver`: the instance an assignment gives its name, by its
/// annotation, or by a call of an applied class.
fn local_instance(
    types: &Written<'_, '_, '_>,
    local: Syn<'_>,
    hidden: &HashSet<String>,
) -> Option<Instance> {
    let annotation = written(local.field(py::FIELD_TYPE));
    if applied(&annotation).is_some() {
        return types.instance(&annotation, hidden);
    }
    let called = local.field(py::FIELD_RIGHT)?.field(py::FIELD_FUNCTION)?;
    let is_applied = called.is(py::SUBSCRIPT);
    is_applied
        .then(|| types.instance(&written(Some(called)), hidden))
        .flatten()
}

impl Written<'_, '_, '_> {
    /// `caller_generics`.
    pub fn in_caller(&self, caller: Syn<'_>) -> Generics {
        const APPLIES: u8 = b'[';
        let mut found = Generics::default();
        let Some(body) = caller.field(py::FIELD_BODY) else {
            return found;
        };
        let hidden = visible_type_parameters(caller);
        for (name, annotation) in typed_parameters(caller) {
            if let Some(instance) = self.instance(&annotation, &hidden) {
                found.bind_parameter(name, instance, body.start(), body.end());
            }
        }
        // Most bodies apply no type, and need no walk.
        let text = &body.file.source[body.node.byte_range()];
        if found.is_empty() && !text.contains(&APPLIES) {
            return found;
        }
        for local in caller_locals(body, self.resolver.view().interpreter) {
            let (receiver, result) = match local.node {
                Some(node) => {
                    let whole = written(Some(node));
                    let result = found.result(written_value(&whole), node.start());
                    let result = result.map(str::to_owned);
                    (local_instance(self, node, &hidden), result)
                }
                None => (None, None),
            };
            let binding = Binding {
                start: local.start,
                end: local.end,
                sure: local.sure,
                receiver,
                result,
            };
            found.bind_local(local.name, binding);
        }
        found
    }
}
