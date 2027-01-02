//! What a method's first parameter is, and what its class's methods return
//! through it (the receiver methods of `PythonTypeInferenceEngine` in
//! `codebase_rag/parsers/py/type_inference.py`).

use super::answers::Answered;
use super::infer::Infer;
use super::lookups::parted;
use super::returns::{list_of, CLS, SELF};
use super::scopes::{own_identifier, parameter_names, LEFT_BINDERS};
use super::syntax_node::Syn;
use super::withs::first_parameter;
use crate::engine::ignore::python_str::strip;
use crate::engine::merge::Label;
use crate::engine::py::syntax as py;
use crate::trees::Preorder;

const DOT: char = '.';
const AT: char = '@';
const CALLED: char = '(';
const STATIC_METHOD: &str = "staticmethod";
const CLASS_METHOD: &str = "classmethod";
/// Methods that take the class without a decorator
/// (`cs.PY_IMPLICIT_CLASS_RECEIVERS`).
const IMPLICIT_CLASS_RECEIVERS: [&str; 3] = ["__class_getitem__", "__init_subclass__", "__new__"];
/// A definition with a body of its own, and the parts of it read outside that
/// body (`_INNER_SCOPE_OUTER_FIELDS`).
const OUTER_PARTS: [(&str, &[&str]); 3] = [
    (
        py::FUNCTION_DEFINITION,
        &[py::FIELD_PARAMETERS, py::FIELD_RETURN_TYPE],
    ),
    (py::LAMBDA, &[py::FIELD_PARAMETERS, py::FIELD_RETURN_TYPE]),
    (py::CLASS_DEFINITION, &[py::FIELD_SUPERCLASSES]),
];
/// Targets gone into for the names they bind (`_PATTERN_TYPES`).
const PATTERNS: [&str; 6] = [
    py::PATTERN_LIST,
    py::TUPLE_PATTERN,
    py::LIST_PATTERN,
    py::AS_PATTERN_TARGET,
    py::TUPLE,
    py::LIST,
];

/// `_has_decorator`: whether a decorator's last name is `name`.
pub fn has_decorator(definition: Syn<'_>, name: &str) -> bool {
    let decorated = definition.parent();
    let decorated = decorated.filter(|parent| parent.is(py::DECORATED_DEFINITION));
    let children = decorated.into_iter().flat_map(Syn::named);
    children
        .filter(|child| child.is(py::DECORATOR))
        .any(|decorator| {
            let text = decorator.text();
            let called = strip(text.trim_start_matches(AT)).split(CALLED).next();
            called.and_then(|called| called.rsplit(DOT).next()) == Some(name)
        })
}

pub fn is_static_method(definition: Syn<'_>) -> bool {
    has_decorator(definition, STATIC_METHOD)
}

/// The defs around `caller` up to the class they are in, itself first; None
/// outside a class.
fn defs_in_class(caller: Syn<'_>) -> Option<Vec<Syn<'_>>> {
    let mut defs = Vec::new();
    for node in std::iter::once(caller).chain(caller.around()) {
        if node.is(py::CLASS_DEFINITION) {
            return (!defs.is_empty()).then_some(defs);
        }
        if node.is(py::FUNCTION_DEFINITION) {
            defs.push(node);
        }
    }
    None
}

/// `receiver_is_the_class`: whether the method around `caller` takes the class
/// itself.
pub fn receiver_is_the_class(caller: Syn<'_>) -> bool {
    let defs = defs_in_class(caller).unwrap_or_default();
    defs.last().is_some_and(|method| {
        has_decorator(*method, CLASS_METHOD)
            || method
                .name()
                .is_some_and(|name| IMPLICIT_CLASS_RECEIVERS.contains(&name.as_ref()))
    })
}

/// `_binds_name`: whether a target binds `name` as a plain local.
fn target_binds(target: Syn<'_>, name: &str) -> bool {
    let mut pending = vec![target];
    while let Some(node) = pending.pop() {
        if node.is(py::IDENTIFIER) {
            if node.spells(name) {
                return true;
            }
        } else if node.one_of(&PATTERNS) {
            pending.extend(node.named());
        }
    }
    false
}

/// `_is_bare_name`: whether `node` is the one name `name`.
fn is_bare_name(node: Syn<'_>, name: &str) -> bool {
    let node = if node.is(py::DOTTED_NAME) {
        node.only()
    } else {
        Some(node)
    };
    node.is_some_and(|node| node.is(py::IDENTIFIER) && node.spells(name))
}

/// `_binding_target`: what a statement or expression that binds one target
/// binds.
fn binding_target(node: Syn<'_>) -> Option<Syn<'_>> {
    match node.kind() {
        kind if LEFT_BINDERS.contains(&kind) => node.field(py::FIELD_LEFT),
        py::NAMED_EXPRESSION => node.field(py::FIELD_NAME),
        py::ALIASED_IMPORT => node.field(py::FIELD_ALIAS),
        // `case <pattern> as self:` has no alias field.
        py::AS_PATTERN => node.field(py::FIELD_ALIAS).or_else(|| node.last()),
        _ => None,
    }
}

/// `_case_pattern_captures`: whether a direct child of a `case` or keyword
/// pattern captures `name`.
fn captures(pattern: Syn<'_>, name: &str) -> bool {
    let keyword = usize::from(pattern.is(py::KEYWORD_PATTERN));
    pattern.named().into_iter().skip(keyword).any(|child| {
        let captured = child.is(py::SPLAT_PATTERN).then(|| child.first());
        is_bare_name(captured.flatten().unwrap_or(child), name)
    })
}

/// `_node_binds`: whether this one node binds `name`.
fn node_binds(node: Syn<'_>, name: &str) -> bool {
    if let Some(target) = binding_target(node) {
        return target_binds(target, name);
    }
    let imported = || node.fields(py::FIELD_NAME).into_iter();
    match node.kind() {
        py::CASE_PATTERN | py::KEYWORD_PATTERN => captures(node, name),
        py::IMPORT_FROM_STATEMENT => imported().any(|imported| is_bare_name(imported, name)),
        py::IMPORT_STATEMENT => imported()
            .filter(|imported| imported.is(py::DOTTED_NAME))
            .filter_map(Syn::first)
            .any(|head| is_bare_name(head, name)),
        _ => false,
    }
}

/// `_rebinds`: whether the def's own body binds `name` in any form.
pub fn rebinds(definition: Syn<'_>, name: &str) -> bool {
    let mut parts = vec![definition];
    while let Some(part) = parts.pop() {
        let mut nodes = Preorder::new(part.node);
        while let Some(node) = nodes.next() {
            let node = Syn { node, ..part };
            if node == definition {
                continue;
            }
            let nested = OUTER_PARTS.iter().find(|(kind, _)| node.is(kind));
            if let Some((_, fields)) = nested {
                nodes.skip_children();
                parts.extend(fields.iter().filter_map(|field| node.field(field)));
            } else if node_binds(node, name) {
                return true;
            }
        }
    }
    false
}

/// `_receiver_parameter_names`: the receiver `caller` sees, `self` or `cls`:
/// the first parameter of the method directly in the class, unless that is
/// static, or a def between the two takes or binds the name itself.
pub fn receiver(caller: Syn<'_>) -> Option<&'static str> {
    let known = caller.file.receivers.borrow().get(&caller.id()).copied();
    known.unwrap_or_else(|| {
        let found = receiver_of(caller);
        let mut receivers = caller.file.receivers.borrow_mut();
        receivers.insert(caller.id(), found);
        found
    })
}

fn receiver_of(caller: Syn<'_>) -> Option<&'static str> {
    let defs = defs_in_class(caller)?;
    let (method, inner) = defs.split_last()?;
    if is_static_method(*method) {
        return None;
    }
    let first = own_identifier(first_parameter(*method)?)?;
    let receiver = [SELF, CLS].into_iter().find(|name| first.spells(name))?;
    let takes = |def: &Syn<'_>| parameter_names(*def).iter().any(|name| name == receiver);
    if inner.iter().any(takes) || defs.iter().any(|def| rebinds(*def, receiver)) {
        return None;
    }
    Some(receiver)
}

impl<'f> Infer<'f> {
    /// `_inherited_return_type`: what the first declaration of a method in the
    /// order its class looks it up returns, `Self` being that class.
    pub(super) fn inherited_return(&self, method_qn: &str) -> Answered<Option<String>> {
        let (class, method) = parted(method_qn);
        if !self.view.is_class(class) {
            return Ok(None);
        }
        for owner in self.view.order(class) {
            let is_outside = !self.view.contains(&owner);
            if self.view.binds_non_method(&owner, method)
                || is_outside && self.view.library.may_bind(&owner, method)
            {
                return Ok(None);
            }
            let declared = format!("{owner}{DOT}{method}");
            if !self.view.contains(&declared) {
                continue;
            }
            if owner == class || !self.view.is(&declared, Label::Method) {
                return Ok(None);
            }
            let Some(node) = self.method_node(&declared) else {
                return Ok(None);
            };
            return match self.return_through(node, &owner, method_qn) {
                Some(found) => Ok(Some(found)),
                None => self.method_return(&declared),
            };
        }
        Ok(None)
    }

    /// `_return_type_through`: the class an inherited method was looked up on,
    /// or a container of it, when that is what it returns.
    fn return_through(&self, method: Syn<'f>, owner: &str, requested: &str) -> Option<String> {
        let is_async = method.children().iter().any(|child| child.is(py::ASYNC));
        if is_async || is_static_method(method) {
            return None;
        }
        let (class, _) = parted(requested);
        if method.field(py::FIELD_RETURN_TYPE).is_some() {
            let (module_qn, _) = parted(owner);
            let written = self.annotated_return(method, requested, module_qn)?;
            return (written == class || written == list_of(class)).then_some(written);
        }
        let name = receiver(method)?;
        self.returns_receiver(method, name, receiver_is_the_class(method))
            .then(|| class.to_owned())
    }
}
