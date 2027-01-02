//! What a caller's own variables stand for when they are called
//! (`_build_local_alias_map`, `_build_factory_alias_map`): `run = self._run`
//! makes `run()` a call of the method, and `handler = make_handler(f)` one of
//! whatever the factory gives back.

use std::collections::HashMap;

use super::body::Body;
use super::text::{joined, DOT};
use super::Verdict;
use crate::engine::py::syntax as py;
use crate::engine::py::types::syntax_node::Syn;

const DEFINITIONS: [&str; 2] = [py::FUNCTION_DEFINITION, py::CLASS_DEFINITION];
const NAMES: [&str; 2] = [py::IDENTIFIER, py::ATTRIBUTE];
const GETATTR: &str = "getattr";

/// A function that a variable holds the result of, and whether that is sure.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Factory {
    pub qualified_name: String,
    pub is_exact: bool,
}

/// The assignments of the caller's own code to one plain name, the last
/// first, by that name.
fn assigned<'f>(caller: Syn<'f>) -> Vec<(String, Syn<'f>, Syn<'f>)> {
    let mut found = Vec::new();
    let mut waiting = caller.children();
    while let Some(node) = waiting.pop() {
        if node.one_of(&DEFINITIONS) {
            continue;
        }
        if node.is(py::ASSIGNMENT) {
            let target = node.field(py::FIELD_LEFT);
            let target = target.filter(|target| target.is(py::IDENTIFIER));
            if let Some((target, value)) = target.zip(node.field(py::FIELD_RIGHT)) {
                found.push((target.text().into_owned(), node, value));
            }
        }
        waiting.extend(node.children());
    }
    found
}

/// What a string holds, if it is one piece of text (`_resolve_str_const`).
fn string(node: Syn<'_>) -> Option<String> {
    let mut children = node.children().into_iter();
    let content = children.find(|child| child.is(py::STRING_CONTENT))?;
    Some(content.text().into_owned())
}

impl<'f> Body<'f, '_> {
    /// `_build_local_alias_map`: what `name` was given by its last assignment
    /// that gives it a name, as it is written there.
    pub fn alias(&self, name: &str) -> Option<&str> {
        let aliases = self.aliases.get_or_init(|| {
            let mut aliases = HashMap::new();
            for (name, _, value) in assigned(self.node) {
                if let Some(written) = self.reference(value) {
                    aliases.entry(name).or_insert(written);
                }
            }
            aliases
        });
        aliases.get(name).map(String::as_str)
    }

    /// `_alias_reference_text`.
    fn reference(&self, value: Syn<'f>) -> Option<String> {
        let name = |node: Syn<'f>| {
            let text = node.one_of(&NAMES).then(|| node.text());
            text.filter(|text| !text.is_empty()).map(Into::into)
        };
        match value.kind() {
            py::CONDITIONAL_EXPRESSION => {
                let first = value.first().and_then(name);
                first.or_else(|| value.last().and_then(name))
            }
            py::CALL => self.member_asked(value),
            _ => name(value),
        }
    }

    /// `_getattr_reference_text`: `x.run` for `getattr(x, "run")`.
    fn member_asked(&self, call: Syn<'f>) -> Option<String> {
        let called = call.field(py::FIELD_FUNCTION)?;
        let arguments = call.field(py::FIELD_ARGUMENTS)?.named();
        let [receiver, name, ..] = arguments.as_slice() else {
            return None;
        };
        if !called.spells(GETATTR) || !receiver.one_of(&NAMES) {
            return None;
        }
        Some(joined(&receiver.text(), &self.constant(*name)?))
    }

    /// `_resolve_str_const`: the text a string, or the name of a module's
    /// constant, stands for.
    fn constant(&self, node: Syn<'f>) -> Option<String> {
        if node.is(py::STRING) {
            return string(node);
        }
        let name = node.one_of(&NAMES).then(|| node.text())?;
        let view = self.resolver.view();
        let import = |name: &str| view.target(self.module_qn, name);
        let (module_qn, name) = match name.rsplit_once(DOT) {
            Some((module, name)) => (import(module).unwrap_or(module), name),
            None => {
                let import = import(&name).filter(|target| !target.is_empty());
                let module = import.map(|target| match target.rsplit_once(DOT) {
                    Some((module, _)) => module,
                    None => target,
                });
                (module.unwrap_or(self.module_qn), name.as_ref())
            }
        };
        self.module_constant(module_qn, name)
    }

    /// `_module_string_constant`.
    fn module_constant(&self, module_qn: &str, name: &str) -> Option<String> {
        let root = self.resolver.infer.file(module_qn)?.root();
        let statements = root.children().into_iter();
        let statements = statements.filter(|node| node.is(py::EXPRESSION_STATEMENT));
        let mut values = statements.filter_map(|statement| {
            let assignment = *statement.children().first()?;
            let target = assignment.is(py::ASSIGNMENT);
            let target = target.then(|| assignment.field(py::FIELD_LEFT)).flatten()?;
            let value = assignment.field(py::FIELD_RIGHT)?;
            let is_wanted = target.is(py::IDENTIFIER) && target.spells(name);
            (is_wanted && value.is(py::STRING)).then_some(value)
        });
        string(values.next()?)
    }

    /// `_build_factory_alias_map`: the function whose result `name` holds.
    pub fn factory(&self, name: &str) -> Option<&Factory> {
        let factories = self.factories.get_or_init(|| {
            let mut factories = HashMap::new();
            let assigned = assigned(self.node).into_iter();
            for (name, assignment, value) in assigned.filter(|(.., value)| value.is(py::CALL)) {
                let point = Some(assignment.start());
                let Some(called) = value.field_text(py::FIELD_FUNCTION) else {
                    continue;
                };
                if let Some(hit) = self.resolved(&called, self.types, point) {
                    let is_exact = self.resolver.verdict() == Verdict::Exact;
                    factories.entry(name).or_insert(Factory {
                        qualified_name: hit.qualified_name,
                        is_exact,
                    });
                }
            }
            factories
        });
        factories.get(name)
    }
}
