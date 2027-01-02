//! What a homogeneous container holds, by its type as it is written, and what
//! a loop over a value gives its variable (the loop methods of
//! `codebase_rag/parsers/py/variable_analyzer.py`).

use super::annotations::{argument_of, is_dotted_name, is_word, reduce_optional};
use super::answers::Answered;
use super::infer::Infer;
use super::literals::element_class;
use super::lookups::head_of;
use super::returns::{container_name, homogeneous_element, LIST, SELF_PREFIX};
use super::syntax_node::Syn;
use super::traversal::bound_name;
use super::Types;
use crate::engine::py::syntax as py;
use crate::engine::py::Interpreter;

const DOT: char = '.';
const OPEN: char = '[';
const STR: &str = "str";
/// The builtins a literal is typed as (`cs.PY_BUILTIN_VALUE_TYPES`).
pub const BUILTINS: [&str; 8] = [
    "bytes", "dict", "float", "int", "list", "set", "str", "tuple",
];
/// Where the standard containers are imported from
/// (`cs.PY_STANDARD_CONTAINER_MODULES`).
const STANDARD_MODULES: [&str; 5] = [
    "builtins",
    "collections",
    "collections.abc",
    "typing",
    "typing_extensions",
];
/// Literals a loop goes over (`cs.PY_ITERABLE_LITERALS`).
const ITERABLE_LITERALS: [&str; 3] = [py::LIST, py::SET, py::TUPLE];
/// The method of a repository class of this name that says what a repository
/// gives (`_analyze_repository_item_type`).
const REPOSITORY_MODULE: &str = ".models.base.";
const REPOSITORY_CREATE: &str = "Repository.create";
const REPOSITORY_ITEM: &str = "BaseModel";
const ALL: &str = "all_";

/// What `^(?:\w+\.)*name\[inner\]$` finds (`cs.PY_ITERATION_CONTAINER_PATTERN`):
/// the head, and the type of the elements where they have one.
pub fn iterated<'t>(
    text: &'t str,
    interpreter: &dyn Interpreter,
) -> Option<(&'t str, Option<&'t str>)> {
    let (head, _) = text.split_once(OPEN)?;
    let (module, name) = head.rsplit_once(DOT).unwrap_or(("", head));
    let is_written =
        |part: &str| !part.is_empty() && part.chars().all(|held| is_word(held, interpreter));
    if name.len() != head.len() && !module.split(DOT).all(is_written) {
        return None;
    }
    let (name, limit) = container_name(name)?;
    let inner = argument_of(&text[head.len() - name.len()..], name)?;
    let element = homogeneous_element(name, limit, inner);
    Some((head, element.filter(|element| !element.is_empty())))
}

impl<'f> Infer<'f> {
    /// `_container_element_type`: what a standard container's type says it
    /// iterates.
    pub fn element_type(&self, spelled: &str, module_qn: &str) -> Option<String> {
        let (head, element) = iterated(spelled, self.view.interpreter)?;
        if !self.is_standard_container(head, module_qn) {
            return None;
        }
        let name = reduce_optional(element?);
        // One resolved already carries its folders' names, and `my-shop` is no
        // identifier; the class being indexed says it is a name.
        (self.view.contains(name) || is_dotted_name(name, self.view.interpreter))
            .then(|| name.to_owned())
    }

    /// `_is_standard_container`: whether the module reads `head` as Python's
    /// own container, not as one the project defines.
    pub fn is_standard_container(&self, head: &str, module_qn: &str) -> bool {
        if head == LIST {
            return true;
        }
        let name = self.annotated_name(head, module_qn);
        match name.rsplit_once(DOT) {
            Some((module, _)) => STANDARD_MODULES.contains(&module),
            None => !self.view.contains(&format!("{module_qn}{DOT}{head}")),
        }
    }

    /// `_analyze_comprehension`.
    pub fn type_comprehension(
        &self,
        comprehension: Syn<'f>,
        types: &mut Types,
        module_qn: &str,
    ) -> Answered<()> {
        for child in comprehension.children() {
            if child.is(py::FOR_IN_CLAUSE) {
                self.type_loop(child, types, module_qn)?;
            }
        }
        Ok(())
    }

    /// `_analyze_for_clause`: the one name a loop or a comprehension's clause
    /// binds, by what it goes over.
    pub fn type_loop(&self, clause: Syn<'f>, types: &mut Types, module_qn: &str) -> Answered<()> {
        let target = clause.field(py::FIELD_LEFT);
        let Some((target, iterable)) = target.zip(clause.field(py::FIELD_RIGHT)) else {
            return Ok(());
        };
        if let Some(name) = bound_name(target) {
            let element = self.iterated_type(iterable, types, module_qn)?;
            if let Some(element) = element.filter(|element| !element.is_empty()) {
                types.insert(name, element);
            }
        }
        Ok(())
    }

    /// `_infer_iterable_element_type`.
    pub(super) fn iterated_type(
        &self,
        iterable: Syn<'f>,
        types: &Types,
        module_qn: &str,
    ) -> Answered<Option<String>> {
        if iterable.one_of(&ITERABLE_LITERALS) {
            let element = element_class(iterable);
            return Ok(element.filter(|element| !self.is_shadowed_at(iterable, element, module_qn)));
        }
        let text = iterable.text();
        if text.is_empty() {
            return Ok(None);
        }
        let held = match iterable.kind() {
            py::CALL => {
                let called =
                    self.method_call_type(&text, module_qn, Some(types), Some(iterable))?;
                match called.filter(|called| !called.is_empty()) {
                    Some(called) => Some(called),
                    None => self.own_method_type(iterable, module_qn)?,
                }
            }
            py::ATTRIBUTE => types.get(text.as_ref()).cloned(),
            py::IDENTIFIER => {
                let of_enum = self.enum_class(iterable, module_qn);
                return Ok(of_enum.or_else(|| self.elements_of(&text, types, module_qn)));
            }
            _ => None,
        };
        Ok(held.and_then(|held| self.element_type(&held, module_qn)))
    }

    /// `_self_method_element_type`: what `self.m()` returns by the class the
    /// call is in.
    fn own_method_type(&self, call: Syn<'f>, module_qn: &str) -> Answered<Option<String>> {
        let callee = call.field(py::FIELD_FUNCTION);
        let callee = callee.filter(|callee| callee.is(py::ATTRIBUTE));
        let text = callee.map(Syn::text).unwrap_or_default();
        let method = text
            .strip_prefix(SELF_PREFIX)
            .filter(|method| !method.contains(DOT));
        let class = call.around().find(|node| node.is(py::CLASS_DEFINITION));
        let Some((method, class)) = method.zip(class.and_then(Syn::name)) else {
            return Ok(None);
        };
        self.method_return(&format!("{module_qn}{DOT}{class}{DOT}{method}"))
    }

    /// `_infer_variable_element_type`.
    fn elements_of(&self, name: &str, types: &Types, module_qn: &str) -> Option<String> {
        match types.get(name).map(String::as_str) {
            // A string is iterated as strings of one character.
            Some(STR) => Some(STR.to_owned()),
            // A builtin value (`d = {}`) is not iterated as itself.
            Some(held) if !BUILTINS.contains(&held) => self.element_type(held, module_qn),
            _ if name.contains(ALL) || name.ends_with('s') => self.repository_item(module_qn),
            _ => None,
        }
    }

    /// `_analyze_repository_item_type`.
    fn repository_item(&self, module_qn: &str) -> Option<String> {
        let project = head_of(module_qn);
        let own = format!("{project}{REPOSITORY_MODULE}{REPOSITORY_CREATE}");
        (self.view.contains(&own) || self.view.contains(REPOSITORY_CREATE))
            .then(|| REPOSITORY_ITEM.to_owned())
    }
}
