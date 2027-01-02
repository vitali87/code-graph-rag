//! The builtin a literal is (`codebase_rag/parsers/py/utils.py`), which
//! `d = {}` gives `d`, so that `d.get(k)` is `dict.get`.

use super::infer::Infer;
use super::returns::is_capitalised;
use super::syntax_node::Syn;
use crate::engine::py::syntax as py;

const DOT: char = '.';
const STR: &str = "str";
const BYTES: &str = "bytes";
const INT: &str = "int";
const FLOAT: &str = "float";
/// The literals whose elements are iterated (`cs.PY_ITERABLE_LITERALS`).
const ITERABLES: [&str; 3] = [py::LIST, py::SET, py::TUPLE];

/// `_string_literal_type`: `bytes` when the string's prefix says so, or its
/// first part's.
fn string_type(node: Syn<'_>) -> &'static str {
    let first = node.is(py::CONCATENATED_STRING).then(|| node.first());
    let first = first.flatten().unwrap_or(node);
    let start = first.children().into_iter().next();
    let prefix = start.filter(|start| start.is(py::STRING_START));
    match prefix.map(|prefix| prefix.text()) {
        Some(prefix) if prefix.contains(['b', 'B']) => BYTES,
        _ => STR,
    }
}

/// `python_literal_type`: the builtin a literal evaluates to, None for
/// anything else. Parentheses and a number's sign keep its type.
pub fn literal_type(node: Syn<'_>) -> Option<&'static str> {
    let (mut node, mut is_signed) = (node, false);
    let builtin = loop {
        match node.kind() {
            py::PARENTHESIZED_EXPRESSION => node = node.only()?,
            py::UNARY_OPERATOR => {
                node = node.field(py::FIELD_ARGUMENT)?;
                is_signed = true;
            }
            py::STRING | py::CONCATENATED_STRING => break string_type(node),
            py::DICTIONARY | py::DICTIONARY_COMPREHENSION => break "dict",
            py::LIST => break "list",
            py::SET | py::SET_COMPREHENSION => break "set",
            py::TUPLE => break "tuple",
            py::INTEGER => break INT,
            py::FLOAT => break FLOAT,
            _ => return None,
        }
    };
    (!is_signed || [INT, FLOAT].contains(&builtin)).then_some(builtin)
}

/// `literal_element_type`: the class every element of a literal constructs;
/// None where one may be anything else.
pub fn element_class(literal: Syn<'_>) -> Option<String> {
    if !literal.one_of(&ITERABLES) {
        return None;
    }
    let mut class: Option<String> = None;
    for element in literal.named() {
        if element.is(py::COMMENT) {
            continue;
        }
        let constructor = element
            .is(py::CALL)
            .then(|| element.field(py::FIELD_FUNCTION));
        let constructor = constructor.flatten()?;
        let name = constructor.is(py::IDENTIFIER).then(|| constructor.text())?;
        if !is_capitalised(&name) || class.as_ref().is_some_and(|class| *class != name) {
            return None;
        }
        class = Some(name.into_owned());
    }
    class
}

impl<'f> Infer<'f> {
    /// `_literal_type`: the builtin a literal is, unless the module binds its
    /// name, with its element for a container of like constructors:
    /// `[Widget()]` is a `list[Widget]`.
    pub fn literal_value_type(&self, value: Syn<'f>, module_qn: &str) -> Option<String> {
        let builtin = literal_type(value)?;
        // `module_binds_name`.
        if self.view.target(module_qn, builtin).is_some()
            || self.view.contains(&format!("{module_qn}{DOT}{builtin}"))
        {
            return None;
        }
        let element = element_class(value);
        // `def show(Widget)` can hand over any class.
        let element = element.filter(|element| !self.is_shadowed_at(value, element, module_qn));
        Some(match element {
            Some(element) => format!("{builtin}[{element}]"),
            None => builtin.to_owned(),
        })
    }
}
