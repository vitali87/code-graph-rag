//! The type of a receiver that is written where the call is and never becomes
//! a variable: `(a / b).run()`, `make().run()`. It reaches the resolution of
//! the call as text, which is read as a module of its own.

use super::answers::Answered;
use super::infer::Infer;
use super::literals::literal_type;
use super::syntax_node::Syn;
use super::Types;
use crate::engine::py::syntax as py;

const OPEN: char = '(';
/// The longest text that is read for its operators
/// (`_MAX_INLINE_EXPRESSION_CHARS`).
const MAX_TEXT: usize = 512;
/// The words and the signs one of which an operator's text has
/// (`_INLINE_KEYWORD_RE`, `_INLINE_OPERATOR_TOKENS`: the rest of those hold
/// one of these).
const WORDS: [&str; 3] = ["or", "and", "if"];
const SIGNS: [char; 9] = ['+', '-', '*', '/', '%', '@', '|', '&', '^'];
const SHIFTS: [&str; 2] = ["<<", ">>"];
/// What is typed by its operands (`_INLINE_EXPRESSION_NODE_TYPES`).
const OPERATORS: [&str; 3] = [
    py::BOOLEAN_OPERATOR,
    py::CONDITIONAL_EXPRESSION,
    py::BINARY_OPERATOR,
];
/// The letters a string's prefix is made of, two at most, and what else a
/// literal starts with (`_LITERAL_RECEIVER_START`).
const PREFIXES: &str = "rRbBuUfF";
const MAX_PREFIX: usize = 2;
const QUOTES: [char; 2] = ['"', '\''];
const OPENERS: &str = "[{(0123456789";

/// Whether `text` may be a literal by how it starts.
fn opens_literal(text: &str) -> bool {
    if text.starts_with(|first| OPENERS.contains(first)) {
        return true;
    }
    let quote = text.trim_start_matches(|letter| PREFIXES.contains(letter));
    text.len() - quote.len() <= MAX_PREFIX && quote.starts_with(QUOTES)
}

impl<'f> Infer<'f> {
    /// The one expression statement `text` is, read without an error.
    fn only_expression(&self, text: &str) -> Option<Syn<'f>> {
        let root = self.parsed(text)?.root();
        if root.node.has_error() {
            return None;
        }
        let statement = root.only()?;
        let statement = statement.is(py::EXPRESSION_STATEMENT).then_some(statement);
        statement?.only()
    }

    /// Whether `text` is a literal (`python_literal_text_type`): a list
    /// comprehension is one here, as its value is a list for sure.
    pub fn is_literal(&self, text: &str) -> bool {
        if !opens_literal(text) {
            return false;
        }
        let Some(mut node) = self.only_expression(text) else {
            return false;
        };
        while node.is(py::PARENTHESIZED_EXPRESSION) {
            match node.only() {
                Some(inner) => node = inner,
                None => return false,
            }
        }
        node.is(py::LIST_COMPREHENSION) || literal_type(node).is_some()
    }

    /// Whether `text` holds a word or a sign an operator is written with.
    fn has_operator(&self, text: &str) -> bool {
        let is_word = |character: char| self.view.interpreter.is_word(character);
        let mut words = text.split(|character| !is_word(character));
        text.contains(SIGNS)
            || SHIFTS.iter().any(|shift| text.contains(shift))
            || words.any(|word| WORDS.contains(&word))
    }

    /// `_get_inline_expression_type`: what the operator, the conditional or
    /// the boolean expression `text` gives.
    pub fn inline_type(
        &self,
        text: &str,
        module_qn: &str,
        types: &Types,
    ) -> Answered<Option<String>> {
        if text.chars().count() > MAX_TEXT || !self.has_operator(text) {
            return Ok(None);
        }
        let mut node = self.parsed(text).and_then(|file| file.root().first());
        if let Some(statement) = node.filter(|node| node.is(py::EXPRESSION_STATEMENT)) {
            node = statement.first();
        }
        while let Some(around) = node.filter(|node| node.is(py::PARENTHESIZED_EXPRESSION)) {
            node = around.first();
        }
        let Some(operator) = node.filter(|node| node.one_of(&OPERATORS)) else {
            return Ok(None);
        };
        let found = self.operand_type(operator, types, module_qn)?;
        let Some(found) = found.filter(|found| !found.is_empty()) else {
            return Ok(None);
        };
        if let Some(imported) = self.view.imported(module_qn, &found) {
            return Ok(Some(imported.to_owned()));
        }
        Ok(self.view.class_named(&found, module_qn).or(Some(found)))
    }

    /// `_infer_expression_return_type`: the type of the receiver `text`: a
    /// variable's, an operator's, or what the call it ends in gives.
    pub fn receiver_type(
        &self,
        text: &str,
        module_qn: &str,
        types: &Types,
    ) -> Answered<Option<String>> {
        let held = types.get(text).filter(|held| !held.is_empty());
        if let Some(held) = held.filter(|_| !text.contains(OPEN)) {
            let imported = self.view.imported(module_qn, held);
            let class = || self.view.class_named(held, module_qn);
            return Ok(imported.map(str::to_owned).or_else(class));
        }
        if let Some(found) = self.inline_type(text, module_qn, types)? {
            return Ok(Some(found));
        }
        self.method_call_type(text, module_qn, Some(types), None)
    }
}
