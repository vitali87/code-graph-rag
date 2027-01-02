//! What pass 2 holds of each Python definition for after stage 6, and the
//! parameters, fields, enum members and constants a file declares, computed
//! where the engine reads it (docs/reports/PHASE4_PYTHON.md, section 3; step
//! 4c), as `engine::go::facts` and `engine::js_ts::facts` compute theirs. Each
//! is a port of the Python that reads it, rule for rule:
//!
//! - a function's or method's type facts (`_extract_python_type_facts` in
//!   `codebase_rag/parsers/type_facts.py`, as `queue_type_facts` holds them):
//!   its return annotation and one type per parameter, the receiver's among
//!   them, each with the span of its annotation, in which
//!   `_mask_annotation_ast` blanks the type parameters declared around it, in
//!   quotes too, so the shared pass that turns the names into RETURNS and
//!   ACCEPTS edges finds the same ones at the same places;
//! - its parameters (`python_declared_parameters` in
//!   `codebase_rag/parsers/parameter_nodes.py`) but a method's receiver;
//! - a class's fields (`python_declared_fields` in
//!   `codebase_rag/parsers/field_nodes.py`): the names its body assigns, those
//!   its `__slots__` lists, and those its methods assign to `self`;
//! - an enum's members (`_python_members` in
//!   `codebase_rag/parsers/enum_variants.py`), for a class one of whose bases
//!   is an `enum` class by the name pass 2 gives it (`is_python_enum`);
//! - the module's constants (`python_declared_constants` in
//!   `codebase_rag/parsers/constant_nodes.py`): the names its own statements
//!   assign that are written in capitals or annotated `Final`.
//!
//! The rows and what is held are built from these once a file's definitions
//! are named (`js_ts::facts::Owner`).

use std::collections::{HashMap, HashSet, VecDeque};

use tree_sitter::Node;

use super::bases::Deferred;
use super::extract::may_hold_statements;
use super::syntax as py;
use super::{Interpreter, Test};
use crate::engine::go::extract::{children, named_children, text};
use crate::engine::go::facts::{blank_range, Span, TypeFacts};
use crate::engine::ignore::python_str::{is_space, split, strip};
use crate::engine::js_ts::facts::{
    DeclaredConstant, DeclaredField, DeclaredParameter, DeclaredVariant,
};

#[cfg(test)]
mod tests;

const DOT: char = '.';
const UNDERSCORE: char = '_';
/// What a dunder's or a private name starts with (`cs.PY_NAME_DUNDER`).
const DUNDER: &str = "__";
/// The marks between parameters, which are none themselves
/// (`_PY_SEPARATORS`).
const SEPARATORS: [&str; 2] = [py::KEYWORD_SEPARATOR, py::POSITIONAL_SEPARATOR];
/// The parameters that carry an annotation (`_PY_TYPED_TYPES`).
const TYPED: [&str; 2] = [py::TYPED_PARAMETER, py::TYPED_DEFAULT_PARAMETER];
/// Those with a default (`_PY_DEFAULTED_TYPES`).
const DEFAULTED: [&str; 2] = [py::DEFAULT_PARAMETER, py::TYPED_DEFAULT_PARAMETER];
/// Those with a star (`_PY_VARIADIC_TYPES`).
const VARIADIC: [&str; 2] = [py::LIST_SPLAT_PATTERN, py::DICTIONARY_SPLAT_PATTERN];
/// The names a receiver goes by (`_PY_IMPLICIT_RECEIVERS`), and those a field
/// is assigned through (`cs.SELF_RECEIVER_KEYWORDS`).
const RECEIVERS: [&str; 2] = ["self", "cls"];
const FIELD_RECEIVERS: [&str; 3] = ["self", "cls", "this"];
/// What a decorator's name stands between (`_decorator_tail_names`), and the
/// one that leaves a method without a receiver (`cs.STATIC_DECORATORS`).
const BEFORE_A_DECORATOR: [char; 7] = ['@', '#', '[', ']', '(', ')', ' '];
const AFTER_A_DECORATOR: [char; 3] = [')', ']', ' '];
const CALLED: char = '(';
const STATIC: &str = "staticmethod";
/// The attribute whose strings name fields.
const SLOTS: &str = "__slots__";
/// The targets that unpack a value into a class's fields
/// (`_PY_TARGET_LISTS`), and into an enum's members
/// (`cs.PY_UNPACKING_TARGET_TYPES`).
const FIELD_LISTS: [&str; 3] = [py::PATTERN_LIST, py::TUPLE_PATTERN, py::TUPLE];
const MEMBER_LISTS: [&str; 3] = [py::PATTERN_LIST, py::TUPLE_PATTERN, py::LIST_PATTERN];
/// The values whose parts members take one each (`_PY_VALUE_SEQUENCES`).
const SEQUENCES: [&str; 3] = [py::EXPRESSION_LIST, py::TUPLE, py::LIST];
/// The attribute that names what is no member of an enum.
const IGNORE: &str = "_ignore_";
/// What a name no import binds is a member of (`cs.PY_BUILTINS_MODULE`).
const BUILTINS: &str = "builtins";
/// The annotation that makes a constant of any name.
const FINAL: &str = "Final";

/// The classes whose subclasses are enums (`cs.PY_ENUM_BASE_QNS`), which the
/// Python suite holds to the constant.
pub const ENUM_BASES: [&str; 12] = [
    "enum.Enum",
    "enum.IntEnum",
    "enum.StrEnum",
    "enum.Flag",
    "enum.IntFlag",
    "enum.ReprEnum",
    "django.db.models.Choices",
    "django.db.models.TextChoices",
    "django.db.models.IntegerChoices",
    "django.db.models.enums.Choices",
    "django.db.models.enums.TextChoices",
    "django.db.models.enums.IntegerChoices",
];
/// What a call makes no member of its result by
/// (`cs.PY_ENUM_NON_MEMBER_CALLEES`), held to the constant too.
pub const NON_MEMBER_CALLEES: [&str; 7] = [
    "builtins.property",
    "builtins.staticmethod",
    "builtins.classmethod",
    "functools.cached_property",
    "enum.nonmember",
    "enum.property",
    "types.DynamicClassAttribute",
];

/// The node kinds `_mask_annotation_ast` blanks or reads that no Python tree
/// holds: the other languages'. A test asks the compiled grammar for each, so
/// a type parameter in scope, as a name or in quotes, stays the whole of what
/// it blanks in a Python annotation.
pub const OTHER_LANGUAGES_KINDS: &[&str] = &[
    "property_identifier",
    "field_identifier",
    "shorthand_property_identifier",
    "lifetime",
    "string_fragment",
    "required_parameter",
    "optional_parameter",
    "rest_parameter",
    "index_signature",
    "parameter_declaration",
    "parameter",
    "type_binding",
    "tuple_element",
    "mapped_type_clause",
    "function_type",
    "constructor_type",
    "construct_signature",
    "call_signature",
    "method_signature",
    "infer_type",
    "conditional_type",
    "nested_type_identifier",
    "scoped_type_identifier",
    "qualified_type",
    "qualified_name",
    "alias_qualified_name",
    "type_query",
    "type_identifier",
    "type_parameters",
    "type_parameter_list",
    "type_parameter_declaration",
    "default_type",
];

/// A node's text, None for none or an empty one.
fn written(node: Option<Node<'_>>, source: &[u8]) -> Option<String> {
    node.map(|node| text(node, source))
        .filter(|text| !text.is_empty())
}

/// `_text`: a node's text without the blanks around it, "" for none.
fn stripped(node: Option<Node<'_>>, source: &[u8]) -> String {
    node.map(|node| strip(&text(node, source)).to_owned())
        .unwrap_or_default()
}

/// Where a name is: its line from 1 and its column.
fn place(name: Node<'_>) -> (usize, usize) {
    let start = name.start_position();
    (start.row + 1, start.column)
}

// ------------------------------------------------------------ type facts

/// `_extract_py_type_param_name`: the name one of a list's type parameters
/// declares, past its star and its bound.
fn type_parameter<'t>(parameter: Node<'t>, source: &[u8]) -> Option<String> {
    let mut current = parameter;
    loop {
        match current.kind() {
            py::IDENTIFIER => {
                return Some(stripped(Some(current), source)).filter(|name| !name.is_empty())
            }
            py::TYPE
            | py::LIST_SPLAT_PATTERN
            | py::DICTIONARY_SPLAT_PATTERN
            | py::CONSTRAINED_TYPE => current = current.named_child(0)?,
            _ => return None,
        }
    }
}

/// `_enclosing_type_params` of each of `function`'s annotations: the type
/// parameters it and every definition around it declares.
fn type_parameters(function: Node<'_>, source: &[u8]) -> HashSet<String> {
    let mut names = HashSet::new();
    let mut around = Some(function);
    while let Some(node) = around {
        if let Some(list) = node.child_by_field_name(py::FIELD_TYPE_PARAMETERS) {
            let parameters = named_children(list).into_iter();
            names.extend(
                parameters
                    .filter(|parameter| parameter.kind() == py::TYPE)
                    .filter_map(|parameter| type_parameter(parameter, source)),
            );
        }
        around = node.parent();
    }
    names
}

/// What a function's annotations are read by.
struct Annotations<'a> {
    source: &'a [u8],
    /// The type parameters in scope.
    declared: HashSet<String>,
    interpreter: &'a dyn Interpreter,
}

impl Annotations<'_> {
    /// `_node_span`: an annotation with text, masked, and its start.
    fn span(&self, annotation: Node<'_>) -> Option<Span> {
        if stripped(Some(annotation), self.source).is_empty() {
            return None;
        }
        let start = annotation.start_position();
        Some(Span {
            text: self.masked(annotation),
            row: start.row,
            column: start.column,
        })
    }

    /// `_mask_annotation_ast`: its text with each use of a type parameter
    /// blanked in place, but one that is a part of a dotted name.
    fn masked(&self, annotation: Node<'_>) -> String {
        if self.declared.is_empty() {
            return text(annotation, self.source);
        }
        let base = annotation.start_byte();
        let mut buf = self.source[annotation.byte_range()].to_vec();
        let dotted = |node: Node<'_>| node.kind() == py::ATTRIBUTE;
        let mut stack = vec![(annotation, annotation.parent().is_some_and(dotted))];
        while let Some((node, in_dotted)) = stack.pop() {
            if node.kind() == py::IDENTIFIER
                && !in_dotted
                && self.declared.contains(&stripped(Some(node), self.source))
            {
                blank_range(&mut buf, node.start_byte() - base..node.end_byte() - base);
                continue;
            }
            if node.kind() == py::STRING {
                self.blank_quoted(node, base, &mut buf);
            }
            let within = named_children(node).into_iter();
            stack.extend(within.map(|child| (child, dotted(node))));
        }
        String::from_utf8_lossy(&buf).into_owned()
    }

    /// `_blank_shadowed_quoted_names`: the same in the text of a quoted
    /// annotation, which starts at `base`.
    fn blank_quoted(&self, string: Node<'_>, base: usize, buf: &mut [u8]) {
        let contents = named_children(string).into_iter();
        for content in contents.filter(|child| child.kind() == py::STRING_CONTENT) {
            let Ok(quoted) = std::str::from_utf8(&self.source[content.byte_range()]) else {
                continue;
            };
            let start = content.start_byte() - base;
            for (at, name) in self.names_in(quoted) {
                let end = at + name.len();
                let before = quoted[..at].trim_end_matches(is_space);
                let after = quoted[end..].trim_start_matches(is_space);
                if self.declared.contains(name) && !before.ends_with(DOT) && !after.starts_with(DOT)
                {
                    blank_range(buf, start + at..start + end);
                }
            }
        }
    }

    /// Each name in `quoted` and where it starts (`_PY_QUOTED_IDENT_RE`): the
    /// characters of a word from its first that is no digit.
    fn names_in<'q>(&self, quoted: &'q str) -> Vec<(usize, &'q str)> {
        let is_word = |held: char| {
            if held.is_ascii() {
                held.is_ascii_alphanumeric() || held == UNDERSCORE
            } else {
                self.interpreter.is_word(held)
            }
        };
        let is_digit = |held: char| {
            held.is_ascii_digit()
                || (!held.is_ascii() && {
                    let held = held.encode_utf8(&mut [0; 4]).to_owned();
                    self.interpreter.holds(Test::Decimal, &held)
                })
        };
        let mut names = Vec::new();
        let mut start = 0;
        for word in quoted.split(|held| !is_word(held)) {
            // What parts two words is one character.
            let parted = quoted[start + word.len()..].chars().next();
            let name = word.trim_start_matches(is_digit);
            if !name.is_empty() {
                names.push((start + word.len() - name.len(), name));
            }
            start += word.len() + parted.map_or(0, char::len_utf8);
        }
        names
    }
}

/// `extract_type_facts(node, PYTHON)`.
pub fn type_facts(node: Node<'_>, source: &[u8], interpreter: &dyn Interpreter) -> TypeFacts {
    let annotations = Annotations {
        source,
        declared: type_parameters(node, source),
        interpreter,
    };
    let span = |annotation: Option<Node<'_>>| annotations.span(annotation?);
    let returned = node.child_by_field_name(py::FIELD_RETURN_TYPE);
    let return_type = Some(stripped(returned, source)).filter(|text| !text.is_empty());
    let slots = node.child_by_field_name(py::FIELD_PARAMETERS).map(|list| {
        let slots = named_children(list).into_iter();
        slots
            .filter(|child| !SEPARATORS.contains(&child.kind()))
            .map(annotation)
            .collect::<Vec<_>>()
    });
    let types = |slots: &Vec<Option<Node<'_>>>| {
        let slots = slots.iter();
        slots
            .map(|annotation| stripped(*annotation, source))
            .collect()
    };
    TypeFacts {
        return_span: return_type.as_ref().and(span(returned)),
        return_type,
        param_types: slots.as_ref().map(types),
        param_spans: slots.map(|slots| slots.into_iter().map(span).collect()),
    }
}

/// A parameter's annotation.
fn annotation(parameter: Node<'_>) -> Option<Node<'_>> {
    TYPED
        .contains(&parameter.kind())
        .then(|| parameter.child_by_field_name(py::FIELD_TYPE))
        .flatten()
}

// ------------------------------------------------------------ parameters

/// `_is_static_decorator`.
pub fn is_static(decorators: &[String]) -> bool {
    decorators.iter().any(|decorator| {
        let named = decorator.trim_start_matches(BEFORE_A_DECORATOR);
        let named = named.split(CALLED).next().unwrap_or(named);
        let last = named.rsplit(DOT).next().unwrap_or(named);
        last.trim_end_matches(AFTER_A_DECORATOR) == STATIC
    })
}

/// `_py_binding`: what names a parameter, and whether it has a star; None for
/// what is no parameter, which a damaged file can hold.
fn binding(parameter: Node<'_>) -> Option<(Node<'_>, bool)> {
    fn identifier(child: &Node<'_>) -> bool {
        child.kind() == py::IDENTIFIER
    }
    fn starred(splat: Node<'_>) -> Option<(Node<'_>, bool)> {
        let name = named_children(splat).into_iter().find(identifier)?;
        Some((name, true))
    }
    match parameter.kind() {
        py::IDENTIFIER => Some((parameter, false)),
        py::LIST_SPLAT_PATTERN | py::DICTIONARY_SPLAT_PATTERN => starred(parameter),
        py::TYPED_PARAMETER | py::DEFAULT_PARAMETER | py::TYPED_DEFAULT_PARAMETER => {
            if let Some(name) = parameter.child_by_field_name(py::FIELD_NAME) {
                return Some((name, false));
            }
            // `*args: int` is a typed parameter around one with a star.
            let inner = parameter.named_child(0);
            if let Some(inner) = inner.filter(|inner| VARIADIC.contains(&inner.kind())) {
                return starred(inner);
            }
            let name = children(parameter).into_iter().find(identifier)?;
            Some((name, false))
        }
        _ => None,
    }
}

/// `python_declared_parameters`: every parameter in order, a method's
/// receiver left out, which takes no place.
pub fn declared_parameters(
    node: Node<'_>,
    source: &[u8],
    has_receiver: bool,
) -> Vec<DeclaredParameter> {
    let list = node.child_by_field_name(py::FIELD_PARAMETERS);
    let mut declared: Vec<DeclaredParameter> = Vec::new();
    let mut may_receive = has_receiver;
    for child in list.map(named_children).unwrap_or_default() {
        let Some((name, variadic)) = binding(child) else {
            continue;
        };
        let Some(written_name) = written(Some(name), source) else {
            continue;
        };
        let receives = std::mem::take(&mut may_receive);
        if receives && RECEIVERS.contains(&written_name.as_str()) {
            continue;
        }
        let (line, column) = place(name);
        declared.push(DeclaredParameter {
            name: written_name,
            index: declared.len(),
            line,
            column,
            type_name: written(annotation(child), source),
            variadic,
            default: DEFAULTED.contains(&child.kind()),
        });
    }
    declared
}

// ---------------------------------------------------------------- fields

/// The assignment a statement is.
fn assigned(statement: Node<'_>) -> Option<Node<'_>> {
    (statement.kind() == py::EXPRESSION_STATEMENT)
        .then(|| statement.child(0))
        .flatten()
        .filter(|child| child.kind() == py::ASSIGNMENT)
}

/// The fields a class declares, each name's first.
#[derive(Default)]
struct Fields {
    declared: Vec<DeclaredField>,
    names: HashSet<String>,
}

impl Fields {
    /// The field `name`, written at `at`.
    fn add(
        &mut self,
        name: Option<String>,
        at: Node<'_>,
        type_name: Option<String>,
        is_static: bool,
    ) {
        let Some(name) = name.filter(|name| self.names.insert(name.clone())) else {
            return;
        };
        let (line, column) = place(at);
        self.declared.push(DeclaredField {
            name,
            line,
            column,
            type_name,
            modifiers: Vec::new(),
            is_static,
            docstring: None,
        });
    }

    /// `_py_class_attributes`: what an assignment in the class's body
    /// declares.
    fn of_the_class(&mut self, assignment: Node<'_>, source: &[u8]) {
        let Some(left) = assignment.child_by_field_name(py::FIELD_LEFT) else {
            return;
        };
        if left.kind() == py::IDENTIFIER {
            let name = written(Some(left), source);
            if name.as_deref() == Some(SLOTS) {
                self.slots(assignment, source);
                return;
            }
            let annotation = assignment.child_by_field_name(py::FIELD_TYPE);
            self.add(name, left, written(annotation, source), true);
        } else if FIELD_LISTS.contains(&left.kind()) {
            let targets = children(left).into_iter();
            for target in targets.filter(|target| target.kind() == py::IDENTIFIER) {
                self.add(written(Some(target), source), target, None, true);
            }
        }
    }

    /// `_py_slots`.
    fn slots(&mut self, assignment: Node<'_>, source: &[u8]) {
        let right = assignment.child_by_field_name(py::FIELD_RIGHT);
        let items = right.map(children).unwrap_or_default().into_iter();
        for item in items.filter(|item| item.kind() == py::STRING) {
            let mut contents = children(item).into_iter();
            let content = contents.find(|child| child.kind() == py::STRING_CONTENT);
            self.add(written(content, source), item, None, true);
        }
    }

    /// `_py_instance_fields`: what a method assigns to `self`, the nearest to
    /// its body first.
    fn of_an_instance(&mut self, method: Node<'_>, source: &[u8]) {
        let body = method.child_by_field_name(py::FIELD_BODY);
        let mut pending: VecDeque<Node<'_>> = body.map(children).unwrap_or_default().into();
        while let Some(node) = pending.pop_front() {
            let assigns = match node.kind() {
                py::ASSIGNMENT => {
                    self.of_self(node, source);
                    true
                }
                // The grammar puts an assignment right under one of these.
                py::EXPRESSION_STATEMENT | py::AUGMENTED_ASSIGNMENT => true,
                // What a nested definition assigns is not the method's.
                py::FUNCTION_DEFINITION | py::CLASS_DEFINITION => continue,
                _ => false,
            };
            if assigns || may_hold_statements(node) {
                pending.extend(children(node));
            }
        }
    }

    /// `_py_self_assignments`.
    fn of_self(&mut self, assignment: Node<'_>, source: &[u8]) {
        let Some(left) = assignment.child_by_field_name(py::FIELD_LEFT) else {
            return;
        };
        let (targets, annotation) = if FIELD_LISTS.contains(&left.kind()) {
            (children(left), None)
        } else {
            (vec![left], assignment.child_by_field_name(py::FIELD_TYPE))
        };
        let attributes = targets.into_iter();
        for target in attributes.filter(|target| target.kind() == py::ATTRIBUTE) {
            let receiver = written(target.child_by_field_name(py::FIELD_OBJECT), source);
            if !receiver.is_some_and(|name| FIELD_RECEIVERS.contains(&name.as_str())) {
                continue;
            }
            if let Some(name) = target.child_by_field_name(py::FIELD_ATTRIBUTE) {
                let type_name = written(annotation, source);
                self.add(written(Some(name), source), name, type_name, false);
            }
        }
    }
}

/// `_py_method_of`: the method a statement of a class's body declares.
fn method_of(statement: Node<'_>) -> Option<Node<'_>> {
    let declared = if statement.kind() == py::DECORATED_DEFINITION {
        statement.child_by_field_name(py::FIELD_DEFINITION)?
    } else {
        statement
    };
    (declared.kind() == py::FUNCTION_DEFINITION).then_some(declared)
}

/// `python_declared_fields`: the fields of `class`, its body's first.
pub fn declared_fields(class: Node<'_>, source: &[u8]) -> Vec<DeclaredField> {
    let body = class.child_by_field_name(py::FIELD_BODY);
    let statements = body.map(children).unwrap_or_default();
    let mut fields = Fields::default();
    for assignment in statements.iter().filter_map(|child| assigned(*child)) {
        fields.of_the_class(assignment, source);
    }
    for method in statements.into_iter().filter_map(method_of) {
        fields.of_an_instance(method, source);
    }
    fields.declared
}

// ---------------------------------------------------------- enum members

/// `is_python_enum`, by the names pass 2 gives a class's bases.
pub fn is_enum(bases: &[Deferred]) -> bool {
    let mut names = bases.iter().map(|base| base.parent.as_str());
    names.any(|name| ENUM_BASES.contains(&name))
}

/// The targets of an assignment and of each one it assigns (`a = b = 1`), in
/// order, None for one the parser lost, and the value they all take.
fn chained(assignment: Node<'_>) -> (Vec<Option<Node<'_>>>, Option<Node<'_>>) {
    let mut targets = Vec::new();
    let mut value = Some(assignment);
    while let Some(next) = value.filter(|value| value.kind() == py::ASSIGNMENT) {
        targets.push(next.child_by_field_name(py::FIELD_LEFT));
        value = next.child_by_field_name(py::FIELD_RIGHT);
    }
    (targets, value)
}

/// `_py_member_targets`: each name an assignment binds, with the value it
/// takes, None where that is not known; none for one without a value.
fn members_of(assignment: Node<'_>) -> Vec<(Node<'_>, Option<Node<'_>>)> {
    let (targets, value) = chained(assignment);
    let Some(value) = value else {
        return Vec::new();
    };
    let mut members = Vec::new();
    for target in targets.into_iter().flatten() {
        if target.kind() == py::IDENTIFIER {
            members.push((target, Some(value)));
        } else if MEMBER_LISTS.contains(&target.kind()) {
            let names = named_children(target);
            let values = SEQUENCES
                .contains(&value.kind())
                .then(|| named_children(value))
                .filter(|values| values.len() == names.len());
            let names = names.into_iter().enumerate();
            members.extend(
                names
                    .filter(|(_, name)| name.kind() == py::IDENTIFIER)
                    .map(|(at, name)| (name, values.as_ref().map(|values| values[at]))),
            );
        }
    }
    members
}

/// `_py_string_text`.
fn string_text(string: Node<'_>, source: &[u8]) -> String {
    let contents = named_children(string).into_iter();
    contents
        .filter(|child| child.kind() == py::STRING_CONTENT)
        .map(|content| text(content, source))
        .collect()
}

/// `_py_ignored_names`: what an enum's `_ignore_` lists.
fn ignored(assignments: &[Node<'_>], source: &[u8]) -> HashSet<String> {
    let listed = assignments.iter().find(|assignment| {
        let left = assignment.child_by_field_name(py::FIELD_LEFT);
        left.is_some_and(|left| text(left, source) == IGNORE)
    });
    let Some(value) = listed.and_then(|listed| listed.child_by_field_name(py::FIELD_RIGHT)) else {
        return HashSet::new();
    };
    if value.kind() == py::STRING {
        let names = string_text(value, source).replace(',', " ");
        return split(&names).map(str::to_owned).collect();
    }
    let strings = named_children(value).into_iter();
    strings
        .filter(|child| child.kind() == py::STRING)
        .map(|string| string_text(string, source))
        .collect()
}

/// `_py_is_member_name`: not a dunder, a private name or one kept for the
/// enum's own machinery, as `_order_` is.
fn is_member_name(name: &str) -> bool {
    if name.starts_with(DUNDER) {
        return false;
    }
    let inside = name.strip_prefix(UNDERSCORE);
    let kept = inside.and_then(|inside| inside.strip_suffix(UNDERSCORE));
    !kept.is_some_and(|kept| !kept.is_empty() && !kept.ends_with(UNDERSCORE))
}

/// `_py_is_non_member_value`: whether `value` stays a plain attribute, as a
/// function and what its decorator makes do.
fn is_no_member(value: Node<'_>, source: &[u8], imports: &HashMap<&str, &str>) -> bool {
    if value.kind() == py::LAMBDA {
        return true;
    }
    let callee = (value.kind() == py::CALL)
        .then(|| value.child_by_field_name(py::FIELD_FUNCTION))
        .flatten();
    let Some(name) = written(callee, source) else {
        return false;
    };
    let (head, rest) = name.split_at(name.find(DOT).unwrap_or(name.len()));
    let named = match imports.get(head) {
        Some(target) => format!("{target}{rest}"),
        None if rest.is_empty() => format!("{BUILTINS}{DOT}{name}"),
        None => name,
    };
    NON_MEMBER_CALLEES.contains(&named.as_str())
}

/// `_python_members`: the members the body of `class` declares if it is an
/// enum, `imports` what its module binds.
pub fn declared_members(
    class: Node<'_>,
    source: &[u8],
    imports: &HashMap<&str, &str>,
) -> Vec<DeclaredVariant> {
    let body = class.child_by_field_name(py::FIELD_BODY);
    let statements = body.map(named_children).unwrap_or_default().into_iter();
    let assignments: Vec<Node<'_>> = statements
        .filter(|statement| statement.kind() == py::EXPRESSION_STATEMENT)
        .filter_map(|statement| statement.named_child(0))
        .filter(|child| child.kind() == py::ASSIGNMENT)
        .collect();
    let ignored = ignored(&assignments, source);
    let mut seen = HashSet::new();
    let mut declared = Vec::new();
    for (node, value) in assignments.into_iter().flat_map(members_of) {
        let Some(name) = written(Some(node), source) else {
            continue;
        };
        if seen.contains(&name)
            || ignored.contains(&name)
            || !is_member_name(&name)
            || value.is_some_and(|value| is_no_member(value, source, imports))
        {
            continue;
        }
        seen.insert(name.clone());
        let (line, column) = place(node);
        declared.push(DeclaredVariant {
            name,
            line,
            column,
            value: value.map(|value| text(value, source)),
            docstring: None,
        });
    }
    declared
}

// ------------------------------------------------------------- constants

/// What an annotation that is `Final`, `Final[...]` or either behind a
/// module's name wraps, None for nothing; None for any other annotation
/// (`_final_match`).
fn of_final<'a>(annotation: &'a str, interpreter: &dyn Interpreter) -> Option<Option<&'a str>> {
    let ends = |held: char| is_space(held) || held == '[' || held == ']';
    let (name, rest) = annotation.split_at(annotation.find(ends).unwrap_or(annotation.len()));
    let module = name.strip_suffix(FINAL)?;
    let is_name = |part: &str| {
        let mut held = part.chars();
        if !part.is_ascii() {
            return interpreter.holds(Test::Identifier, part);
        }
        held.next()
            .is_some_and(|first| first.is_ascii_alphabetic() || first == UNDERSCORE)
            && held.all(|next| next.is_ascii_alphanumeric() || next == UNDERSCORE)
    };
    if !module.is_empty() && !module.strip_suffix(DOT)?.split(DOT).all(is_name) {
        return None;
    }
    // A pattern's `$` ends before a last newline too.
    let rest = rest.strip_suffix('\n').unwrap_or(rest);
    if rest.is_empty() {
        return Some(None);
    }
    let bracketed = rest.trim_start_matches(is_space).strip_prefix('[')?;
    bracketed.strip_suffix(']').map(Some)
}

/// `_UPPER_CASE`: a name in capitals, as `MAX_SIZE` and `X` are.
fn is_upper(name: &str) -> bool {
    name.starts_with(|first: char| first.is_ascii_uppercase())
        && name
            .chars()
            .all(|held| held.is_ascii_uppercase() || held.is_ascii_digit() || held == UNDERSCORE)
}

/// `_DUNDER`.
fn is_dunder(name: &str) -> bool {
    name.strip_prefix(DUNDER)
        .is_some_and(|rest| rest.ends_with(DUNDER))
}

/// `python_declared_constants`: what the module's own statements declare, in
/// order. A value of more than `limit` characters is left out rather than cut.
pub fn declared_constants(
    root: Node<'_>,
    source: &[u8],
    limit: usize,
    interpreter: &dyn Interpreter,
) -> Vec<DeclaredConstant> {
    let mut declared = Vec::new();
    for assignment in children(root).into_iter().filter_map(assigned) {
        let (targets, value) = chained(assignment);
        let Some(targets) = targets.into_iter().collect::<Option<Vec<_>>>() else {
            continue;
        };
        let value = Some(stripped(value, source))
            .filter(|value| !value.is_empty() && value.chars().count() <= limit);
        let annotation = written(assignment.child_by_field_name(py::FIELD_TYPE), source);
        let wrapped = annotation
            .as_deref()
            .and_then(|annotation| of_final(annotation, interpreter));
        let type_name = match wrapped {
            Some(wrapped) => wrapped
                .map(|inner| strip(inner).to_owned())
                .filter(|inner| !inner.is_empty()),
            None => annotation.clone(),
        };
        for target in targets {
            let name = (target.kind() == py::IDENTIFIER)
                .then(|| written(Some(target), source))
                .flatten()
                .filter(|name| !is_dunder(name) && (wrapped.is_some() || is_upper(name)));
            let Some(name) = name else {
                continue;
            };
            let (line, column) = place(target);
            declared.push(DeclaredConstant {
                name,
                line,
                column,
                type_name: type_name.clone(),
                value: value.clone(),
                docstring: None,
            });
        }
    }
    declared
}
