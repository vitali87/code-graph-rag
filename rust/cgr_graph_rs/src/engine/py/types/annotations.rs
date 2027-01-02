//! How an annotation's text is read (`codebase_rag/parsers/py/utils.py`,
//! `codebase_rag/parsers/py/forward_refs.py`): `T` out of `Optional[T]`, the
//! names a string quotes, what a factory type makes.

use super::syntax_node::Syn;
use crate::engine::ignore::python_str::strip;
use crate::engine::py::literal::string_value;
use crate::engine::py::syntax as py;
use crate::engine::py::{python_parser, Interpreter, Test};

const DOT: char = '.';
pub const COMMA: char = ',';
/// `cs.PY_UNION_SEPARATOR`.
pub const UNION: char = '|';
const NONE: &str = "None";
/// Before the names `typing` has, where its own name is spelled.
const TYPING: &str = "typing.";
/// `cs.PY_ANNOTATED_NAMES`.
const ANNOTATED_NAMES: [&str; 3] = [
    "Annotated",
    "typing.Annotated",
    "typing_extensions.Annotated",
];
/// The names whose brackets hold something else than types
/// (`cs.PY_LITERAL_TYPE`, `cs.PY_ANNOTATED_TYPE`).
const LITERAL: &str = "Literal";
const ANNOTATED: &str = "Annotated";
const STRINGS: [&str; 2] = [py::STRING, py::CONCATENATED_STRING];
/// Statements that are no expression by themselves
/// (`cs.PY_NO_EXPRESSION_TYPES`).
const NO_EXPRESSIONS: [&str; 5] = [
    py::ASSIGNMENT,
    py::AUGMENTED_ASSIGNMENT,
    py::LIST_SPLAT,
    py::NAMED_EXPRESSION,
    py::YIELD,
];
/// The types that are classes, by where an import can take them from
/// (`cs.PY_CLASS_OBJECT_QNS`).
const CLASS_OBJECTS: [&str; 5] = [
    "Type",
    "builtins.type",
    "type",
    "typing.Type",
    "typing_extensions.Type",
];
/// `cs.PY_CALLABLE_QNS`.
const CALLABLES: [&str; 4] = [
    "Callable",
    "collections.abc.Callable",
    "typing.Callable",
    "typing_extensions.Callable",
];
/// The modules a bare `Type` or `Callable` must be star-imported from
/// (`cs.PY_FACTORY_STAR_MODULES`).
const STAR_MODULES: [(&str, &[&str]); 2] = [
    ("Type", &["typing", "typing_extensions"]),
    (
        "Callable",
        &["collections.abc", "typing", "typing_extensions"],
    ),
];
const STAR: char = '*';

/// `text.strip("\"'")`.
pub fn unquoted(text: &str) -> &str {
    text.trim_matches(['"', '\''])
}

/// `str.isidentifier`.
pub fn is_identifier(text: &str, interpreter: &dyn Interpreter) -> bool {
    if !text.is_ascii() {
        return interpreter.holds(Test::Identifier, text);
    }
    let mut bytes = text.bytes();
    let is_start = |byte: u8| byte.is_ascii_alphabetic() || byte == b'_';
    bytes.next().is_some_and(is_start) && bytes.all(|byte| is_start(byte) || byte.is_ascii_digit())
}

/// Whether `\\w` matches `character`.
pub fn is_word(character: char, interpreter: &dyn Interpreter) -> bool {
    match character {
        '_' => true,
        character if character.is_ascii() => character.is_ascii_alphanumeric(),
        character => interpreter.is_word(character),
    }
}

/// Whether each dotted part of `text` is a name.
pub fn is_dotted_name(text: &str, interpreter: &dyn Interpreter) -> bool {
    text.split(DOT).all(|part| is_identifier(part, interpreter))
}

/// `split_top_level`: `A, dict[str, B], C` on the separators outside any
/// brackets.
pub fn split_top_level(inner: &str, separator: char) -> Vec<&str> {
    let mut parts = Vec::new();
    let (mut depth, mut from) = (0_usize, 0);
    for (at, character) in inner.char_indices() {
        match character {
            '[' | '(' => depth += 1,
            ']' | ')' => depth = depth.saturating_sub(1),
            _ if character == separator && depth == 0 => {
                parts.push(strip(&inner[from..at]));
                from = at + character.len_utf8();
            }
            _ => {}
        }
    }
    let tail = strip(&inner[from..]);
    if !tail.is_empty() {
        parts.push(tail);
    }
    parts
}

/// What `^name\[(?P<inner>.+)\]$` finds in `text` for the `name` it starts
/// with: everything up to its last bracket, on one line.
pub fn argument_of<'t>(text: &'t str, name: &str) -> Option<&'t str> {
    let inner = text.strip_prefix(name)?.strip_prefix('[')?;
    let inner = inner.strip_suffix(']')?;
    (!inner.is_empty() && !inner.contains('\n')).then_some(inner)
}

/// `reduce_optional_annotation`: `T` for an annotation that says "a T or
/// None", quoted or not. Anything else keeps its text.
pub fn reduce_optional(text: &str) -> &str {
    let mut current = strip(text);
    loop {
        let reduced = reduce_optional_once(current);
        if reduced == current {
            return current;
        }
        current = reduced;
    }
}

fn reduce_optional_once(text: &str) -> &str {
    let text = strip(unquoted(strip(text)));
    let mut members = split_top_level(text, UNION);
    if members.len() == 1 {
        let bare = text.strip_prefix(TYPING).unwrap_or(text);
        if let Some(inner) = argument_of(bare, "Optional") {
            return inner;
        }
        let Some(inner) = argument_of(bare, "Union") else {
            return text;
        };
        members = split_top_level(inner, COMMA);
    }
    let mut others = members
        .into_iter()
        .filter(|member| !member.is_empty() && *member != NONE);
    match (others.next(), others.next()) {
        (Some(only), None) => only,
        _ => text,
    }
}

/// `_type_expression`: a `type` node wraps the one expression it spells.
fn type_expression(node: Syn<'_>) -> Syn<'_> {
    let inner = node.is(py::TYPE).then(|| node.only()).flatten();
    inner.unwrap_or(node)
}

/// `annotated_arguments`: the type and the metadata of an `Annotated[...]`.
/// A bare head parses as a `generic_type`, a dotted one as a `subscript`.
pub fn annotated_arguments(node: Syn<'_>) -> Vec<Syn<'_>> {
    let node = type_expression(node);
    let (head, arguments) = match node.kind() {
        py::GENERIC_TYPE => {
            let children = node.named();
            let parameters = children.iter().find(|child| child.is(py::TYPE_PARAMETER));
            let arguments = parameters.map_or_else(Vec::new, |found| found.named());
            (children.first().copied(), arguments)
        }
        py::SUBSCRIPT => (
            node.field(py::FIELD_VALUE),
            node.fields(py::FIELD_SUBSCRIPT),
        ),
        _ => return Vec::new(),
    };
    let is_annotated = |head: Syn<'_>| ANNOTATED_NAMES.contains(&head.text().as_ref());
    if head.is_some_and(is_annotated) {
        arguments
    } else {
        Vec::new()
    }
}

/// `annotation_text`: an annotation's text, read through any `Annotated[T,
/// ...]` to `T`, a quoted `T` there without its quotes.
pub fn annotation_text(annotation: Syn<'_>) -> Option<String> {
    let mut subject = annotation;
    while let Some(first) = annotated_arguments(subject).first() {
        subject = *first;
    }
    if subject == annotation {
        return Some(subject.text().into_owned());
    }
    subject = type_expression(subject);
    if subject.is(py::STRING) {
        let parts = subject.named().into_iter();
        let mut parts = parts.filter(|part| part.is(py::STRING_CONTENT));
        return Some(parts.next()?.text().into_owned());
    }
    Some(subject.text().into_owned())
}

/// `factory_result`: the named result of a class (`type[T]`) or, unless
/// `class_only`, of a callable (`Callable[..., T]`), by the module's `imports`
/// and what it defines itself; None for a union or a container.
pub fn factory_result(
    annotation: &str,
    imports: &[(String, String)],
    class_only: bool,
    interpreter: &dyn Interpreter,
    is_defined: impl FnOnce(&str) -> bool,
) -> Option<String> {
    let (wrapper, arguments) = annotation.split_once('[')?;
    let arguments = arguments.strip_suffix(']')?;
    let wrapper = strip(wrapper);
    let (head, tail) = wrapper.split_at(wrapper.find(DOT).unwrap_or(wrapper.len()));
    if is_defined(head) {
        return None;
    }
    let target = imports.iter().find(|(name, _)| name == head);
    let target = target.map_or(head, |(_, target)| target.as_str());
    let qualified = format!("{target}{tail}");
    // A bare `Type` or `Callable` needs a star import that has it: a wrapper
    // of the module's own does not say what its instances return.
    let starred = STAR_MODULES.iter().find(|(name, _)| *name == qualified);
    if let Some((_, modules)) = starred {
        let mut stars = imports.iter().filter(|(name, _)| name.starts_with(STAR));
        if !stars.any(|(_, module)| modules.contains(&module.as_str())) {
            return None;
        }
    }
    let result = if CLASS_OBJECTS.contains(&qualified.as_str()) {
        strip(arguments)
    } else if !class_only && CALLABLES.contains(&qualified.as_str()) {
        match split_top_level(arguments, COMMA)[..] {
            [_, result] => result,
            _ => return None,
        }
    } else {
        return None;
    };
    let result = unquoted(result);
    is_dotted_name(result, interpreter).then(|| result.to_owned())
}

/// `unquote_forward_refs`: the annotation with each forward reference read as
/// the name it quotes, all around it as it is written.
pub fn unquote_forward_refs(annotation: String, interpreter: &dyn Interpreter) -> String {
    if !annotation.contains(['"', '\'']) {
        return annotation;
    }
    spelled(&annotation, interpreter).unwrap_or(annotation)
}

/// The expression `text` spells, its forward references read as well: one may
/// itself quote one, as `"Optional['Node']"` does.
fn spelled(text: &str, interpreter: &dyn Interpreter) -> Option<String> {
    let source = strip(text);
    let tree = python_parser()?.parse(source, None)?;
    let root = tree.root_node();
    if root.has_error() {
        return None;
    }
    let mut cursor = root.walk();
    let statements = root.named_children(&mut cursor);
    let mut statements = statements.filter(|child| child.kind() != py::COMMENT);
    let expression = statements.next()?;
    if statements.next().is_some() || expression.kind() != py::EXPRESSION_STATEMENT {
        return None;
    }
    let mut cursor = expression.walk();
    let mut parts = expression.children(&mut cursor);
    if parts.any(|child| NO_EXPRESSIONS.contains(&child.kind())) {
        return None;
    }
    let mut read = String::with_capacity(source.len());
    let mut from = expression.start_byte();
    let mut pending = vec![expression];
    while let Some(node) = pending.pop() {
        if !STRINGS.contains(&node.kind()) {
            pending.extend(types_within(node, source).into_iter().rev());
            continue;
        }
        let value = string_value(&source[node.byte_range()], interpreter);
        // `"a node"`: a string that spells no type stays a string.
        if let Some(quoted) = value.and_then(|value| spelled(&value, interpreter)) {
            read.push_str(&source[from..node.start_byte()]);
            read.push_str(&quoted);
            from = node.end_byte();
        }
    }
    read.push_str(&source[from..expression.end_byte()]);
    Some(read)
}

/// The parts of `node` a forward reference can stand in, in order: none of
/// `Literal["a"]`'s, which holds values, and the first of `Annotated[T, ..]`.
fn types_within<'t>(node: tree_sitter::Node<'t>, source: &str) -> Vec<tree_sitter::Node<'t>> {
    let mut cursor = node.walk();
    if node.kind() == py::SUBSCRIPT {
        let head = node.child_by_field_name(py::FIELD_VALUE);
        let name = head.and_then(|head| match head.kind() {
            py::ATTRIBUTE => head.child_by_field_name(py::FIELD_ATTRIBUTE),
            _ => Some(head),
        });
        match name.map(|name| &source[name.byte_range()]) {
            Some(LITERAL) => return Vec::new(),
            Some(ANNOTATED) => {
                let types = node.children_by_field_name(py::FIELD_SUBSCRIPT, &mut cursor);
                return types.take(1).collect();
            }
            _ => {}
        }
    }
    node.children(&mut cursor).collect()
}
