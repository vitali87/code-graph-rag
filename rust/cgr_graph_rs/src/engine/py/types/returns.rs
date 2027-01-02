//! What a function or a method gives its caller: by its return annotation,
//! else by what its `return` statements hand over
//! (`_analyze_method_return_statements` in
//! `codebase_rag/parsers/py/ast_analyzer.py`).

use super::annotations::{
    annotation_text, argument_of, is_dotted_name, is_identifier, split_top_level, unquoted, COMMA,
    UNION,
};
use super::answers::Answered;
use super::infer::{Infer, Work};
use super::lookups::{class_of, parted};
use super::syntax_node::Syn;
use super::walks::{own_typevar_bound, returns_for};
use crate::engine::ignore::python_str::strip;
use crate::engine::py::extract::may_hold_statements;
use crate::engine::py::syntax as py;
use crate::engine::py::Interpreter;
use crate::trees::Preorder;

const DOT: char = '.';
const NONE: &str = "None";
const ELLIPSIS: &str = "...";
const TYPING: &str = "typing.";
const OPTIONAL: &str = "Optional";
pub const SELF: &str = "self";
/// What an attribute of the instance is written with (`cs.PY_SELF_PREFIX`).
pub const SELF_PREFIX: &str = "self.";
pub const CLS: &str = "cls";
/// `cs.PY_RECEIVER_ANNOTATIONS`.
const RECEIVERS: [&str; 3] = ["Self", "typing.Self", "typing_extensions.Self"];
/// The containers whose elements a loop takes
/// (`cs.PY_GENERIC_CONTAINER_PATTERN`), each with how many arguments it may
/// have (`cs.PY_GENERATOR_ARG_LIMITS`).
const CONTAINERS: [(&str, usize); 20] = [
    ("list", 1),
    ("List", 1),
    ("set", 1),
    ("Set", 1),
    ("frozenset", 1),
    ("FrozenSet", 1),
    ("tuple", 1),
    ("Tuple", 1),
    ("deque", 1),
    ("Deque", 1),
    ("Sequence", 1),
    ("MutableSequence", 1),
    ("Collection", 1),
    ("Iterable", 1),
    ("Iterator", 1),
    ("AbstractSet", 1),
    ("MutableSet", 1),
    ("Generator", 3),
    ("AsyncGenerator", 2),
    ("AsyncIterator", 1),
];
const ASYNC_ITERABLE: (&str, usize) = ("AsyncIterable", 1);
/// `cs.PY_TUPLE_CONTAINERS`.
const TUPLES: [&str; 2] = ["tuple", "Tuple"];

/// The container every other is written down as (`cs.TYPE_INFERENCE_LIST`).
pub const LIST: &str = "list";

/// `list[T]`, for whatever holds elements of one type.
pub fn list_of(element: &str) -> String {
    format!("{LIST}[{element}]")
}

/// A container's own name, and how many arguments it may have.
pub fn container_name(name: &str) -> Option<(&'static str, usize)> {
    let mut names = CONTAINERS.iter().chain([&ASYNC_ITERABLE]);
    names.find(|(known, _)| *known == name).copied()
}

/// Whether a name starts with a capital (`name[0].isupper()`).
pub fn is_capitalised(name: &str) -> bool {
    name.chars().next().is_some_and(char::is_uppercase)
}

/// What a container's text holds: its name and its arguments
/// (`cs.PY_GENERIC_CONTAINER_PATTERN`).
fn container(text: &str) -> Option<(&'static str, usize, &str)> {
    let text = text.strip_prefix(TYPING).unwrap_or(text);
    let mut names = CONTAINERS.iter().chain([&ASYNC_ITERABLE]);
    names.find_map(|(name, limit)| Some((*name, *limit, argument_of(text, name)?)))
}

/// `T` of `Optional[T]` (`cs.PY_OPTIONAL_PATTERN`).
fn optional(text: &str) -> Option<&str> {
    argument_of(text.strip_prefix(TYPING).unwrap_or(text), OPTIONAL)
}

/// `_homogeneous_element`: the one type every element of a container has.
pub fn homogeneous_element<'t>(name: &str, limit: usize, inner: &'t str) -> Option<&'t str> {
    let parts: Vec<&str> = inner.split(COMMA).map(strip).collect();
    let fits = if TUPLES.contains(&name) {
        parts.len() == 1 || parts.len() == 2 && parts[1] == ELLIPSIS
    } else {
        parts.len() <= limit
    };
    fits.then(|| parts[0])
}

/// The one member of a union that is not `None`.
fn only_member<'t>(parts: impl IntoIterator<Item = &'t str>) -> Option<&'t str> {
    let parts = parts.into_iter().map(strip);
    let mut members = parts.filter(|member| !member.is_empty() && *member != NONE);
    let only = members.next()?;
    members.next().is_none().then_some(only)
}

/// `_is_coroutine_function`: an `async def` that never yields, a call to
/// which gives a coroutine.
pub fn is_coroutine(definition: Syn<'_>) -> bool {
    if !definition
        .children()
        .iter()
        .any(|child| child.is(py::ASYNC))
    {
        return false;
    }
    let mut nodes = Preorder::new(definition.node);
    nodes.next();
    while let Some(node) = nodes.next() {
        match node.kind() {
            py::YIELD => return false,
            py::FUNCTION_DEFINITION | py::LAMBDA | py::CLASS_DEFINITION => nodes.skip_children(),
            _ => {}
        }
    }
    true
}

/// `_find_return_statements`: each `return` under a definition, its nested
/// ones' too, in source order.
pub fn return_statements(definition: Syn<'_>) -> Vec<Syn<'_>> {
    let mut found = Vec::new();
    let mut nodes = Preorder::new(definition.node);
    while let Some(node) = nodes.next() {
        if node.kind() == py::RETURN_STATEMENT {
            found.push(definition.file.at(node));
        }
        if !may_hold_statements(node) {
            nodes.skip_children();
        }
    }
    found
}

/// One place of a tuple: the type there, "" for none, and whether every other
/// place has it too (`tuple[T, ...]`).
pub type Element = (String, bool);

impl<'f> Infer<'f> {
    fn interpreter(&self) -> &'f dyn Interpreter {
        self.view.interpreter
    }

    /// `_get_function_return_type_from_ast`: `definition` is given for one of
    /// several of a name, which its qualified name does not find.
    pub fn function_return(
        &self,
        qualified_name: &str,
        definition: Option<Syn<'f>>,
    ) -> Answered<Option<String>> {
        self.type_of(Work::Function {
            qualified_name: qualified_name.to_owned(),
            definition,
        })
    }

    /// `_read_function_return_type`.
    pub(super) fn read_function_return(
        &self,
        function_qn: &str,
        definition: Option<Syn<'f>>,
    ) -> Answered<Option<String>> {
        let module_qn = function_qn
            .rsplit_once(DOT)
            .map_or(function_qn, |(module_qn, _)| module_qn);
        let definition = definition.or_else(|| self.function_node(function_qn));
        let Some(definition) = definition.filter(|definition| !is_coroutine(*definition)) else {
            return Ok(None);
        };
        let found = self.returned(definition, function_qn, module_qn)?;
        // A bare class name is the one the factory's own module sees.
        Ok(found.map(|found| self.named_in(found, module_qn)))
    }

    /// `found`, a bare name of a class by the one it is in the module.
    fn named_in(&self, found: String, module_qn: &str) -> String {
        if found.is_empty() || found.contains(DOT) {
            return found;
        }
        let named = self.view.class_named(&found, module_qn);
        named.filter(|named| !named.is_empty()).unwrap_or(found)
    }

    /// `_get_method_return_type_from_ast`.
    pub fn method_return(&self, method_qn: &str) -> Answered<Option<String>> {
        self.type_of(Work::Method(method_qn.to_owned()))
    }

    /// `_read_method_return_type`.
    pub(super) fn read_method_return(&self, method_qn: &str) -> Answered<Option<String>> {
        // `rsplit(".", 2)[0]`, and `split(".")[:-2]` of a name this long.
        let class_qn = parted(method_qn).0;
        let found = match self.method_node(method_qn) {
            Some(method) if is_coroutine(method) => None,
            Some(method) => self.returned(method, method_qn, parted(class_qn).0)?,
            None => self.inherited_return(method_qn)?,
        };
        let module_qn = match class_qn.rsplit_once(DOT) {
            Some((module_qn, _)) => module_qn,
            None if class_qn.is_empty() => method_qn,
            None => class_qn,
        };
        Ok(found.map(|found| self.named_in(found, module_qn)))
    }

    /// `_analyze_method_return_statements`.
    pub fn returned(
        &self,
        definition: Syn<'f>,
        qualified_name: &str,
        module_qn: &str,
    ) -> Answered<Option<String>> {
        let annotated = self.annotated_return(definition, qualified_name, module_qn);
        if annotated.is_some() {
            return Ok(annotated);
        }
        for statement in return_statements(definition) {
            // A nested helper's `return A()` comes first and would type the
            // outer call as `A`.
            if !returns_for(statement, definition) {
                continue;
            }
            let children = statement.children().into_iter();
            let mut values = children.filter(|child| !child.is(py::RETURN));
            let Some(value) = values.next() else {
                continue;
            };
            let found = self.returned_by(value, qualified_name, module_qn)?;
            if found.is_some() {
                return Ok(found);
            }
        }
        Ok(None)
    }

    /// `_returns_receiver`: whether every return in the method itself is the
    /// receiver, or for a factory a call of it.
    pub fn returns_receiver(&self, method: Syn<'f>, name: &str, is_factory: bool) -> bool {
        let own = return_statements(method).into_iter();
        let mut own = own
            .filter(|statement| returns_for(*statement, method))
            .peekable();
        own.peek().is_some()
            && own.all(|statement| {
                let value = statement.only();
                let is_called = |value: &Syn<'f>| is_factory && value.is(py::CALL);
                let value = match value {
                    Some(call) if is_called(&call) => call.field(py::FIELD_FUNCTION),
                    value => value,
                };
                value.is_some_and(|value| value.is(py::IDENTIFIER) && value.spells(name))
            })
    }

    /// `_annotated_return_type`.
    pub fn annotated_return(
        &self,
        definition: Syn<'f>,
        qualified_name: &str,
        module_qn: &str,
    ) -> Option<String> {
        let annotation = definition.field(py::FIELD_RETURN_TYPE)?;
        let text = annotation_text(annotation).unwrap_or_default();
        if is_identifier(&text, self.interpreter()) && definition.is(py::FUNCTION_DEFINITION) {
            if let Some(bound) = own_typevar_bound(definition, &text) {
                return Some(format!("{module_qn}{DOT}{bound}"));
            }
        }
        self.annotated(&text, qualified_name)
    }

    /// `_annotation_type_from_text`: the type an annotation names: a class,
    /// `Self`'s of the method `owner_qn`, or `list[T]` for a container of one
    /// type.
    pub fn annotated(&self, text: &str, owner_qn: &str) -> Option<String> {
        let text = unquoted(strip(text));
        let mut candidate = only_member(text.split(UNION))?;
        if let Some(inner) = optional(candidate) {
            candidate = unquoted(strip(inner));
        }
        let Some((name, limit, inner)) = container(candidate) else {
            return self.trusted_name(candidate, owner_qn);
        };
        let element = unquoted(homogeneous_element(name, limit, inner)?);
        let element = self.trusted_name(element, owner_qn);
        element.map(|element| list_of(&element))
    }

    /// `_trusted_annotation_name`: a plain or dotted name as it is written;
    /// None for anything else.
    fn trusted_name(&self, candidate: &str, owner_qn: &str) -> Option<String> {
        if !is_dotted_name(candidate, self.interpreter()) {
            return None;
        }
        if RECEIVERS.contains(&candidate) {
            // The enclosing class, whole, so that receivers in other modules
            // resolve; a free function has none.
            return class_of(owner_qn).map(str::to_owned);
        }
        Some(candidate.to_owned())
    }

    /// `_tuple_elements_from_text`: the positions of a `tuple[...]`; none for
    /// anything else, a union of two tuples among them.
    pub fn tuple_elements(&self, text: &str, owner_qn: &str) -> Vec<Element> {
        let text = unquoted(strip(text));
        let Some(mut candidate) = only_member(split_top_level(text, UNION)) else {
            return Vec::new();
        };
        if let Some(inner) = optional(candidate) {
            candidate = strip(inner);
        }
        let Some((_, _, inner)) = container(candidate).filter(|(name, ..)| TUPLES.contains(name))
        else {
            return Vec::new();
        };
        // `int` and `list[str]` keep their text, as a typed parameter's do.
        let element = |part: &str| {
            let part = unquoted(strip(part));
            let named = self.trusted_name(part, owner_qn);
            named.unwrap_or_else(|| part.to_owned())
        };
        match split_top_level(inner, COMMA)[..] {
            [only, ELLIPSIS] => vec![(element(only), true)],
            ref parts => parts.iter().map(|part| (element(part), false)).collect(),
        }
    }

    /// `_analyze_return_expression`.
    pub fn returned_by(
        &self,
        value: Syn<'f>,
        qualified_name: &str,
        module_qn: &str,
    ) -> Answered<Option<String>> {
        match value.kind() {
            py::CALL => self.returned_call(value, qualified_name, module_qn),
            py::IDENTIFIER => self.returned_name(value, qualified_name, module_qn),
            py::ATTRIBUTE => Ok(value
                .field(py::FIELD_OBJECT)
                .filter(|object| object.is(py::IDENTIFIER))
                .filter(|object| object.spells(SELF) || object.spells(CLS))
                .and_then(|_| own_class_name(qualified_name))),
            _ => Ok(None),
        }
    }

    /// `_analyze_call_return`.
    fn returned_call(
        &self,
        call: Syn<'f>,
        qualified_name: &str,
        module_qn: &str,
    ) -> Answered<Option<String>> {
        let Some(callee) = call.field(py::FIELD_FUNCTION) else {
            return Ok(None);
        };
        let text = callee.text();
        if text.is_empty() {
            return Ok(None);
        }
        if callee.is(py::ATTRIBUTE) {
            return self.method_call_type(&text, module_qn, None, Some(call));
        }
        if !callee.is(py::IDENTIFIER) {
            return Ok(None);
        }
        // `_resolve_call_class_name`.
        if text == CLS {
            if let Some(class) = class_of(qualified_name) {
                return Ok(Some(class.to_owned()));
            }
        } else if is_capitalised(&text) {
            return Ok(Some(text.into_owned()));
        }
        // A factory that calls a factory: what the inner one returns.
        self.free_function_type(&text, module_qn)
    }

    /// `_analyze_identifier_return`.
    fn returned_name(
        &self,
        name: Syn<'f>,
        qualified_name: &str,
        module_qn: &str,
    ) -> Answered<Option<String>> {
        if name.spells(SELF) || name.spells(CLS) {
            return Ok(own_class_name(qualified_name));
        }
        let Some(definition) = self.callable_node(qualified_name) else {
            return Ok(None);
        };
        // The enclosing class, so that `w = self.parse(); return w` types what
        // is returned as it types the body.
        let owner = qualified_name
            .rsplit_once(DOT)
            .map_or(qualified_name, |(owner, _)| owner);
        let class = self.view.is_class(owner).then_some(owner);
        let types = self.variable_types(definition, module_qn, class)?;
        Ok(types.get(name.text().as_ref()).cloned())
    }
}

/// The second last part of a qualified name: a method's class as it is
/// written.
fn own_class_name(qualified_name: &str) -> Option<String> {
    let (owner, _) = qualified_name.rsplit_once(DOT)?;
    Some(parted(owner).1.to_owned())
}
