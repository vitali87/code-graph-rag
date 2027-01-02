//! Types as they are written, and the class that a method of a generic's
//! instance hands back: `box.get()` of a `Box<Widget>` is a `Widget`, and so
//! is that of a `Box[Widget]` (`generic_receivers.py`, `receiver_scopes.py`).
//! A class's type parameters are given their arguments at the receiver, never
//! at its declaration. These are the rules every language has in common: each
//! reads its own trees (`Reader`).

use std::collections::{HashMap, HashSet};
use std::sync::Arc;

use super::ignore::python_str::{is_space, strip};
use super::merge::registry::last_part;

const DOT: char = '.';
const BORROW: char = '&';
const BORROWED_FOR: char = '\'';
const MUTABLY: &str = "mut";
const COMMA: char = ',';
const EQUALS: char = '=';
const SEMICOLON: char = ';';
const ARROW: &str = "->";
/// The bases that only name a class's type parameters. They are Python's,
/// read in every language.
const PROTOCOL: &str = "Protocol";
const GENERIC: &str = "Generic";

/// A character `\w` reads.
pub fn is_word(character: char) -> bool {
    character == '_' || character.is_alphanumeric()
}

/// The name a text starts with (`receiver_scopes.NAME`).
pub fn leading_name(written: &str) -> Option<&str> {
    written
        .starts_with(|first: char| first == '_' || first.is_ascii_alphabetic())
        .then(|| {
            let end = written.find(|character| !is_word(character));
            &written[..end.unwrap_or(written.len())]
        })
}

pub fn is_name(written: &str) -> bool {
    leading_name(written) == Some(written)
}

/// `type_text`: a type as written, without what introduces it. Rust's
/// borrows are read in every language.
pub fn type_text(written: &str) -> &str {
    let named = written
        .trim_start_matches([':', '*', ' '])
        .trim_matches(['\'', '"']);
    named.strip_prefix(BORROW).map_or(named, |borrowed| {
        let held = borrowed
            .strip_prefix(BORROWED_FOR)
            .and_then(|lifetime| after_word(lifetime, |word| !word.is_empty()))
            .unwrap_or(borrowed);
        after_word(held, |word| word == MUTABLY).unwrap_or(held)
    })
}

/// What follows a leading word and the space after it.
fn after_word(written: &str, is_wanted: impl Fn(&str) -> bool) -> Option<&str> {
    let end = written.find(|character| !is_word(character))?;
    let (word, rest) = written.split_at(end);
    let after = rest.trim_start_matches(is_space);
    (is_wanted(word) && after.len() < rest.len()).then_some(after)
}

/// A generic name and the plain names it is applied to.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Applied {
    pub name: String,
    pub arguments: Vec<String>,
}

/// `receiver_scopes.applied`: the name, the arguments and the text of each
/// `Name<A, B>` and `Name[A, B]` in a text. A nested argument list cannot be
/// matched with the declaration's parameters.
fn applications(written: &str) -> Vec<(&str, &str, &str)> {
    let mut brackets = written
        .char_indices()
        .filter(|(_, character)| matches!(character, '<' | '>' | '[' | ']'));
    let is_named = |character: char| is_word(character) || character == '.';
    let mut found = Vec::new();
    let mut from = 0;
    // Consecutive brackets, those Python's split pairs: the first with the
    // second, the third with the fourth.
    while let (Some((open, opener)), Some((close, closer))) = (brackets.next(), brackets.next()) {
        let before = &written[from..open];
        let start = before
            .char_indices()
            .rev()
            .find(|(_, character)| !is_named(*character))
            .map_or(from, |(at, character)| from + at + character.len_utf8());
        let (name, arguments) = (&written[start..open], &written[open + 1..close]);
        let is_plain =
            |character: char| is_named(character) || character == COMMA || is_space(character);
        if !name.is_empty()
            && !arguments.is_empty()
            && matches!((opener, closer), ('<', '>') | ('[', ']'))
            && arguments.chars().all(is_plain)
        {
            found.push((name, arguments, &written[start..=close]));
        }
        from = close + 1;
    }
    found
}

/// The type a text is, when that is a generic applied to plain names.
pub fn applied(written: &str) -> Option<Applied> {
    let token = type_text(written);
    let (name, arguments, whole) = applications(token).into_iter().next()?;
    let arguments: Vec<String> = arguments
        .split(COMMA)
        .map(|argument| strip(argument).to_owned())
        .collect();
    (whole == token && arguments.iter().all(|argument| !argument.is_empty())).then(|| Applied {
        name: name.to_owned(),
        arguments,
    })
}

/// Every such type in a text.
pub fn all_applied(written: &str) -> Vec<Applied> {
    applications(written)
        .into_iter()
        .filter_map(|(_, _, whole)| applied(whole))
        .collect()
}

/// Something that holds between two bytes.
pub trait Placed {
    fn holds_at(&self, at: usize) -> bool;
}

/// `visible`: the last of them that holds at a byte.
pub fn visible<T: Placed>(held: &[T], at: usize) -> Option<&T> {
    held.iter().rev().find(|one| one.holds_at(at))
}

/// `RECEIVER` in `constants/indexed_receivers.py`: a plain name, or one
/// member of a plain name.
pub fn container_parts(container: &str) -> Option<(Option<&str>, &str)> {
    let is_named = |name: &str| !name.is_empty() && name.chars().all(is_word);
    if is_named(container) {
        return Some((None, container));
    }
    let (holder, name) = container
        .split_once(DOT)
        .or_else(|| container.split_once(ARROW))?;
    let holder = holder.trim_end_matches(is_space);
    let name = name.trim_start_matches(is_space);
    (is_named(holder) && is_named(name)).then_some((Some(holder), name))
}

/// What a class declares of its type parameters: the bases it applies to
/// types, and what each of its methods hands back.
#[derive(Debug, Default)]
pub struct Shape {
    pub parameters: Vec<String>,
    is_protocol: bool,
    bases: Vec<Applied>,
    returns: HashMap<String, String>,
}

/// The classes of a file, by their qualified names below its module.
pub type Shapes = HashMap<String, Shape>;

impl Shape {
    /// Read a base that the class's header applies to types.
    pub fn record_base(&mut self, base: Applied) {
        match last_part(&base.name) {
            leaf @ (GENERIC | PROTOCOL) => {
                self.is_protocol = leaf == PROTOCOL;
                self.parameters = base.arguments;
            }
            _ => self.bases.push(base),
        }
    }

    /// `_record_return`: the method `name` has the type parameters `own` and
    /// hands back what `result` says. Overloads that hand back different
    /// types have no one answer.
    pub fn record_return(&mut self, name: String, result: &str, own: &[String]) {
        if name.is_empty() {
            return;
        }
        let token = type_text(result);
        let token = if own.iter().any(|own| own == token) {
            ""
        } else {
            token
        };
        let known = self.returns.entry(name).or_insert_with(|| token.to_owned());
        if known != token {
            known.clear();
        }
    }
}

/// An instance of a generic.
#[derive(Debug)]
pub struct Instance {
    pub class: String,
    /// The class each of its methods hands back, by the method's name; an
    /// empty name where that is no class of the project.
    results: HashMap<String, String>,
}

/// One value of a caller's name, from `start` to `end`, for certain up to
/// `sure`.
#[derive(Debug)]
pub struct Binding {
    pub start: usize,
    pub end: usize,
    pub sure: usize,
    pub receiver: Option<Instance>,
    pub result: Option<String>,
}

impl Placed for Binding {
    fn holds_at(&self, at: usize) -> bool {
        self.start <= at && at < self.end
    }
}

/// `CallerGenerics`: the names of a caller that hold a generic's instance or
/// what a method of one hands back.
#[derive(Debug, Default)]
pub struct Generics {
    bindings: HashMap<String, Vec<Binding>>,
}

impl Generics {
    pub fn is_empty(&self) -> bool {
        self.bindings.is_empty()
    }

    /// Bind a parameter, which holds an instance from `start` to `end`.
    pub fn bind_parameter(&mut self, name: String, receiver: Instance, start: usize, end: usize) {
        let binding = Binding {
            start,
            end,
            sure: end,
            receiver: Some(receiver),
            result: None,
        };
        self.bindings.insert(name, vec![binding]);
    }

    /// Bind a local: one that holds nothing known counts only where it hides
    /// what its name held before.
    pub fn bind_local(&mut self, name: String, binding: Binding) {
        let is_known = binding.receiver.is_some() || binding.result.is_some();
        if is_known || self.bindings.contains_key(&name) {
            self.bindings.entry(name).or_default().push(binding);
        }
    }

    fn visible(&self, name: &str, at: usize) -> Option<&Binding> {
        visible(self.bindings.get(name)?, at)
    }

    /// `result`: the class an expression at a byte is of; empty where it is
    /// known to be none of the project's.
    pub fn result(&self, expression: &str, at: usize) -> Option<&str> {
        if let Some(bound) = self.visible(expression, at) {
            // Past the branch a write stands in, the name may hold either.
            return bound.result.as_deref().filter(|_| at < bound.sure);
        }
        let (name, method) = method_result(expression)?;
        let results = &self.receiver(name, at)?.results;
        results.get(method).map(String::as_str)
    }

    /// `receiver`: the instance a name holds at a byte for certain.
    pub fn receiver(&self, name: &str, at: usize) -> Option<&Instance> {
        let bound = self.visible(name, at).filter(|bound| at < bound.sure)?;
        bound.receiver.as_ref()
    }
}

/// `_RESULT`: the receiver and the method of `name.method(..)`, for a call
/// whose arguments hold no parentheses.
fn method_result(expression: &str) -> Option<(&str, &str)> {
    let word = |from: &'_ str| {
        from.find(|character| !is_word(character))
            .filter(|end| *end > 0)
    };
    let (name, rest) = expression.split_at(word(expression)?);
    let rest = rest.trim_start_matches(is_space).strip_prefix(DOT)?;
    let rest = rest.trim_start_matches(is_space);
    let (method, rest) = rest.split_at(word(rest)?);
    let arguments = rest
        .trim_start_matches(is_space)
        .strip_prefix('(')?
        .strip_suffix(')')?;
    (!arguments.contains(['(', ')'])).then_some((name, method))
}

/// `_written_value`: what stands after the first `=` of a declaration.
pub fn written_value(declaration: &str) -> &str {
    let value = declaration
        .split_once(EQUALS)
        .map_or("", |(_, value)| strip(value));
    strip(value.strip_suffix(SEMICOLON).unwrap_or(value))
}

/// A file where the types in it are written (`Reader` and `GenericTypes`).
pub trait Reader: Sized {
    /// `GenericTypes._class`: the class of the project that a name means
    /// here, which is no type parameter.
    fn class(&self, name: &str) -> Option<String>;

    /// `GenericTypes._shape`: the file that declares a class, its shapes and
    /// the class's name among them.
    fn shape(&self, owner: &str) -> Option<(Self, Arc<Shapes>, String)>;

    /// The classes `owner` extends.
    fn parents(&self, owner: &str) -> Vec<String>;

    /// `_class`, where the type parameters `hidden` are meant first.
    fn class_but(&self, name: &str, hidden: &HashSet<String>) -> Option<String> {
        (!hidden.contains(name)).then(|| self.class(name)).flatten()
    }

    /// `GenericTypes.receiver`: an instance of the type `spelling`; for a
    /// class that is no generic itself, its methods are those of the one
    /// generic it extends.
    fn instance(&self, spelling: &str, hidden: &HashSet<String>) -> Option<Instance> {
        match applied(spelling) {
            Some(Applied { name, arguments }) => {
                let owner = self.class_but(&name, hidden)?;
                let (_, shapes, below) = self.shape(&owner)?;
                self.specialized(owner, shapes.get(&below)?, &arguments, hidden)
            }
            None if is_name(spelling) => self.of_only_base(self.class_but(spelling, hidden)?),
            None => None,
        }
    }

    /// `_only_base`: the methods of the one generic class `owner` extends,
    /// with the arguments its header gives it.
    fn of_only_base(&self, owner: String) -> Option<Instance> {
        let parents = self.parents(&owner);
        if parents.is_empty() {
            return None;
        }
        let (there, shapes, below) = self.shape(&owner)?;
        let shape = shapes.get(&below)?;
        let [base] = shape.bases.as_slice() else {
            return None;
        };
        let hidden: HashSet<String> = shape.parameters.iter().cloned().collect();
        let parent = there
            .class_but(&base.name, &hidden)
            .filter(|parent| parents.contains(parent))?;
        let (_, above, name) = there.shape(&parent)?;
        there.specialized(owner, above.get(&name)?, &base.arguments, &hidden)
    }

    /// `_specialized`: an instance of `class` whose type parameters are
    /// `arguments`, read in this file.
    fn specialized(
        &self,
        class: String,
        shape: &Shape,
        arguments: &[String],
        hidden: &HashSet<String>,
    ) -> Option<Instance> {
        if shape.parameters.is_empty() || shape.parameters.len() != arguments.len() {
            return None;
        }
        let values: HashMap<&str, String> = shape
            .parameters
            .iter()
            .zip(arguments)
            .map(|(parameter, argument)| {
                let class = self.class_but(argument, hidden).unwrap_or_default();
                (parameter.as_str(), class)
            })
            .collect();
        if shape.is_protocol && values.values().all(String::is_empty) {
            return None;
        }
        let results = shape.returns.iter().filter_map(|(method, result)| {
            Some((method.clone(), values.get(result.as_str())?.clone()))
        });
        let results = results.collect();
        Some(Instance { class, results })
    }
}
