//! What a written type says its value is (`_ts_annotation_declaration` in
//! `call_processor.py`): an annotation's, a cast's or a JSDoc comment's
//! type, read through the aliases, unions and utility types it is written
//! with. It names a definition of the project, or proves the value is none
//! of the project's classes: a primitive, an array, a type of the platform
//! or of another package. Any other type says nothing.

use std::collections::HashMap;
use std::rc::Rc;
use std::sync::LazyLock;

use regex::Regex;
use tree_sitter::Node;

use super::nodes::{field_name, field_text, is_nullish, name_of, DOT};
use super::types::{member_of, Typer};
use crate::engine::go::extract::{named_children, text};
use crate::engine::js_ts::bases::GLOBAL_CLASSES;
use crate::engine::js_ts::extract::kind_in;
use crate::engine::js_ts::syntax as sx;

/// How deep one alias may refer to another (`cs.TS_ALIAS_MAX_DEPTH`).
const MAX_ALIASES: usize = 8;
/// The generics whose `xs[i]` is an element
/// (`cs.TS_INDEXABLE_GENERIC_NAMES`).
const INDEXABLE: [&str; 2] = ["Array", "ReadonlyArray"];
/// The utility types whose value has every member of their first argument
/// (`cs.TS_MEMBER_PRESERVING_UTILITY_TYPES`).
const MEMBER_PRESERVING: [&str; 4] = ["Readonly", "Partial", "Required", "NonNullable"];
/// JSDoc's marks around a type (`cs.JSDOC_TYPE_MODIFIER_CHARS`), and its
/// ways to write any (`cs.JSDOC_ANY_TYPES`).
const JSDOC_MODIFIERS: [char; 3] = ['?', '!', '='];
const JSDOC_ANY: [&str; 4] = ["*", "?", "any", "unknown"];
/// The types of the platform a receiver may be declared as, its global
/// classes aside (`cs.JS_TS_GLOBAL_RECEIVER_TYPES`).
const PLATFORM_TYPES: [&str; 51] = [
    "String",
    "Number",
    "Boolean",
    "ReadonlyArray",
    "ReadonlyMap",
    "ReadonlySet",
    "WeakRef",
    "Symbol",
    "BigInt",
    "Iterable",
    "Iterator",
    "IterableIterator",
    "AsyncIterable",
    "AsyncIterator",
    "Generator",
    "AsyncGenerator",
    "PromiseLike",
    "Int8Array",
    "Uint8Array",
    "Uint8ClampedArray",
    "Int16Array",
    "Uint16Array",
    "Int32Array",
    "Uint32Array",
    "Float32Array",
    "Float64Array",
    "BigInt64Array",
    "BigUint64Array",
    "URL",
    "URLSearchParams",
    "Headers",
    "Request",
    "Response",
    "FormData",
    "Blob",
    "File",
    "AbortController",
    "AbortSignal",
    "TextEncoder",
    "TextDecoder",
    "ReadableStream",
    "WritableStream",
    "WebSocket",
    "Worker",
    "Storage",
    "Window",
    "Document",
    "Element",
    "Node",
    "NodeList",
    "Buffer",
];
/// The utility types whose result may have any member or none
/// (`cs.TS_UNSETTLED_UTILITY_TYPES`).
const UNSETTLED: [&str; 10] = [
    "Pick",
    "Omit",
    "Record",
    "Exclude",
    "Extract",
    "ReturnType",
    "InstanceType",
    "Awaited",
    "ThisType",
    "NoInfer",
];

/// What the JSDoc type names that are read look like: `Box`, `ns.Box`.
static PLAIN_NAME: LazyLock<Option<Regex>> =
    LazyLock::new(|| Regex::new(r"^[A-Za-z_$][\w$]*(?:\.[A-Za-z_$][\w$]*)*$").ok());

/// What a receiver is declared as (`_ReceiverDeclaration`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Declared {
    /// The definition's qualified name, or a foreign type as it is written.
    pub name: String,
    /// Whether the project does not define it.
    pub is_foreign: bool,
    /// Whether a chain of calls typed it.
    pub from_chain: bool,
}

impl Declared {
    pub fn own(name: String) -> Declared {
        Declared {
            name,
            is_foreign: false,
            from_chain: false,
        }
    }

    pub fn foreign(name: String) -> Declared {
        Declared {
            is_foreign: true,
            ..Declared::own(name)
        }
    }
}

/// Where a name written as a type is declared around it.
enum Holder<'t> {
    /// As a type parameter of what holds it.
    Parameter,
    /// By a statement of this node.
    Scope(Node<'t>),
}

/// A type as it is written, with the parameters of the aliases it was
/// reached through bound to what they were given (`_TsTypeScope`).
#[derive(Clone)]
struct Written<'c, 't> {
    typer: Typer<'c, 't>,
    node: Node<'t>,
    bound: Rc<HashMap<String, Written<'c, 't>>>,
    /// How many aliases it was reached through.
    aliases: usize,
}

/// What reading a type once makes of it.
enum Step<'c, 't> {
    Is(Option<Declared>),
    /// The same as another type.
    As(Written<'c, 't>),
    /// None of the project's, when each of these is none.
    Each(Vec<Written<'c, 't>>),
}

impl<'c, 't> Written<'c, 't> {
    fn new(typer: Typer<'c, 't>, node: Node<'t>) -> Written<'c, 't> {
        Written {
            typer,
            node,
            bound: Rc::default(),
            aliases: 0,
        }
    }

    /// Another type written beside this one.
    fn beside(&self, node: Node<'t>) -> Written<'c, 't> {
        Written {
            node,
            ..self.clone()
        }
    }

    fn text(&self) -> String {
        text(self.node, self.typer.source())
    }

    /// `_ts_type_declaration`: what the type is, wrappers, unions and aliases
    /// read through.
    fn declared(self) -> Option<Declared> {
        let mut here = self;
        loop {
            match here.step() {
                Step::Is(declared) => return declared,
                Step::As(other) => here = other,
                Step::Each(members) => {
                    return all_foreign(members).then(|| Declared::foreign(here.text()));
                }
            }
        }
    }

    fn step(&self) -> Step<'c, 't> {
        if self.aliases > MAX_ALIASES {
            return Step::Is(None);
        }
        match self.node.kind() {
            sx::PREDEFINED_TYPE | sx::ARRAY_TYPE | sx::TUPLE_TYPE => {
                Step::Is(Some(Declared::foreign(self.text())))
            }
            sx::PARENTHESIZED_TYPE | sx::READONLY_TYPE => self.first_of(self.node),
            sx::UNION_TYPE => self.union(),
            sx::TYPE_IDENTIFIER | sx::NESTED_TYPE_IDENTIFIER => self.named(),
            sx::GENERIC_TYPE => self.generic(),
            _ => Step::Is(None),
        }
    }

    /// The same as the first type under a node.
    fn first_of(&self, node: Node<'t>) -> Step<'c, 't> {
        match node.named_child(0) {
            Some(inner) => Step::As(self.beside(inner)),
            None => Step::Is(None),
        }
    }

    /// `_ts_union_declaration`: `A | null` is `A`; a wider union is foreign
    /// when each of its members is.
    fn union(&self) -> Step<'c, 't> {
        let source = self.typer.source();
        let members: Vec<Written<'c, 't>> = named_children(self.node)
            .into_iter()
            .filter(|member| !is_nullish(*member, source))
            .map(|member| self.beside(member))
            .collect();
        match members.as_slice() {
            [] => Step::Is(None),
            [only] => Step::As(only.clone()),
            _ => Step::Each(members),
        }
    }

    /// `_ts_type_identifier_declaration`: a parameter of an alias is what it
    /// was given.
    fn named(&self) -> Step<'c, 't> {
        let name = self.text();
        if name.is_empty() {
            return Step::Is(None);
        }
        if let Some(given) = self.bound.get(&name) {
            return Step::As(Written {
                aliases: self.aliases + 1,
                ..given.clone()
            });
        }
        self.name_step(&name, None)
    }

    /// `_ts_type_name_declaration`: an alias of the project is what it stands
    /// for.
    fn name_step(&self, name: &str, arguments: Option<Node<'t>>) -> Step<'c, 't> {
        match self.aliased(name, arguments) {
            Some(target) => Step::As(target),
            None => Step::Is(self.typer.named_type(name, self.node)),
        }
    }

    /// `_ts_generic_declaration`: `Box<T>` is `Box`; a utility type the
    /// project does not declare itself is its argument.
    fn generic(&self) -> Step<'c, 't> {
        let source = self.typer.source();
        let Some(name) = field_name(self.node, sx::FIELD_NAME, source) else {
            return Step::Is(None);
        };
        let arguments = self.node.child_by_field_name(sx::FIELD_TYPE_ARGUMENTS);
        let declared = match self.name_step(&name, arguments) {
            // No deeper than the aliases it leads through.
            Step::As(target) => target.declared(),
            Step::Is(declared) => declared,
            Step::Each(_) => None,
        };
        if declared.is_some() || UNSETTLED.contains(&name.as_str()) {
            return Step::Is(declared);
        }
        match arguments.filter(|_| MEMBER_PRESERVING.contains(&name.as_str())) {
            Some(arguments) => self.first_of(arguments),
            None => Step::Is(None),
        }
    }

    /// `_ts_aliased_type`: what the alias of the project the name is stands
    /// for, its parameters bound to the arguments.
    fn aliased(&self, name: &str, arguments: Option<Node<'t>>) -> Option<Written<'c, 't>> {
        let declared = self.typer.named_type(name, self.node)?;
        let (module_qn, alias) = declared.name.rsplit_once(DOT)?;
        let there = self.typer.in_module(module_qn)?;
        let alias = there.file.type_alias(alias)?;
        let value = alias.child_by_field_name(sx::FIELD_VALUE)?;
        let children_of = |node: Option<Node<'t>>| node.map(named_children).unwrap_or_default();
        let parameters = children_of(alias.child_by_field_name(sx::FIELD_TYPE_PARAMETERS));
        let bound = parameters
            .into_iter()
            .zip(children_of(arguments))
            .filter_map(|(parameter, argument)| {
                let name = field_name(parameter, sx::FIELD_NAME, there.source())?;
                Some((name, self.beside(argument)))
            })
            .collect();
        Some(Written {
            typer: there,
            node: value,
            bound: Rc::new(bound),
            aliases: self.aliases + 1,
        })
    }

    /// `_ts_element_declaration`: what `xs[i]` is of an `xs` of the type.
    fn element(self) -> Option<Declared> {
        let mut here = self;
        loop {
            if here.aliases > MAX_ALIASES {
                return None;
            }
            let node = here.node;
            match node.kind() {
                sx::PARENTHESIZED_TYPE | sx::READONLY_TYPE => {
                    here = here.beside(node.named_child(0)?);
                    continue;
                }
                sx::ARRAY_TYPE => return here.beside(node.named_child(0)?).declared(),
                sx::TYPE_IDENTIFIER | sx::GENERIC_TYPE => {}
                _ => return None,
            }
            let name = if node.kind() == sx::GENERIC_TYPE {
                field_name(node, sx::FIELD_NAME, here.typer.source())?
            } else {
                name_of(node, here.typer.source())?
            };
            let arguments = node.child_by_field_name(sx::FIELD_TYPE_ARGUMENTS);
            if let Some(arguments) = arguments.filter(|_| here.is_platform_array(&name)) {
                return here.beside(arguments.named_child(0)?).declared();
            }
            here = here.aliased(&name, arguments)?;
        }
    }

    /// Whether the name is the platform's `Array` or `ReadonlyArray`, and no
    /// type the file declares or imports (`_ts_names_the_platform_type`).
    fn is_platform_array(&self, name: &str) -> bool {
        let typer = self.typer;
        INDEXABLE.contains(&name)
            && typer.view.imported(typer.module_qn(), name).is_none()
            && typer
                .named_type(name, self.node)
                .is_none_or(|declared| declared.is_foreign)
    }
}

/// Whether each type is none of the project's, read in order up to the
/// first that is not known to be one: two aliases can each be a union of
/// the other.
fn all_foreign(members: Vec<Written<'_, '_>>) -> bool {
    let mut pending = members;
    pending.reverse();
    while let Some(member) = pending.pop() {
        match member.step() {
            Step::Is(declared) => {
                if !declared.is_some_and(|declared| declared.is_foreign) {
                    return false;
                }
            }
            Step::As(other) => pending.push(other),
            Step::Each(members) => pending.extend(members.into_iter().rev()),
        }
    }
    true
}

impl<'c, 't> Typer<'c, 't> {
    /// `_ts_annotation_declaration`: what a type annotation declares.
    pub fn annotated(self, annotation: Node<'t>) -> Option<Declared> {
        self.declared_by(annotation.named_child(0)?)
    }

    /// What a written type declares.
    pub fn declared_by(self, written: Node<'t>) -> Option<Declared> {
        Written::new(self, written).declared()
    }

    /// What an element of a value of a written type is.
    pub fn declared_element(self, written: Node<'t>) -> Option<Declared> {
        Written::new(self, written).element()
    }

    /// `_jsdoc_type_declaration`: what a JSDoc type written for `anchor`
    /// declares: a name, perhaps with a mark, or any.
    pub fn documented(self, written: &str, anchor: Node<'t>) -> Option<Declared> {
        if JSDOC_ANY.contains(&written) {
            return Some(Declared::foreign(written.to_owned()));
        }
        let name = plain_jsdoc_name(written);
        if !PLAIN_NAME.as_ref()?.is_match(name) {
            return None;
        }
        match Written::new(self, anchor).name_step(name, None) {
            Step::As(target) => target.declared(),
            Step::Is(declared) => declared,
            Step::Each(_) => None,
        }
    }

    /// `_ts_named_type`: what a type's name is where it is written: declared
    /// around it, imported or the module's own. Only an import from another
    /// package or a type of the platform is known to be foreign.
    fn named_type(self, name: &str, anchor: Node<'t>) -> Option<Declared> {
        let (view, module_qn) = (self.view, self.module_qn());
        let (head, rest) = match name.split_once(DOT) {
            Some((head, rest)) => (head, Some(rest)),
            None => (name, None),
        };
        match self.type_holder(anchor, head) {
            // A type parameter's or a nested declaration's name is held
            // under no name this can tell.
            Some(Holder::Parameter) => return None,
            Some(Holder::Scope(scope)) => {
                let is_own = self.file.parent(scope).is_none();
                return is_own.then(|| Declared::own(member_of(module_qn, name)));
            }
            None => {}
        }
        if let Some(target) = view.imported(module_qn, head) {
            // A package's bare name is left to the lookups by name.
            if target.contains(DOT) && self.names_external(head) {
                return Some(Declared::foreign(name.to_owned()));
            }
            let head = self.type_named(head)?;
            return Some(Declared::own(match rest {
                Some(rest) => member_of(&head, rest),
                None => head,
            }));
        }
        let own = member_of(module_qn, name);
        if view.is_registered(&own) {
            return Some(Declared::own(own));
        }
        let is_platform = GLOBAL_CLASSES.contains(&name) || PLATFORM_TYPES.contains(&name);
        is_platform.then(|| Declared::foreign(name.to_owned()))
    }

    /// The nearest declaration of a type's name around a node
    /// (`_ts_lexical_type`).
    fn type_holder(self, anchor: Node<'t>, name: &str) -> Option<Holder<'t>> {
        let mut current = self.file.parent(anchor);
        while let Some(scope) = current {
            let is_parameter = scope
                .child_by_field_name(sx::FIELD_TYPE_PARAMETERS)
                .is_some_and(|parameters| {
                    named_children(parameters).into_iter().any(|parameter| {
                        field_text(parameter, sx::FIELD_NAME, self.source()).as_deref()
                            == Some(name)
                    })
                });
            if is_parameter {
                return Some(Holder::Parameter);
            }
            if self.file.declares_type_in(scope, name) {
                return Some(Holder::Scope(scope));
            }
            current = self.file.parent(scope);
        }
        None
    }

    /// `_ts_names_scoped_type`: whether the name written there is a type
    /// parameter, or a type something below the module declares.
    pub fn names_scoped_type(self, anchor: Node<'t>, name: &str) -> bool {
        match self.type_holder(anchor, name) {
            None => false,
            Some(Holder::Parameter) => true,
            Some(Holder::Scope(scope)) => match self.file.parent(scope) {
                None => false,
                // `export class Box {}` is the module's.
                Some(outer) => {
                    scope.kind() != sx::EXPORT_STATEMENT || self.file.parent(outer).is_some()
                }
            },
        }
    }

    /// `_ts_peel_utility_types`: the type a cast's member-preserving utility
    /// types wrap; None when one is given none. One the file declares or
    /// imports is a type of its own.
    pub fn without_utilities(self, target: Node<'t>) -> Option<Node<'t>> {
        let mut target = target;
        while target.kind() == sx::GENERIC_TYPE {
            let name = named_type_text(target, self.source())
                .filter(|name| MEMBER_PRESERVING.contains(&name.as_str()));
            let Some(name) = name else {
                break;
            };
            let arguments = target.child_by_field_name(sx::FIELD_TYPE_ARGUMENTS);
            let is_declared = self.type_holder(target, &name).is_some()
                || match Written::new(self, target).name_step(&name, arguments) {
                    Step::As(aliased) => aliased.declared().is_some(),
                    Step::Is(declared) => declared.is_some(),
                    Step::Each(_) => false,
                };
            if is_declared {
                break;
            }
            target = arguments?.named_child(0)?;
        }
        Some(target)
    }
}

/// Whether a name is that of a member-preserving utility type.
pub fn is_member_preserving(name: &str) -> bool {
    MEMBER_PRESERVING.contains(&name)
}

/// A JSDoc type without the marks around it.
pub fn plain_jsdoc_name(written: &str) -> &str {
    written.trim_matches(JSDOC_MODIFIERS)
}

/// `_ts_named_type_text`: the name of a cast's type: `Service`,
/// `ns.Service` or the `Box` of `Box<number>`; None for any other.
pub fn named_type_text(target: Node<'_>, source: &[u8]) -> Option<String> {
    let named = if target.kind() == sx::GENERIC_TYPE {
        target.named_child(0)?
    } else {
        target
    };
    kind_in(named, &[sx::TYPE_IDENTIFIER, sx::NESTED_TYPE_IDENTIFIER]).then(|| text(named, source))
}
