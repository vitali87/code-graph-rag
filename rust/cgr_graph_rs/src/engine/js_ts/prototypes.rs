//! The members and bases ES5 code gives a constructor through its
//! `prototype` (`codebase_rag/parsers/js_ts/prototypes.py`, #3095):
//!
//! - **The links** (`prototype_link`): `Child.prototype = Object.create(
//!   Base.prototype)` or `new Base()`, `Child.prototype.__proto__ =
//!   Base.prototype`, `Object.setPrototypeOf(Child.prototype,
//!   Base.prototype)`, and `inherits(Child, Base)` of Node's `util`.
//! - **The members of a literal** (`Prototypes::literal_member`): a
//!   function an object literal holds directly, when the literal is
//!   assigned to `C.prototype` or copied into it by `Object.assign`,
//!   belongs to the constructor `C` names where the literal is written. A
//!   parameter or a local that is no function there names no constructor.

use std::cell::RefCell;
use std::collections::HashMap;

use tree_sitter::Node;

use super::ancestry::Ancestry;
use super::bindings::pattern_names;
use super::extract::{holds, kind_in, own_name, same};
use super::syntax as sx;
use crate::engine::go::extract::{named_children, text};

/// `cs.JS_PROTOTYPE_KEYWORD`, and the older spelling of the link.
const PROTOTYPE: &str = "prototype";
const PROTO: &str = "__proto__";
/// `cs.JS_OBJECT_NAME`, and its methods the module reads
/// (`cs.JS_OBJECT_ASSIGN_METHOD` the first).
const OBJECT: &str = "Object";
const ASSIGN: &str = "assign";
const CREATE: &str = "create";
const SET_PROTOTYPE_OF: &str = "setPrototypeOf";
const INHERITS: &str = "inherits";
/// `cs.IMPORT_REQUIRE`.
const REQUIRE: &str = "require";
/// Node's module with `inherits` (`cs.JS_UTIL_MODULES`).
pub const UTIL_MODULES: [&str; 2] = ["util", "node:util"];
/// `_FUNCTION_DECLARATIONS` and `_FUNCTION_VALUES`.
const FUNCTION_DECLARATIONS: [&str; 2] =
    [sx::FUNCTION_DECLARATION, sx::GENERATOR_FUNCTION_DECLARATION];
const FUNCTION_VALUES: [&str; 2] = [sx::FUNCTION_EXPRESSION, sx::GENERATOR_FUNCTION];
/// What a prototype literal's member can be: a method, or a pair's function
/// (`cs.JS_PAIR_FUNCTION_VALUE_TYPES`).
const MEMBERS: [&str; 4] = [
    sx::METHOD_DEFINITION,
    sx::ARROW_FUNCTION,
    sx::FUNCTION_EXPRESSION,
    sx::GENERATOR_FUNCTION,
];
/// The functions that bind names of their own (`cs.JS_TS_FUNCTION_NODES`).
const FUNCTIONS: [&str; 6] = [
    sx::FUNCTION_DECLARATION,
    sx::GENERATOR_FUNCTION_DECLARATION,
    sx::GENERATOR_FUNCTION,
    sx::FUNCTION_EXPRESSION,
    sx::ARROW_FUNCTION,
    sx::METHOD_DEFINITION,
];
const CLASSES: [&str; 2] = [sx::CLASS_DECLARATION, sx::CLASS];

/// The object of `node` when it reads the property `name` (`_receiver`).
fn receiver<'t>(node: Option<Node<'t>>, name: &str, source: &[u8]) -> Option<Node<'t>> {
    let node = node.filter(|node| node.kind() == sx::MEMBER_EXPRESSION)?;
    let property = node.child_by_field_name(sx::FIELD_PROPERTY)?;
    (text(property, source) == name)
        .then(|| node.child_by_field_name(sx::FIELD_OBJECT))
        .flatten()
}

fn arguments(call: Node<'_>) -> Vec<Node<'_>> {
    call.child_by_field_name(sx::FIELD_ARGUMENTS)
        .map(named_children)
        .unwrap_or_default()
        .into_iter()
        .filter(|argument| !argument.is_extra())
        .collect()
}

/// Whether `node` calls `Object.<method>`.
fn object_call(node: Node<'_>, method: &str, source: &[u8]) -> bool {
    receiver(node.child_by_field_name(sx::FIELD_FUNCTION), method, source)
        .is_some_and(|owner| text(owner, source) == OBJECT)
}

/// `_assigned_member`: the constructor and the member `C.prototype.m = ...`
/// names.
pub fn assigned_member(assignment: Node<'_>, source: &[u8]) -> Option<(String, String)> {
    let left = assignment
        .child_by_field_name(sx::FIELD_LEFT)
        .filter(|left| left.kind() == sx::MEMBER_EXPRESSION)?;
    let owner = receiver(
        left.child_by_field_name(sx::FIELD_OBJECT),
        PROTOTYPE,
        source,
    )
    .filter(|owner| owner.kind() == sx::IDENTIFIER)?;
    let member = left.child_by_field_name(sx::FIELD_PROPERTY)?;
    let (owner, member) = (text(owner, source), text(member, source));
    (!owner.is_empty() && !member.is_empty()).then_some((owner, member))
}

/// A prototype link as written: the constructor and its base, and what
/// must hold of an import for it to be one.
pub struct Link<'t> {
    pub child: Node<'t>,
    pub base: Node<'t>,
    /// The local `inherits` is read from, a link only where the module's
    /// imports bind it to Node's `util`.
    pub util: Option<String>,
}

/// `_util_loader` of `x.inherits(...)`: `require("util")` in place (None),
/// or the local the import table must bind to it; no loader at all is None
/// outside.
fn util_loader(owner: Node<'_>, source: &[u8]) -> Option<Option<String>> {
    if owner.kind() == sx::IDENTIFIER {
        return Some(Some(text(owner, source)));
    }
    let callee = owner
        .child_by_field_name(sx::FIELD_FUNCTION)
        .filter(|_| owner.kind() == sx::CALL_EXPRESSION)?;
    let loaded = *arguments(owner).first()?;
    let names_util = text(callee, source) == REQUIRE
        && loaded.kind() == sx::STRING
        && UTIL_MODULES.contains(&text(loaded, source).trim_matches(['\'', '"']));
    names_util.then_some(None)
}

/// `prototype_link`: the constructor and the base as written, without
/// either prototype suffix.
pub fn prototype_link<'t>(node: Node<'t>, source: &[u8]) -> Option<Link<'t>> {
    let of_prototype = |node: Option<Node<'t>>| receiver(node, PROTOTYPE, source);
    let mut util = None;
    let (child, base) = if node.kind() == sx::ASSIGNMENT_EXPRESSION {
        let left = node.child_by_field_name(sx::FIELD_LEFT);
        let right = node.child_by_field_name(sx::FIELD_RIGHT)?;
        if let Some(target) = receiver(left, PROTO, source) {
            (of_prototype(Some(target))?, of_prototype(Some(right))?)
        } else {
            let base = if right.kind() == sx::NEW_EXPRESSION {
                right.child_by_field_name(sx::FIELD_CONSTRUCTOR)
            } else if object_call(right, CREATE, source) {
                of_prototype(arguments(right).first().copied())
            } else {
                None
            };
            (of_prototype(left)?, base?)
        }
    } else {
        let arguments = arguments(node);
        let [first, second] = arguments.as_slice() else {
            return None;
        };
        if object_call(node, SET_PROTOTYPE_OF, source) {
            (of_prototype(Some(*first))?, of_prototype(Some(*second))?)
        } else {
            let owner = receiver(
                node.child_by_field_name(sx::FIELD_FUNCTION),
                INHERITS,
                source,
            )?;
            util = util_loader(owner, source)?;
            (*first, *second)
        }
    };
    let named =
        child.kind() == sx::IDENTIFIER && kind_in(base, &[sx::IDENTIFIER, sx::MEMBER_EXPRESSION]);
    named.then_some(Link { child, base, util })
}

/// A function installed on a constructor's prototype (`Member`): the
/// constructor's name, the member's, and the constructor itself when an
/// enclosing function declares it.
pub struct Member<'t> {
    pub owner: String,
    pub key: String,
    pub constructor: Option<Node<'t>>,
}

type Bound<'t> = HashMap<String, Option<Node<'t>>>;

/// `_declared`: the names a block's own statements bind, each with the
/// function it is declared as, or None for any other value.
fn declared<'t>(block: Node<'t>, source: &[u8]) -> Bound<'t> {
    let mut names = Bound::new();
    for child in named_children(block) {
        let function = kind_in(child, &FUNCTION_DECLARATIONS);
        if function || kind_in(child, &CLASSES) {
            if let Some(name) = own_name(child, source) {
                names.insert(name, function.then_some(child));
            }
        } else if kind_in(child, &[sx::LEXICAL_DECLARATION, sx::VARIABLE_DECLARATION]) {
            for declarator in named_children(child) {
                let value = declarator
                    .child_by_field_name(sx::FIELD_VALUE)
                    .filter(|value| kind_in(*value, &FUNCTION_VALUES));
                let mut bound = Vec::new();
                pattern_names(
                    declarator.child_by_field_name(sx::FIELD_NAME),
                    source,
                    &mut bound,
                );
                names.extend(bound.into_iter().map(|name| (name, value)));
            }
        }
    }
    names
}

/// `_bindings`: the names `scope`, a block or a function, binds itself.
fn bindings<'t>(scope: Node<'t>, source: &[u8]) -> Bound<'t> {
    if scope.kind() == sx::STATEMENT_BLOCK {
        return declared(scope, source);
    }
    let mut names = Vec::new();
    for field in [sx::FIELD_PARAMETERS, sx::FIELD_PARAMETER] {
        pattern_names(scope.child_by_field_name(field), source, &mut names);
    }
    names.into_iter().map(|name| (name, None)).collect()
}

/// The object literal `function` is a direct member of, and its key
/// (`_installed`).
fn installed<'t>(function: Node<'t>, ancestry: &Ancestry<'t>) -> Option<(Node<'t>, Node<'t>)> {
    let host = ancestry.parent(function)?;
    let (host, name) = if host.kind() == sx::PAIR && holds(host, sx::FIELD_VALUE, function) {
        (
            ancestry.parent(host)?,
            host.child_by_field_name(sx::FIELD_KEY)?,
        )
    } else if function.kind() == sx::METHOD_DEFINITION {
        (host, function.child_by_field_name(sx::FIELD_NAME)?)
    } else {
        return None;
    };
    (host.kind() == sx::OBJECT && name.kind() == sx::PROPERTY_IDENTIFIER).then_some((host, name))
}

/// What `literal` is assigned to, or copied into by `Object.assign`
/// (`_written_to`).
fn written_to<'t>(literal: Node<'t>, source: &[u8], ancestry: &Ancestry<'t>) -> Option<Node<'t>> {
    let parent = ancestry.parent(literal)?;
    if parent.kind() == sx::ASSIGNMENT_EXPRESSION {
        return parent.child_by_field_name(sx::FIELD_LEFT);
    }
    if parent.kind() != sx::ARGUMENTS {
        return None;
    }
    let call = ancestry
        .parent(parent)
        .filter(|call| object_call(*call, ASSIGN, source))?;
    let arguments = arguments(call);
    let copied = arguments
        .iter()
        .skip(1)
        .any(|argument| same(*argument, literal));
    copied.then(|| arguments[0])
}

/// A file's prototype literals, with what each scope around one binds, read
/// once: a file of many literals in one function asks for each of them.
#[derive(Default)]
pub struct Prototypes<'t> {
    scopes: RefCell<HashMap<usize, Bound<'t>>>,
}

impl<'t> Prototypes<'t> {
    /// `literal_member`: only the direct members of a literal written to
    /// `C.prototype` belong to `C`.
    pub fn literal_member(
        &self,
        function: Node<'t>,
        source: &[u8],
        ancestry: &Ancestry<'t>,
    ) -> Option<Member<'t>> {
        if !kind_in(function, &MEMBERS) {
            return None;
        }
        let (literal, name) = installed(function, ancestry)?;
        let target = written_to(literal, source, ancestry);
        let constructor = receiver(target, PROTOTYPE, source)
            .filter(|constructor| constructor.kind() == sx::IDENTIFIER)?;
        let (owner, key) = (text(constructor, source), text(name, source));
        if owner.is_empty() || key.is_empty() {
            return None;
        }
        let constructor = self.constructor(constructor, &owner, source, ancestry)?;
        Some(Member {
            owner,
            key,
            constructor,
        })
    }

    /// `_constructor`: the function an enclosing one declares `name` as, or
    /// None inside for the module's own; None for a parameter or another
    /// local, which is no constructor.
    fn constructor(
        &self,
        reference: Node<'t>,
        name: &str,
        source: &[u8],
        ancestry: &Ancestry<'t>,
    ) -> Option<Option<Node<'t>>> {
        let mut scope = ancestry.parent(reference);
        while let Some(here) = scope {
            let around = ancestry.parent(here);
            if around.is_some() && (here.kind() == sx::STATEMENT_BLOCK || kind_in(here, &FUNCTIONS))
            {
                let mut scopes = self.scopes.borrow_mut();
                let bound = scopes
                    .entry(here.id())
                    .or_insert_with(|| bindings(here, source));
                if let Some(declared) = bound.get(name) {
                    return declared.map(Some);
                }
            }
            scope = around;
        }
        Some(None)
    }
}
