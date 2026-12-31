//! The member of a dynamically imported module a call names
//! (`parsers/js_ts/dynamic_imports.py`): `const m = await import("./a");
//! m.run()`, `import("./a").then(({ run }) => run())`. Two callbacks or two
//! lazy branches can read different modules through one name, so the
//! nearest declaration at the call decides, with the last write to it that
//! is sure to have run.

use std::collections::HashSet;
use std::rc::Rc;

use tree_sitter::Node;

use super::intros::{introduction_at, Given};
use super::nodes::{field_name, field_text, first_value, name_of, CALLABLES};
use super::types::Typer;
use crate::engine::go::extract::named_children;
use crate::engine::js_ts::extract::{kind_in, same};
use crate::engine::js_ts::syntax as sx;

const LOOPS: [&str; 4] = [
    sx::FOR_STATEMENT,
    sx::FOR_IN_STATEMENT,
    sx::WHILE_STATEMENT,
    sx::DO_STATEMENT,
];
const THEN: &str = "then";

/// What a call reads of a dynamically imported module: the module's name,
/// None for one outside the project or a specifier that is no string; what
/// it exports; and the method called on an instance built of that.
pub(super) struct Access<'c> {
    pub module: Option<&'c str>,
    pub export: String,
    pub method: Option<String>,
}

/// The targets a function writes one of its names through, in source order,
/// and whether a function inside it holds one.
pub(super) struct Rewrites<'t> {
    targets: Vec<Node<'t>>,
    is_elsewhere: bool,
}

/// `_callee`: what a call calls, and the method it calls on an instance
/// built from that (`new m.Chart().draw()`).
fn callee_of<'t>(call: Node<'t>, source: &[u8]) -> (Option<Node<'t>>, Option<String>) {
    if call.kind() == sx::NEW_EXPRESSION {
        return (call.child_by_field_name(sx::FIELD_CONSTRUCTOR), None);
    }
    let callee = call.child_by_field_name(sx::FIELD_FUNCTION);
    let member = callee.filter(|callee| callee.kind() == sx::MEMBER_EXPRESSION);
    let built = member.and_then(|member| {
        let receiver = member.child_by_field_name(sx::FIELD_OBJECT)?;
        (receiver.kind() == sx::NEW_EXPRESSION).then(|| {
            let method = field_text(member, sx::FIELD_PROPERTY, source);
            (receiver.child_by_field_name(sx::FIELD_CONSTRUCTOR), method)
        })
    });
    built.unwrap_or((callee, None))
}

/// `_export`: the name an import's pattern binds a local by; `member` is
/// what is read of a local bound to the whole module.
fn exported(
    pattern: Node<'_>,
    name: &str,
    member: Option<String>,
    source: &[u8],
) -> Option<String> {
    if pattern.kind() == sx::IDENTIFIER && name_of(pattern, source).as_deref() == Some(name) {
        return member;
    }
    if pattern.kind() != sx::OBJECT_PATTERN || member.is_some() {
        return None;
    }
    named_children(pattern)
        .into_iter()
        .find_map(|part| match part.kind() {
            sx::SHORTHAND_PROPERTY_IDENTIFIER_PATTERN => {
                (name_of(part, source).as_deref() == Some(name)).then(|| Some(name.to_owned()))
            }
            sx::PAIR_PATTERN => (field_text(part, sx::FIELD_VALUE, source).as_deref()
                == Some(name))
            .then(|| field_text(part, sx::FIELD_KEY, source)),
            _ => None,
        })
        .flatten()
}

/// `_is_import`: `import("./a")` itself, not what is called on it.
pub(super) fn is_import(source: Node<'_>) -> bool {
    source
        .child_by_field_name(sx::FIELD_FUNCTION)
        .is_some_and(|callee| callee.kind() == sx::IMPORT)
}

fn value_of(given: Given<'_>) -> Option<Node<'_>> {
    match given {
        Given::Argument(value) | Given::Value(value) | Given::Part(value) => Some(value),
        Given::Unknown => None,
    }
}

impl<'c, 't> Typer<'c, 't> {
    /// `access`: the member of a dynamically imported module a call names.
    pub(super) fn dynamic_access(self, call: Node<'t>) -> Option<Access<'c>> {
        if !self.file.imports_dynamically() {
            return None;
        }
        let source = self.source();
        let (callee, method) = callee_of(call, source);
        let mut read = callee?;
        let mut member = None;
        if read.kind() == sx::MEMBER_EXPRESSION {
            member = field_text(read, sx::FIELD_PROPERTY, source);
            read = read.child_by_field_name(sx::FIELD_OBJECT)?;
        }
        if read.kind() != sx::IDENTIFIER {
            return None;
        }
        let name = name_of(read, source)?;
        let value = value_of(introduction_at(self.file, read, &name)?.1)?;
        let (held, target) = self.held_at(read, &name, value)?;
        let (loaded, pattern) = self.import_behind(held, target, read)?;
        if !is_import(loaded) {
            return None;
        }
        let export = exported(pattern, &name, member, source).filter(|name| !name.is_empty())?;
        let start = loaded.start_position();
        Some(Access {
            module: self
                .view
                .dynamic_import(self.module_qn(), (start.row + 1, start.column)),
            export,
            method,
        })
    }

    /// `_import_behind`: the expression whose module `value` holds where the
    /// name is read, and the pattern that binds it: the declaration's own
    /// unless a write bound it at `target`.
    fn import_behind(
        self,
        value: Node<'t>,
        target: Option<Node<'t>>,
        read: Node<'t>,
    ) -> Option<(Node<'t>, Node<'t>)> {
        if kind_in(value, &CALLABLES) {
            return self.chained(value);
        }
        if value.kind() != sx::AWAIT_EXPRESSION {
            return None;
        }
        let declarator = self.file.parent(value)?;
        let loaded = first_value(value).filter(|loaded| loaded.end_byte() <= read.start_byte())?;
        let pattern = target.or_else(|| declarator.child_by_field_name(sx::FIELD_NAME))?;
        Some((loaded, pattern))
    }

    /// `_then`: what `.then(callback)` is called on, and the callback's
    /// parameter.
    fn chained(self, callback: Node<'t>) -> Option<(Node<'t>, Node<'t>)> {
        let arguments = self
            .file
            .parent(callback)
            .filter(|parent| parent.kind() == sx::ARGUMENTS)?;
        first_value(arguments).filter(|first| same(*first, callback))?;
        let member = self
            .file
            .parent(arguments)?
            .child_by_field_name(sx::FIELD_FUNCTION)
            .filter(|member| member.kind() == sx::MEMBER_EXPRESSION)?;
        field_name(member, sx::FIELD_PROPERTY, self.source()).filter(|method| method == THEN)?;
        let receiver = member.child_by_field_name(sx::FIELD_OBJECT)?;
        let parameter = callback
            .child_by_field_name(sx::FIELD_PARAMETER)
            .or_else(|| first_value(callback.child_by_field_name(sx::FIELD_PARAMETERS)?))?;
        let is_typed = kind_in(parameter, &[sx::REQUIRED_PARAMETER, sx::OPTIONAL_PARAMETER]);
        let pattern = if is_typed {
            parameter.child_by_field_name(sx::FIELD_PATTERN)?
        } else {
            parameter
        };
        Some((receiver, pattern))
    }

    /// `_held_at`: the value a name declared with `value` holds where it is
    /// read, and the target it was written through if not by its
    /// declaration. None where another write may have come between: one
    /// under a condition, or one that a loop or a function between the
    /// declaration and the read can let run first.
    fn held_at(
        self,
        read: Node<'t>,
        name: &str,
        value: Node<'t>,
    ) -> Option<(Node<'t>, Option<Node<'t>>)> {
        let owner = self.running_in(value);
        let rewrites = self.rewrites(owner, name, value);
        if rewrites.targets.is_empty() {
            return Some((value, None));
        }
        if rewrites.is_elsewhere {
            return None;
        }
        let declared_in = if same(value, owner) {
            value
        } else {
            self.declaring_block(value)
        };
        let mut around = HashSet::from([declared_in.id()]);
        let mut current = self.file.parent(read);
        while let Some(here) = current.filter(|here| !same(*here, declared_in)) {
            if kind_in(here, &CALLABLES) || kind_in(here, &LOOPS) {
                return None;
            }
            around.insert(here.id());
            current = self.file.parent(here);
        }
        let before = || {
            let is_before = |target: &&Node<'t>| target.start_byte() < read.start_byte();
            rewrites.targets.iter().filter(is_before)
        };
        let Some(last) = before().next_back() else {
            return Some((value, None));
        };
        if !before().all(|target| self.always_ran(*target, &around)) {
            return None;
        }
        let held = self
            .file
            .parent(*last)?
            .child_by_field_name(sx::FIELD_RIGHT)?;
        Some((held, Some(*last)))
    }

    /// What `owner` writes to the name it declares with `value`, found once
    /// for every read of it.
    fn rewrites(self, owner: Node<'t>, name: &str, value: Node<'t>) -> Rc<Rewrites<'t>> {
        let key = (value.id(), name.to_owned());
        if let Some(known) = self.file.rewrites.borrow().get(&key) {
            return Rc::clone(known);
        }
        let is_this = |target: &Node<'t>| {
            introduction_at(self.file, *target, name)
                .and_then(|(_, given)| value_of(given))
                .is_some_and(|declared| same(declared, value))
        };
        let within = |target: &Node<'t>| {
            owner.start_byte() <= target.start_byte() && target.end_byte() <= owner.end_byte()
        };
        let written = self.file.writes_of(name).iter().copied();
        let targets: Vec<Node<'t>> = written
            .filter(|target| within(target) && is_this(target))
            .collect();
        let is_elsewhere = targets
            .iter()
            .any(|target| !same(self.running_in(*target), owner));
        let found = Rc::new(Rewrites {
            targets,
            is_elsewhere,
        });
        let mut known = self.file.rewrites.borrow_mut();
        known.insert(key, Rc::clone(&found));
        found
    }

    /// `_owner`: the function a node is, or runs in; the file's root for one
    /// in none.
    fn running_in(self, node: Node<'t>) -> Node<'t> {
        let mut node = node;
        while !kind_in(node, &CALLABLES) {
            match self.file.parent(node) {
                Some(parent) => node = parent,
                None => break,
            }
        }
        node
    }

    /// `_block_of`: the block, or the module, whose statement declares a
    /// variable with `value`.
    fn declaring_block(self, value: Node<'t>) -> Node<'t> {
        let above = |node: Node<'t>| self.file.parent(node);
        above(value)
            .and_then(above)
            .and_then(above)
            .unwrap_or(value)
    }

    /// `_always_ran`: whether `target = value` is a statement of a block in
    /// `around`.
    fn always_ran(self, target: Node<'t>, around: &HashSet<usize>) -> bool {
        let statement = self
            .file
            .parent(target)
            .filter(|write| write.kind() == sx::ASSIGNMENT_EXPRESSION)
            .filter(|_| target.kind() == sx::IDENTIFIER)
            .and_then(|write| self.file.parent(write))
            .filter(|statement| statement.kind() == sx::EXPRESSION_STATEMENT);
        statement
            .and_then(|statement| self.file.parent(statement))
            .is_some_and(|block| around.contains(&block.id()))
    }
}
