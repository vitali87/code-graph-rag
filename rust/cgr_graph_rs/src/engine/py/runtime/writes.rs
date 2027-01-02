//! What a statement does to the names of its module, read from the tree once
//! and then done on each way that reaches it (the `_eval_*` and
//! `_tombstone_*` functions of one path in
//! `codebase_rag/parsers/python_runtime_exports.py`).

use tree_sitter::Node;

use super::paths::{Dotted, Held, LateRead, Name, Names, Path};
use crate::engine::go::extract::{children, named_children, text};
use crate::engine::py::guards::in_parens;
use crate::engine::py::scopes::first_named;
use crate::engine::py::syntax as py;

/// What runs later or in a scope of its own (`_SCOPED_NODES`).
const SCOPED: [&str; 3] = [py::FUNCTION_DEFINITION, py::CLASS_DEFINITION, py::LAMBDA];
/// What holds the names a statement writes (`_TARGET_CONTAINERS`), the last
/// two those of `type Alias[T] = ...`.
const TARGETS: [&str; 12] = [
    py::PARENTHESIZED_EXPRESSION,
    py::TUPLE,
    py::LIST,
    py::PATTERN_LIST,
    py::EXPRESSION_LIST,
    py::TUPLE_PATTERN,
    py::LIST_PATTERN,
    py::LIST_SPLAT_PATTERN,
    py::DICTIONARY_SPLAT_PATTERN,
    py::AS_PATTERN_TARGET,
    py::TYPE,
    py::GENERIC_TYPE,
];
/// The targets an unpacking assignment pairs with a value's parts
/// (`cs.PY_UNPACKING_TARGET_TYPES`, `cs.PY_UNPACKING_VALUE_TYPES`).
const UNPACKING_TARGETS: [&str; 3] = [py::PATTERN_LIST, py::TUPLE_PATTERN, py::LIST_PATTERN];
const UNPACKING_VALUES: [&str; 3] = [py::EXPRESSION_LIST, py::TUPLE, py::LIST];
/// Statements that write the names of their `left` field.
const LEFT_WRITERS: [&str; 4] = [
    py::ASSIGNMENT,
    py::AUGMENTED_ASSIGNMENT,
    py::FOR_STATEMENT,
    py::TYPE_ALIAS_STATEMENT,
];
/// `contextlib.suppress`, by its own name and by the star import it may come
/// from (`_CONTEXTLIB_SUPPRESS`, `_CONTEXTLIB_STAR`).
const SUPPRESS: [&str; 2] = ["contextlib", "suppress"];
const CONTEXTLIB_STAR: &str = "*contextlib";

/// A name, or an attribute of one, that a statement reads
/// (`_resolve_alias_rhs`).
#[derive(Debug, Clone)]
pub struct Read {
    name: Name,
    attribute: Option<String>,
}

/// One thing a statement does.
#[derive(Debug, Clone)]
pub enum Write {
    /// It leaves these names unknown, one after the other (`_tombstone`).
    Forget(Vec<Name>),
    /// It assigns to targets, every value read before the first is bound.
    Assign(Vec<Target>),
}

/// A target of an assignment.
#[derive(Debug, Clone)]
pub struct Target {
    /// Every name in it, the last first.
    names: Vec<Name>,
    /// Where it is a name alone, that name and what it reads. The names are
    /// left unknown where that says nothing.
    alias: Option<(Name, Read)>,
}

/// What an item of a `with` does before the body runs.
pub struct WithItem {
    /// The names its own expressions bind, and the call it enters.
    walrus: Vec<Name>,
    call: Option<Read>,
    /// The names after `as`.
    aliases: Vec<Name>,
}

/// Reads statements, numbering the names it meets.
pub struct Reader<'t, 'n> {
    pub source: &'t [u8],
    pub names: &'n mut Names,
}

impl<'t> Reader<'t, '_> {
    /// The number of a node's text; None for a node without any.
    fn name(&mut self, node: Option<Node<'t>>) -> Option<Name> {
        let text = text(node?, self.source);
        (!text.is_empty()).then(|| self.names.number(&text))
    }

    fn field_name(&mut self, node: Node<'t>, field: &str) -> Option<Name> {
        self.name(node.child_by_field_name(field))
    }

    /// `_tombstone_target_names`: the names a target writes, the last first.
    pub fn targets(&mut self, target: Option<Node<'t>>) -> Vec<Name> {
        let mut found = Vec::new();
        let mut pending: Vec<Node<'t>> = target.into_iter().collect();
        while let Some(node) = pending.pop() {
            if node.kind() == py::IDENTIFIER {
                found.extend(self.name(Some(node)));
            } else if TARGETS.contains(&node.kind()) {
                pending.extend(named_children(node));
            }
        }
        found
    }

    /// `_tombstone_walrus`: the names `:=` binds within `node`, the last
    /// first.
    pub fn walrus(&mut self, node: Option<Node<'t>>) -> Vec<Name> {
        let mut found = Vec::new();
        let mut pending: Vec<Node<'t>> = node
            .filter(|node| node.named_child_count() > 0)
            .into_iter()
            .collect();
        while let Some(node) = pending.pop() {
            if SCOPED.contains(&node.kind()) {
                continue;
            }
            if node.kind() == py::NAMED_EXPRESSION {
                found.extend(self.field_name(node, py::FIELD_NAME));
            }
            pending.extend(named_children(node));
        }
        found
    }

    /// What a statement without a body of its own does.
    pub fn writes(&mut self, statement: Node<'t>) -> Vec<Write> {
        match statement.kind() {
            py::FUNCTION_DEFINITION | py::CLASS_DEFINITION | py::DECORATED_DEFINITION => {
                vec![Write::Forget(self.defined(statement))]
            }
            py::EXPRESSION_STATEMENT => named_children(statement)
                .into_iter()
                .flat_map(|child| self.expression(child))
                .collect(),
            py::DELETE_STATEMENT => named_children(statement)
                .into_iter()
                .map(|child| Write::Forget(self.targets(Some(child))))
                .collect(),
            py::TYPE_ALIAS_STATEMENT => {
                let left = statement.child_by_field_name(py::FIELD_LEFT);
                vec![Write::Forget(self.targets(left))]
            }
            _ => vec![Write::Forget(self.walrus(Some(statement)))],
        }
    }

    /// `_eval_definition`.
    fn defined(&mut self, statement: Node<'t>) -> Vec<Name> {
        let mut found = Vec::new();
        let mut definition = statement;
        if statement.kind() == py::DECORATED_DEFINITION {
            for child in named_children(statement) {
                if child.kind() == py::DECORATOR {
                    found.extend(self.walrus(Some(child)));
                }
            }
            let defined = statement.child_by_field_name(py::FIELD_DEFINITION);
            definition = defined.unwrap_or(statement);
        }
        found.extend(self.field_name(definition, py::FIELD_NAME));
        found
    }

    /// One part of `_eval_expression_statement`.
    fn expression(&mut self, node: Node<'t>) -> Vec<Write> {
        match node.kind() {
            py::ASSIGNMENT => self.assignment(node),
            py::AUGMENTED_ASSIGNMENT => {
                let mut names = self.walrus(node.child_by_field_name(py::FIELD_RIGHT));
                names.extend(self.targets(node.child_by_field_name(py::FIELD_LEFT)));
                vec![Write::Forget(names)]
            }
            _ => vec![Write::Forget(self.walrus(Some(node)))],
        }
    }

    /// `_eval_assignment`, a chained one (`a = b = value`) included.
    fn assignment(&mut self, assignment: Node<'t>) -> Vec<Write> {
        let mut targets = Vec::new();
        let mut value = assignment;
        while value.kind() == py::ASSIGNMENT {
            let Some(right) = value.child_by_field_name(py::FIELD_RIGHT) else {
                // `run: Callable` binds nothing.
                return Vec::new();
            };
            targets.extend(value.child_by_field_name(py::FIELD_LEFT));
            value = right;
        }
        let bound = match targets[..] {
            [] => return Vec::new(),
            [target] if UNPACKING_TARGETS.contains(&target.kind()) => {
                match self.unpacked(target, value) {
                    Some(bound) => bound,
                    None => vec![self.bound(target, None)],
                }
            }
            _ => {
                let read = self.read(Some(value));
                let bound = |target| self.bound(target, read.clone());
                targets.into_iter().map(bound).collect()
            }
        };
        vec![
            Write::Forget(self.walrus(Some(value))),
            Write::Assign(bound),
        ]
    }

    /// `_eval_unpacking_assignment`: each target with its own part of the
    /// value; None where they do not pair.
    fn unpacked(&mut self, target: Node<'t>, value: Node<'t>) -> Option<Vec<Target>> {
        let value = in_parens(Some(value))?;
        let (targets, parts) = (named_children(target), named_children(value));
        let paired = UNPACKING_VALUES.contains(&value.kind())
            && parts.len() == targets.len()
            && targets
                .iter()
                .all(|target| target.kind() != py::LIST_SPLAT_PATTERN);
        let pairs = || targets.into_iter().zip(parts);
        paired.then(|| {
            pairs()
                .map(|(target, part)| {
                    let read = self.read(Some(part));
                    self.bound(target, read)
                })
                .collect()
        })
    }

    /// `_bind_or_tombstone_target`: only a name alone takes what was read.
    fn bound(&mut self, target: Node<'t>, read: Option<Read>) -> Target {
        let alone = in_parens(Some(target)).filter(|node| node.kind() == py::IDENTIFIER);
        let alias = read.and_then(|read| Some((self.name(alone)?, read)));
        Target {
            names: self.targets(Some(target)),
            alias,
        }
    }

    /// `_resolve_alias_rhs`: the name `value` is, or is an attribute of.
    fn read(&mut self, value: Option<Node<'t>>) -> Option<Read> {
        let value = in_parens(value)?;
        if value.kind() == py::IDENTIFIER {
            let name = self.name(Some(value))?;
            return Some(Read {
                name,
                attribute: None,
            });
        }
        if value.kind() != py::ATTRIBUTE {
            return None;
        }
        let owner = in_parens(value.child_by_field_name(py::FIELD_OBJECT))
            .filter(|owner| owner.kind() == py::IDENTIFIER)?;
        let attribute = value.child_by_field_name(py::FIELD_ATTRIBUTE)?;
        let attribute = Some(text(attribute, self.source)).filter(|text| !text.is_empty())?;
        Some(Read {
            name: self.name(Some(owner))?,
            attribute: Some(attribute),
        })
    }

    /// `_eval_with_header`: what each item of a `with` does.
    pub fn with_items(&mut self, statement: Node<'t>) -> Vec<WithItem> {
        named_children(statement)
            .into_iter()
            .filter(|child| child.kind() != py::BLOCK)
            .flat_map(|child| {
                if child.kind() != py::WITH_CLAUSE {
                    return vec![child];
                }
                let mut items = named_children(child);
                items.retain(|item| item.kind() == py::WITH_ITEM);
                items
            })
            .map(|item| WithItem {
                walrus: self.walrus(Some(item)),
                call: self.entered(item),
                aliases: self.as_names(item),
            })
            .collect()
    }

    /// The function an item calls with arguments (`_with_item_expr` and the
    /// first half of `_is_suppress_call`).
    fn entered(&mut self, item: Node<'t>) -> Option<Read> {
        let mut value = item.child_by_field_name(py::FIELD_VALUE)?;
        if value.kind() == py::AS_PATTERN {
            value = named_children(value)
                .into_iter()
                .find(|child| child.kind() != py::AS_PATTERN_TARGET)?;
        }
        let call = in_parens(Some(value)).filter(|value| value.kind() == py::CALL)?;
        let arguments = call.child_by_field_name(py::FIELD_ARGUMENTS)?;
        first_named(arguments)?;
        self.read(call.child_by_field_name(py::FIELD_FUNCTION))
    }

    /// `_tombstone_with_aliases`.
    fn as_names(&mut self, item: Node<'t>) -> Vec<Name> {
        let mut found = Vec::new();
        let mut pending = vec![item];
        while let Some(node) = pending.pop() {
            if node.kind() == py::AS_PATTERN {
                found.extend(self.targets(node.child_by_field_name(py::FIELD_ALIAS)));
            } else if !SCOPED.contains(&node.kind()) {
                pending.extend(named_children(node));
            }
        }
        found
    }

    /// `_tombstone_except_alias`.
    pub fn caught(&mut self, clause: Node<'t>) -> Vec<Name> {
        let caught = clause
            .child_by_field_name(py::FIELD_VALUE)
            .filter(|value| value.kind() == py::AS_PATTERN);
        self.targets(caught.and_then(|value| value.child_by_field_name(py::FIELD_ALIAS)))
    }

    /// `_tombstone_case_captures`: the names the pattern of a `case` binds.
    pub fn captures(&mut self, arm: Node<'t>) -> Vec<Name> {
        let patterns = |node: Node<'t>| {
            let mut found = named_children(node);
            found.retain(|child| child.kind() == py::CASE_PATTERN);
            found
        };
        let mut found = Vec::new();
        let mut pending = patterns(arm);
        while let Some(node) = pending.pop() {
            match node.kind() {
                py::DOTTED_NAME => {
                    // `a.b` is a value the subject is compared with.
                    if node.named_child_count() == 1 {
                        found.extend(self.name(Some(node)));
                    }
                }
                py::AS_PATTERN => {
                    // The name after a pattern's `as` has no field.
                    for child in named_children(node) {
                        if child.kind() == py::IDENTIFIER {
                            found.extend(self.name(Some(child)));
                        }
                    }
                    pending.extend(named_children(node));
                }
                py::CLASS_PATTERN => pending.extend(patterns(node)),
                py::SPLAT_PATTERN => found.extend(self.name(first_named(node))),
                _ => pending.extend(named_children(node)),
            }
        }
        found
    }

    /// `_collect_written_names`: every name a loop's body writes but by an
    /// import, and the import statements in it.
    pub fn written(&mut self, body: Node<'t>) -> (Vec<Name>, Vec<Node<'t>>) {
        let (mut found, mut imports) = (Vec::new(), Vec::new());
        let mut pending = vec![body];
        while let Some(node) = pending.pop() {
            if SCOPED.contains(&node.kind()) {
                found.extend(self.field_name(node, py::FIELD_NAME));
                continue;
            }
            match node.kind() {
                py::IMPORT_STATEMENT | py::IMPORT_FROM_STATEMENT => imports.push(node),
                py::DELETE_STATEMENT => {
                    for child in named_children(node) {
                        found.extend(self.targets(Some(child)));
                    }
                }
                py::NAMED_EXPRESSION => found.extend(self.field_name(node, py::FIELD_NAME)),
                py::AS_PATTERN => {
                    found.extend(self.targets(node.child_by_field_name(py::FIELD_ALIAS)));
                }
                kind if LEFT_WRITERS.contains(&kind) => {
                    found.extend(self.targets(node.child_by_field_name(py::FIELD_LEFT)));
                }
                _ => {}
            }
            pending.extend(named_children(node));
        }
        (found, imports)
    }
}

impl Path {
    pub fn forget(&mut self, forgotten: &[Name], names: &mut Names) {
        for name in forgotten {
            self.bind(*name, Held::Unknown, names);
        }
    }

    pub fn write(&mut self, writes: &[Write], names: &mut Names) {
        for write in writes {
            match write {
                Write::Forget(forgotten) => self.forget(forgotten, names),
                Write::Assign(targets) => {
                    let read = |target: &Target| {
                        let (name, read) = target.alias.as_ref()?;
                        Some((*name, self.read(read, names)?))
                    };
                    let held: Vec<Option<(Name, Held)>> = targets.iter().map(read).collect();
                    for (target, held) in targets.iter().zip(held) {
                        match held {
                            Some((name, held)) => self.bind(name, held, names),
                            None => self.forget(&target.names, names),
                        }
                    }
                }
            }
        }
    }

    /// What `read` gives on this way; None where that is not known.
    fn read(&self, read: &Read, names: &mut Names) -> Option<Held> {
        let base = self.name_read(read.name, names)?;
        let Some(attribute) = &read.attribute else {
            return Some(base);
        };
        match base {
            Held::Unknown => None,
            Held::Target(target) => Some(Held::Target(names.dotted(Some(target), attribute))),
            Held::Late(late) => {
                let late = names.late_read(late).clone();
                let attribute: Dotted = names.dotted(late.attribute, attribute);
                Some(names.late(LateRead {
                    attribute: Some(attribute),
                    ..late
                }))
            }
        }
    }

    /// `_resolve_identifier_rhs`.
    fn name_read(&self, name: Name, names: &mut Names) -> Option<Held> {
        let held = self.get(name);
        let stars = self.stars_after(self.place(name));
        if stars.is_empty() {
            return held.filter(|held| *held != Held::Unknown);
        }
        let any = names.any_star();
        if stars.iter().any(|(_, star)| *star == any) {
            return None;
        }
        let star = |(_, star): &(usize, Name)| Some((*star, self.get(*star)?));
        let own = held.map(|held| (name, held));
        let among = own.into_iter().chain(stars.iter().filter_map(star));
        Some(names.late(LateRead {
            among: among.collect(),
            name,
            attribute: None,
        }))
    }

    /// `_eval_with_header` on this way: whether an item of the `with` is
    /// `contextlib.suppress`, whose body may stop anywhere.
    pub fn enter(&mut self, items: &[WithItem], names: &mut Names) -> bool {
        let mut suppresses = false;
        for item in items {
            self.forget(&item.walrus, names);
            let entered = item.call.as_ref().and_then(|call| self.read(call, names));
            suppresses |= entered.is_some_and(|held| is_suppress(held, names));
            self.forget(&item.aliases, names);
        }
        suppresses
    }
}

/// The second half of `_is_suppress_call`.
fn is_suppress(held: Held, names: &mut Names) -> bool {
    match held {
        Held::Unknown => false,
        Held::Target(_) => held == names.held(&SUPPRESS.join(".")),
        Held::Late(late) => {
            let star = names.number(CONTEXTLIB_STAR);
            let late = names.late_read(late);
            late.attribute.is_none()
                && names.text(late.name) == SUPPRESS[1]
                && late.among.iter().any(|(name, _)| *name == star)
        }
    }
}

/// `case_always_matches` in `codebase_rag/parsers/py/patterns.py`: whether a
/// `case` has no guard and a pattern nothing fails.
pub fn always_matches(arm: Node<'_>) -> bool {
    arm.child_by_field_name(py::FIELD_GUARD).is_none()
        && pattern_of(arm).is_some_and(matches_anything)
}

fn pattern_of(node: Node<'_>) -> Option<Node<'_>> {
    named_children(node)
        .into_iter()
        .find(|child| child.kind() == py::CASE_PATTERN)
}

/// `pattern_irrefutable`: `_`, a name, either of them `as` another, and
/// alternatives that end in one.
fn matches_anything(pattern: Node<'_>) -> bool {
    let mut pattern = pattern;
    loop {
        let inner = match named_children(pattern)[..] {
            [] => return true,
            [child] => child,
            _ => return false,
        };
        match inner.kind() {
            py::DOTTED_NAME => return inner.named_child_count() == 1,
            py::AS_PATTERN => match pattern_of(inner) {
                Some(named) => pattern = named,
                None => return false,
            },
            py::UNION_PATTERN => return ends_in_anything(inner),
            _ => return false,
        }
    }
}

/// `_union_pattern_irrefutable`: `_` is a token without a name there.
fn ends_in_anything(union: Node<'_>) -> bool {
    let last = children(union)
        .into_iter()
        .rev()
        .find(|child| child.is_named() || child.kind() == py::WILDCARD);
    last.is_some_and(|last| {
        last.kind() == py::WILDCARD
            || (last.kind() == py::DOTTED_NAME && last.named_child_count() == 1)
    })
}
