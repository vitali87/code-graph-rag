//! Which bindings of a local reach each call and each read of one body
//! (`codebase_rag/parsers/py/flow_bindings.py`).
//!
//! The type map has one type for a local of the whole body. Here a later
//! binding replaces an earlier one on its path, and the paths are joined where
//! they meet, so a call knows which bindings it can go through. A path that
//! returns, raises, breaks or continues ends there; a loop joins its body with
//! what enters it until nothing changes; a handler may start anywhere in its
//! `try`.

use std::collections::{HashMap, HashSet};
use std::rc::Rc;

use crate::engine::py::runtime::always_matches;
use crate::engine::py::syntax as py;
use crate::engine::py::types::scopes::{COMPREHENSIONS, IMPORTS, NESTED_SCOPES};
use crate::engine::py::types::syntax_node::Syn;

/// What an unpacking target is made of (`_PATTERNS`).
const PATTERNS: [&str; 5] = [
    py::PATTERN_LIST,
    py::TUPLE_PATTERN,
    py::LIST_PATTERN,
    py::TUPLE,
    py::LIST,
];
/// A value whose parts an unpacking hands out one by one (`_SEQUENCES`).
const SEQUENCES: [&str; 3] = [py::EXPRESSION_LIST, py::TUPLE, py::LIST];
const SPLATS: [&str; 2] = [py::LIST_SPLAT_PATTERN, py::LIST_SPLAT];
const DEFINITIONS: [&str; 2] = [py::FUNCTION_DEFINITION, py::CLASS_DEFINITION];
pub const ISINSTANCE: &str = "isinstance";
/// How often a loop's body is followed before its calls are given up
/// (`_MAX_LOOP_ROUNDS`).
const MOST_ROUNDS: usize = 8;
/// How deep statements may nest, as in `runtime`: the walk here is as deep as
/// they are, and CPython refuses a module of more.
const DEEPEST: usize = 100;

/// What binds a name (`BindingKind`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub enum Kind {
    /// What it holds on entry: an argument, or another scope's value.
    Entry,
    /// An assignment or a `:=`, with the value when the target has one of its
    /// own.
    Assign,
    /// A `def` or a `class` of the body.
    Definition,
    /// Something whose value is not followed: an import, a loop, a `with`, an
    /// `except`, `+=`, `del`, or a target no one value belongs to.
    Opaque,
}

#[derive(Clone, Copy, PartialEq)]
pub struct Binding<'f> {
    pub kind: Kind,
    /// Where it stands; None for the value on entry.
    pub site: Option<usize>,
    pub value: Option<Syn<'f>>,
    pub definition: Option<Syn<'f>>,
    /// The class that an `isinstance` test on the way says it is.
    pub narrowed: Option<Syn<'f>>,
}

impl<'f> Binding<'f> {
    fn new(kind: Kind, site: Option<usize>) -> Self {
        Binding {
            kind,
            site,
            value: None,
            definition: None,
            narrowed: None,
        }
    }

    /// Whether it is the value on entry, with no test on the way.
    pub fn is_entry(&self) -> bool {
        self.kind == Kind::Entry && self.narrowed.is_none()
    }
}

/// Some of the body's bindings, by their numbers in order.
type Set = Rc<[usize]>;
/// The number of the value on entry.
const ENTRY: usize = 0;
/// A binding by what tells it from the others.
type Key = (Kind, Option<usize>, Option<usize>, Option<usize>);

/// What each name may hold at one place, by the name's number; None for one
/// nothing has bound on the way.
#[derive(Clone, Default)]
struct State(Vec<Option<Set>>);

impl State {
    fn get(&self, name: usize) -> Option<&Set> {
        self.0.get(name)?.as_ref()
    }

    fn set(&mut self, name: usize, held: Option<Set>) {
        if self.0.len() <= name {
            self.0.resize(name + 1, None);
        }
        self.0[name] = held;
    }

    /// `_merge`: what each name holds where the two paths meet. A name one of
    /// them did not bind has its value on entry there.
    fn join(mut self, other: &State) -> State {
        if self.0.len() < other.0.len() {
            self.0.resize(other.0.len(), None);
        }
        for (name, held) in self.0.iter_mut().enumerate() {
            let other = other.get(name);
            match (&held, other) {
                (None, None) => {}
                (Some(one), Some(two)) if one == two => {}
                (Some(one), Some(two)) => *held = Some(union(one, two)),
                (Some(one), None) | (None, Some(one)) => *held = Some(union(one, &[ENTRY])),
            }
        }
        self
    }

    fn is_same(&self, other: &State) -> bool {
        let count = self.0.len().max(other.0.len());
        (0..count).all(|name| self.get(name) == other.get(name))
    }
}

fn union(one: &[usize], two: &[usize]) -> Set {
    let mut held: Vec<usize> = one.iter().chain(two).copied().collect();
    held.sort_unstable();
    held.dedup();
    held.into()
}

/// What two paths leave, of which each may have ended.
fn join(one: Option<State>, two: Option<State>) -> Option<State> {
    match (one, two) {
        (Some(one), Some(two)) => Some(one.join(&two)),
        (one, two) => one.or(two),
    }
}

/// The paths out of the loop around a statement.
#[derive(Default)]
struct Loop {
    breaks: Vec<State>,
    continues: Vec<State>,
}

/// One step of an expression's walk.
enum Step<'f> {
    Evaluate(Syn<'f>),
    /// Note what reaches the call's base name.
    Record(Syn<'f>),
    /// Bind the name of a `:=`.
    Bind(Syn<'f>),
    /// The right side of `and` or `or`, which may not run.
    Maybe(Syn<'f>),
    /// One of the two values of `a if c else b`.
    Either(Syn<'f>),
    /// The path that did not run what was before this step.
    Join(State),
    /// The other value of `a if c else b`, from the state after `c`.
    Other(Syn<'f>, State),
    /// Leave a comprehension: its own names are what they were before.
    Leave(State, HashSet<usize>),
}

/// What reaches each call and each read of one body, and the walk that finds
/// it (`FlowBindings`).
pub struct Flow<'f> {
    bindings: Vec<Binding<'f>>,
    numbers: HashMap<Key, usize>,
    names: HashMap<String, usize>,
    /// Where each name is bound, by its number.
    sites: Vec<HashSet<usize>>,
    /// The names that are another scope's.
    escaped: HashSet<String>,
    calls: HashMap<usize, Set>,
    reads: HashMap<usize, Set>,
    /// The reads some path reaches with the name still unbound.
    unbound: HashSet<usize>,
    unsettled: HashSet<usize>,
    loops: Vec<Loop>,
    depth: usize,
}

impl<'f> Flow<'f> {
    /// `FlowBindings.of`: of a module, or of the body of a def or a class.
    pub fn new(caller: Syn<'f>) -> Self {
        let own = caller.one_of(&DEFINITIONS);
        let body = own.then(|| caller.field(py::FIELD_BODY)).flatten();
        let body = body.unwrap_or(caller);
        let mut flow = Flow {
            bindings: vec![Binding::new(Kind::Entry, None)],
            numbers: HashMap::from([((Kind::Entry, None, None, None), ENTRY)]),
            names: HashMap::new(),
            sites: Vec::new(),
            escaped: escaped_names(body),
            calls: HashMap::new(),
            reads: HashMap::new(),
            unbound: HashSet::new(),
            unsettled: HashSet::new(),
            loops: Vec::new(),
            depth: 0,
        };
        flow.block(body, State::default());
        flow
    }

    fn sites_of(&self, name: &str) -> usize {
        let number = self.names.get(name);
        number.map_or(0, |number| self.sites[*number].len())
    }

    /// Whether the body binds `name`.
    pub fn tracks(&self, name: &str) -> bool {
        self.sites_of(name) > 0
    }

    /// Whether it binds it at two places or more.
    pub fn rebinds(&self, name: &str) -> bool {
        self.sites_of(name) > 1
    }

    /// Those of `table` at `site`, in the order of their places.
    fn held(&self, table: &HashMap<usize, Set>, site: usize) -> Option<Vec<Binding<'f>>> {
        if self.unsettled.contains(&site) {
            return None;
        }
        let set = table.get(&site)?;
        let mut found: Vec<Binding<'f>> = set.iter().map(|id| self.bindings[*id]).collect();
        found.sort_by_key(|binding| binding.site);
        Some(found)
    }

    /// The bindings of a call's base name that reach it; None for a call this
    /// does not decide.
    pub fn at(&self, call: Syn<'f>) -> Option<Vec<Binding<'f>>> {
        self.held(&self.calls, call.start())
    }

    /// The bindings a read of a name sees: what `b` holds in `a = b`.
    pub fn name_at(&self, name: Syn<'f>) -> Option<Vec<Binding<'f>>> {
        self.held(&self.reads, name.start())
    }

    /// The same with the value on entry, where a path comes with that; None
    /// where nothing followed the name.
    pub fn reads(&self, name: Syn<'f>) -> Option<Vec<Binding<'f>>> {
        let site = name.start();
        if self.unsettled.contains(&site) {
            return None;
        }
        let mut found = self.name_at(name).unwrap_or_default();
        let entry = self.bindings[ENTRY];
        if self.unbound.contains(&site) && !found.contains(&entry) {
            found.insert(0, entry);
        }
        (!found.is_empty()).then_some(found)
    }

    fn name(&mut self, name: &str) -> usize {
        if let Some(number) = self.names.get(name) {
            return *number;
        }
        let number = self.names.len();
        self.names.insert(name.to_owned(), number);
        self.sites.push(HashSet::new());
        number
    }

    fn number(&mut self, binding: Binding<'f>) -> usize {
        let key = (
            binding.kind,
            binding.site,
            binding.value.map(Syn::id),
            binding.narrowed.map(Syn::id),
        );
        *self.numbers.entry(key).or_insert_with(|| {
            self.bindings.push(binding);
            self.bindings.len() - 1
        })
    }

    /// `_set`: `name` holds what `binding` gives it, and nothing else.
    fn set(&mut self, state: &mut State, name: &str, binding: Binding<'f>) {
        if name.is_empty() || self.escaped.contains(name) {
            return;
        }
        let name = self.name(name);
        self.sites[name].extend(binding.site);
        let number = self.number(binding);
        state.set(name, Some([number].into()));
    }

    /// The statements of `node`, one after another, until the path ends.
    fn block(&mut self, node: Syn<'f>, state: State) -> Option<State> {
        let mut state = Some(state);
        for statement in node.named() {
            let Some(before) = state else { break };
            state = self.statement(statement, before);
        }
        state
    }

    /// `_body`: the block a field holds, where it holds one and a path comes
    /// there.
    fn body(&mut self, node: Option<Syn<'f>>, state: Option<State>) -> Option<State> {
        match node {
            Some(node) => self.block(node, state?),
            None => state,
        }
    }

    fn statement(&mut self, node: Syn<'f>, state: State) -> Option<State> {
        if self.depth == DEEPEST {
            return Some(state);
        }
        self.depth += 1;
        let after = self.run(node, state);
        self.depth -= 1;
        after
    }

    /// `_statement`: what a statement leaves; None where the path ends.
    fn run(&mut self, node: Syn<'f>, mut state: State) -> Option<State> {
        match node.kind() {
            py::EXPRESSION_STATEMENT => {
                for child in node.named() {
                    self.expression_statement(child, &mut state);
                }
            }
            py::IF_STATEMENT => return self.choice(node, state),
            py::FOR_STATEMENT | py::WHILE_STATEMENT => return self.repeat(node, state),
            py::TRY_STATEMENT => return self.attempt(node, state),
            py::WITH_STATEMENT => return self.with(node, state),
            py::MATCH_STATEMENT => return self.cases(node, state),
            py::RETURN_STATEMENT | py::RAISE_STATEMENT => {
                self.expressions(node, &mut state);
                return None;
            }
            py::BREAK_STATEMENT => {
                if let Some(around) = self.loops.last_mut() {
                    around.breaks.push(state);
                }
                return None;
            }
            py::CONTINUE_STATEMENT => {
                if let Some(around) = self.loops.last_mut() {
                    around.continues.push(state);
                }
                return None;
            }
            py::DECORATED_DEFINITION => {
                for child in node.named() {
                    if child.is(py::DECORATOR) {
                        self.expression(Some(child), &mut state);
                    } else {
                        self.definition(child, &mut state);
                    }
                }
            }
            py::FUNCTION_DEFINITION | py::CLASS_DEFINITION => self.definition(node, &mut state),
            py::DELETE_STATEMENT => self.opaque(node, &mut state),
            kind if IMPORTS.contains(&kind) => self.opaque(node, &mut state),
            _ => self.expressions(node, &mut state),
        }
        Some(state)
    }

    fn definition(&mut self, node: Syn<'f>, state: &mut State) {
        let Some(name) = node.name() else { return };
        let binding = Binding {
            definition: Some(node),
            ..Binding::new(Kind::Definition, Some(node.start()))
        };
        self.set(state, &name, binding);
    }

    fn expression_statement(&mut self, node: Syn<'f>, state: &mut State) {
        match node.kind() {
            py::ASSIGNMENT => self.assignment(node, state),
            py::AUGMENTED_ASSIGNMENT => {
                self.expression(node.field(py::FIELD_RIGHT), state);
                self.bind_opaque(node.field(py::FIELD_LEFT), None, state);
            }
            _ => self.expression(Some(node), state),
        }
    }

    /// `_assign`: each target of `a = b = value` gets the one value.
    fn assignment(&mut self, node: Syn<'f>, state: &mut State) {
        let mut targets = Vec::new();
        let mut value = Some(node);
        while let Some(chained) = value.filter(|value| value.is(py::ASSIGNMENT)) {
            targets.extend(chained.field(py::FIELD_LEFT));
            value = chained.field(py::FIELD_RIGHT);
        }
        self.expression(value, state);
        for target in targets {
            self.bind(target, value, state);
        }
    }

    fn bind(&mut self, target: Syn<'f>, value: Option<Syn<'f>>, state: &mut State) {
        let mut pending = vec![(target, value)];
        while let Some((target, value)) = pending.pop() {
            if target.is(py::IDENTIFIER) {
                let binding = Binding {
                    value,
                    ..Binding::new(Kind::Assign, Some(target.start()))
                };
                self.set(state, &target.text(), binding);
            } else if target.one_of(&PATTERNS) {
                let targets = target.named();
                let parts = value.filter(|value| value.one_of(&SEQUENCES));
                let values = paired(&targets, &parts.map(Syn::named).unwrap_or_default());
                pending.extend(targets.into_iter().zip(values).rev());
            } else if target.one_of(&SPLATS) {
                self.bind_opaque(Some(target), None, state);
            } else {
                // `obj.attr = v` binds no local, but its parts may call.
                self.expression(Some(target), state);
            }
        }
    }

    /// `_bind_opaque`: `source` is the loop the target takes its values from.
    fn bind_opaque(&mut self, target: Option<Syn<'f>>, source: Option<Syn<'f>>, state: &mut State) {
        let Some(target) = target else { return };
        let binding = Binding {
            value: source,
            ..Binding::new(Kind::Opaque, Some(target.start()))
        };
        for name in identifiers(target) {
            self.set(state, &name.text(), binding);
        }
    }

    /// An import, or a `del`.
    fn opaque(&mut self, node: Syn<'f>, state: &mut State) {
        let binding = Binding::new(Kind::Opaque, Some(node.start()));
        for child in node.named() {
            let alias = match child.kind() {
                py::ALIASED_IMPORT => child.field(py::FIELD_ALIAS),
                py::DOTTED_NAME => child.first(),
                _ => None,
            };
            for name in identifiers(child).into_iter().chain(alias) {
                self.set(state, &name.text(), binding);
            }
        }
    }

    /// `_branches`: the states where the condition holds and where it does
    /// not. The test is kept beside the value it is about: a write replaces
    /// both, and where paths meet only a test all of them passed says anything.
    fn branches(&mut self, node: Syn<'f>, mut state: State) -> (State, State) {
        let condition = node.field(py::FIELD_CONDITION);
        self.expression(condition, &mut state);
        let inverted = condition.is_some_and(|condition| condition.is(py::NOT_OPERATOR));
        let test = condition.and_then(|test| if inverted { test.first() } else { Some(test) });
        let Some((subject, class)) = test.and_then(tested) else {
            return (state.clone(), state);
        };
        let name = subject.text();
        if name.is_empty() || self.escaped.contains(name.as_ref()) {
            return (state.clone(), state);
        }
        let name = self.name(&name);
        let held = state.get(name).cloned().unwrap_or_else(|| [ENTRY].into());
        let narrowed = held.iter().map(|id| {
            let binding = Binding {
                narrowed: Some(class),
                ..self.bindings[*id]
            };
            self.number(binding)
        });
        let mut narrowed: Vec<usize> = narrowed.collect();
        narrowed.sort_unstable();
        narrowed.dedup();
        let mut checked = state.clone();
        checked.set(name, Some(narrowed.into()));
        if inverted {
            (state, checked)
        } else {
            (checked, state)
        }
    }

    fn choice(&mut self, node: Syn<'f>, state: State) -> Option<State> {
        let (yes, remaining) = self.branches(node, state);
        let mut remaining = Some(remaining);
        let mut out = self.body(node.field(py::FIELD_CONSEQUENCE), Some(yes));
        for other in node.fields(py::FIELD_ALTERNATIVE) {
            if other.is(py::ELIF_CLAUSE) {
                let Some(before) = remaining.take() else {
                    break;
                };
                let (yes, no) = self.branches(other, before);
                remaining = Some(no);
                let ran = self.body(other.field(py::FIELD_CONSEQUENCE), Some(yes));
                out = join(out, ran);
            } else {
                remaining = self.body(other.field(py::FIELD_BODY), remaining);
                break;
            }
        }
        join(out, remaining)
    }

    fn repeat(&mut self, node: Syn<'f>, mut state: State) -> Option<State> {
        let is_for = node.is(py::FOR_STATEMENT);
        if is_for {
            self.expression(node.field(py::FIELD_RIGHT), &mut state);
        }
        let body = node.field(py::FIELD_BODY);
        let mut head = state;
        let mut out = Loop::default();
        let mut is_settled = false;
        for _ in 0..MOST_ROUNDS {
            self.loops.push(Loop::default());
            let mut entry = head.clone();
            if is_for {
                self.bind_opaque(node.field(py::FIELD_LEFT), Some(node), &mut entry);
            } else {
                self.expression(node.field(py::FIELD_CONDITION), &mut entry);
            }
            let end = self.body(body, Some(entry));
            out = self.loops.pop().unwrap_or_default();
            let back = std::mem::take(&mut out.continues);
            let next = end.into_iter().chain(back);
            let next = next.fold(head.clone(), |next, path| next.join(&path));
            is_settled = next.is_same(&head);
            head = next;
            if is_settled {
                break;
            }
        }
        if !is_settled {
            self.unsettled
                .extend(body.map(calls_in).unwrap_or_default());
        }
        // It may run no time at all. It leaves by its condition or by a
        // `break`, and an `else` runs only where no `break` was taken.
        if !is_for {
            self.expression(node.field(py::FIELD_CONDITION), &mut head);
        }
        let mut exit = Some(head);
        for other in node.fields(py::FIELD_ALTERNATIVE) {
            exit = self.body(other.field(py::FIELD_BODY), exit);
        }
        out.breaks
            .into_iter()
            .fold(exit, |exit, path| join(exit, Some(path)))
    }

    fn attempt(&mut self, node: Syn<'f>, state: State) -> Option<State> {
        // The ways out of the loop around that this `try` takes, counted from
        // before its body: a `finally` runs on each of them first.
        let count = |around: &Loop| (around.breaks.len(), around.continues.len());
        let before = self.loops.last().map(count);
        let (mut normal, handled) = self.tried(node.field(py::FIELD_BODY), state);
        let mut out = None;
        let mut last = None;
        for child in node.named() {
            match child.kind() {
                py::EXCEPT_CLAUSE => {
                    let ran = self.handler(child, handled.clone());
                    out = join(out, ran);
                }
                py::ELSE_CLAUSE => normal = self.body(child.field(py::FIELD_BODY), normal),
                py::FINALLY_CLAUSE => last = Some(child),
                _ => {}
            }
        }
        let out = join(normal, out);
        match last {
            Some(last) => self.finally(last, out, handled, before),
            None => out,
        }
    }

    /// `_try_body`: what a `try`'s body leaves, and what a handler starts
    /// from, which is any state the body goes through.
    fn tried(&mut self, body: Option<Syn<'f>>, state: State) -> (Option<State>, State) {
        let mut seen = state.clone();
        let mut state = Some(state);
        for statement in body.map(Syn::named).unwrap_or_default() {
            let Some(before) = state else { break };
            state = self.statement(statement, before);
            if let Some(after) = &state {
                seen = seen.join(after);
            }
        }
        (state, seen)
    }

    fn handler(&mut self, clause: Syn<'f>, mut state: State) -> Option<State> {
        for part in clause.named() {
            if part.is(py::BLOCK) {
                return self.block(part, state);
            }
            self.expression(Some(part), &mut state);
            self.bind_as(part, &mut state);
        }
        None
    }

    fn finally(
        &mut self,
        clause: Syn<'f>,
        out: Option<State>,
        handled: State,
        before: Option<(usize, usize)>,
    ) -> Option<State> {
        let block = clause.named().into_iter().find(|part| part.is(py::BLOCK));
        let ends = out.is_none();
        let start = join(out, Some(handled));
        let ran = self.body(block, start);
        if let Some((breaks, continues)) = before {
            self.exits_through(block, |around| &mut around.breaks, breaks);
            self.exits_through(block, |around| &mut around.continues, continues);
        }
        if ends {
            None
        } else {
            ran
        }
    }

    /// `_through`: the ways out of the loop around from the `from`th on, each
    /// as the `finally` block leaves it.
    fn exits_through(
        &mut self,
        block: Option<Syn<'f>>,
        exits: impl Fn(&mut Loop) -> &mut Vec<State>,
        from: usize,
    ) {
        let Some(around) = self.loops.last_mut() else {
            return;
        };
        let taken = exits(around)[from..].to_vec().into_iter();
        let left = taken.filter_map(|state| self.body(block, Some(state)));
        let left: Vec<State> = left.collect();
        if let Some(around) = self.loops.last_mut() {
            let exits = exits(around);
            exits.truncate(from);
            exits.extend(left);
        }
    }

    /// `_bind_opaque_as`: the names of `… as name`.
    fn bind_as(&mut self, node: Syn<'f>, state: &mut State) {
        if !node.is(py::AS_PATTERN) {
            return;
        }
        let targets = node.named().into_iter();
        for target in targets.filter(|part| part.is(py::AS_PATTERN_TARGET)) {
            for name in target.named() {
                self.bind_opaque(Some(name), None, state);
            }
        }
    }

    fn with(&mut self, node: Syn<'f>, mut state: State) -> Option<State> {
        let mut body = None;
        for child in node.named() {
            if child.is(py::BLOCK) {
                body = Some(child);
                continue;
            }
            for item in with_items(child) {
                let value = item.field(py::FIELD_VALUE);
                self.expression(value, &mut state);
                if let Some(value) = value {
                    self.bind_as(value, &mut state);
                }
            }
        }
        self.body(body, Some(state))
    }

    fn cases(&mut self, node: Syn<'f>, mut state: State) -> Option<State> {
        self.expression(node.field(py::FIELD_SUBJECT), &mut state);
        let cases = node.field(py::FIELD_BODY).map(Syn::named);
        let mut out = None;
        // Where no case has run yet: each one before may have bound its names
        // and called in its guard before it failed.
        let mut missed = state;
        for case in cases.unwrap_or_default() {
            if !case.is(py::CASE_CLAUSE) {
                continue;
            }
            let start = self.case_start(case, missed.clone());
            let ran = self.body(case.field(py::FIELD_CONSEQUENCE), Some(start.clone()));
            out = join(out, ran);
            if always_matches(case.node) {
                return out;
            }
            missed = missed.join(&start);
        }
        join(out, Some(missed))
    }

    /// `_case_start`: what a case's body starts from.
    fn case_start(&mut self, case: Syn<'f>, mut state: State) -> State {
        let parts = case.named().into_iter();
        for pattern in parts.filter(|part| part.is(py::CASE_PATTERN)) {
            let binding = Binding::new(Kind::Opaque, Some(pattern.start()));
            for name in captures(pattern) {
                self.set(&mut state, &name.text(), binding);
            }
        }
        self.expression(case.field(py::FIELD_GUARD), &mut state);
        state
    }

    fn expressions(&mut self, node: Syn<'f>, state: &mut State) {
        for part in node.named() {
            self.expression(Some(part), state);
        }
    }

    /// `_expression`: go through an expression in the order it runs.
    fn expression(&mut self, node: Option<Syn<'f>>, state: &mut State) {
        let Some(node) = node else { return };
        let mut work = vec![Step::Evaluate(node)];
        while let Some(step) = work.pop() {
            match step {
                Step::Evaluate(node) if node.one_of(&NESTED_SCOPES) => {}
                Step::Evaluate(node) => self.evaluate(node, state, &mut work),
                Step::Record(call) => self.record(call, state),
                Step::Bind(walrus) => {
                    if let Some(name) = walrus.field(py::FIELD_NAME) {
                        self.bind(name, walrus.field(py::FIELD_VALUE), state);
                    }
                }
                Step::Maybe(node) => {
                    work.push(Step::Join(state.clone()));
                    work.push(Step::Evaluate(node));
                }
                Step::Either(node) => {
                    let values = node.named();
                    work.push(Step::Other(values[2], state.clone()));
                    work.push(Step::Evaluate(values[0]));
                }
                Step::Join(other) => *state = std::mem::take(state).join(&other),
                Step::Other(node, start) => {
                    work.push(Step::Join(std::mem::replace(state, start)));
                    work.push(Step::Evaluate(node));
                }
                Step::Leave(before, own) => leave(&before, state, &own),
            }
        }
    }

    fn evaluate(&mut self, node: Syn<'f>, state: &mut State, work: &mut Vec<Step<'f>>) {
        match node.kind() {
            py::IDENTIFIER => self.read(node, state),
            py::NAMED_EXPRESSION => {
                work.push(Step::Bind(node));
                work.extend(node.field(py::FIELD_VALUE).map(Step::Evaluate));
            }
            py::BOOLEAN_OPERATOR => {
                // The right side may not run.
                let right = node.field(py::FIELD_RIGHT);
                work.extend(right.map(Step::Maybe));
                work.extend(node.field(py::FIELD_LEFT).map(Step::Evaluate));
            }
            py::CONDITIONAL_EXPRESSION if node.node.named_child_count() == 3 => {
                work.push(Step::Either(node));
                work.push(Step::Evaluate(node.named()[1]));
            }
            py::CALL => {
                // What is called, the call itself, then its arguments.
                work.extend(node.field(py::FIELD_ARGUMENTS).map(Step::Evaluate));
                work.push(Step::Record(node));
                work.extend(node.field(py::FIELD_FUNCTION).map(Step::Evaluate));
            }
            kind => {
                if COMPREHENSIONS.contains(&kind) {
                    self.enter(node, state, work);
                }
                work.extend(node.named().into_iter().rev().map(Step::Evaluate));
            }
        }
    }

    fn read(&mut self, node: Syn<'f>, state: &State) {
        let number = self.names.get(node.text().as_ref());
        match number.and_then(|number| state.get(*number)) {
            Some(held) => add(&mut self.reads, node.start(), held),
            None => {
                self.unbound.insert(node.start());
            }
        }
    }

    fn record(&mut self, call: Syn<'f>, state: &State) {
        let base = call_base(call);
        let number = base.and_then(|base| self.names.get(base.text().as_ref()));
        if let Some(held) = number.and_then(|number| state.get(*number)) {
            add(&mut self.calls, call.start(), held);
        }
    }

    /// `_comprehension`: its targets are its own, and hide the body's names
    /// in it. A `:=` in it binds the body's, on a path that may not run.
    fn enter(&mut self, node: Syn<'f>, state: &mut State, work: &mut Vec<Step<'f>>) {
        let clauses = node.named().into_iter();
        let clauses = clauses.filter(|child| child.is(py::FOR_IN_CLAUSE));
        let targets = clauses.filter_map(|clause| clause.field(py::FIELD_LEFT));
        let own = targets.flat_map(identifiers);
        let own: HashSet<usize> = own.map(|name| self.name(&name.text())).collect();
        work.push(Step::Leave(state.clone(), own.clone()));
        for name in own {
            state.set(name, None);
        }
    }
}

/// `_add`: a node is walked once for each path to it, and what reaches it on
/// any reaches it.
fn add(table: &mut HashMap<usize, Set>, site: usize, held: &Set) {
    table
        .entry(site)
        .and_modify(|known| {
            if known != held {
                *known = union(known, held);
            }
        })
        .or_insert_with(|| held.clone());
}

/// `_leave_comprehension`: it may have run no time, so what it bound in the
/// body joins what was before; its own names are as they were.
fn leave(before: &State, state: &mut State, own: &HashSet<usize>) {
    *state = std::mem::take(state).join(before);
    for name in own {
        state.set(*name, before.get(*name).cloned());
    }
}

/// `call_base`: the name a call goes through: `f` in `f()`, `a` in `a.b.c()`.
pub fn call_base(call: Syn<'_>) -> Option<Syn<'_>> {
    let mut called = call.field(py::FIELD_FUNCTION)?;
    while called.is(py::ATTRIBUTE) {
        called = called.field(py::FIELD_OBJECT)?;
    }
    called.is(py::IDENTIFIER).then_some(called)
}

/// What `isinstance(name, Class)` is about, and the class it names.
fn tested(test: Syn<'_>) -> Option<(Syn<'_>, Syn<'_>)> {
    if !test.is(py::CALL) || !test.field(py::FIELD_FUNCTION)?.spells(ISINSTANCE) {
        return None;
    }
    let arguments = test.field(py::FIELD_ARGUMENTS)?.named();
    let &[subject, class] = arguments.as_slice() else {
        return None;
    };
    subject.is(py::IDENTIFIER).then_some((subject, class))
}

/// `_escaped_names`: those the body says are another scope's. A call may bind
/// them anew there.
fn escaped_names(body: Syn<'_>) -> HashSet<String> {
    let mut names = HashSet::new();
    let mut pending = body.children();
    while let Some(node) = pending.pop() {
        if node.one_of(&[py::GLOBAL_STATEMENT, py::NONLOCAL_STATEMENT]) {
            names.extend(
                node.named()
                    .into_iter()
                    .map(|name| name.text().into_owned()),
            );
        } else if !node.one_of(&NESTED_SCOPES) {
            pending.extend(node.children());
        }
    }
    names
}

/// `_identifiers`: the names a target binds.
fn identifiers(target: Syn<'_>) -> Vec<Syn<'_>> {
    let mut names = Vec::new();
    let mut pending = vec![target];
    while let Some(node) = pending.pop() {
        if node.is(py::IDENTIFIER) {
            names.push(node);
        } else if node.one_of(&PATTERNS) || node.one_of(&SPLATS) {
            pending.extend(node.named());
        }
    }
    names
}

/// `_pair`: the value each target of an unpacking gets, None where that cannot
/// be told. What stands before a starred target takes the first values, what
/// stands after it the last.
fn paired<'f>(targets: &[Syn<'f>], values: &[Syn<'f>]) -> Vec<Option<Syn<'f>>> {
    let unknown = vec![None; targets.len()];
    let is_splat = |node: &Syn<'f>| node.one_of(&SPLATS);
    if values.iter().any(is_splat) {
        return unknown;
    }
    let star = targets.iter().position(is_splat);
    let Some(star) = star else {
        let fits = values.len() == targets.len();
        return if fits {
            values.iter().copied().map(Some).collect()
        } else {
            unknown
        };
    };
    let after = targets.len() - star - 1;
    if targets[star + 1..].iter().any(is_splat) || values.len() < star + after {
        return unknown;
    }
    let first = values[..star].iter().copied().map(Some);
    let last = values[values.len() - after..].iter().copied().map(Some);
    first.chain([None]).chain(last).collect()
}

fn with_items(node: Syn<'_>) -> Vec<Syn<'_>> {
    let mut items = Vec::new();
    let mut pending = vec![node];
    while let Some(node) = pending.pop() {
        if node.is(py::WITH_ITEM) {
            items.push(node);
        } else {
            pending.extend(node.named().into_iter().rev());
        }
    }
    items
}

/// `_pattern_captures`.
fn captures(pattern: Syn<'_>) -> Vec<Syn<'_>> {
    let mut names = Vec::new();
    let mut pending = vec![(pattern, false)];
    while let Some((node, may_capture)) = pending.pop() {
        if may_capture && node.is(py::IDENTIFIER) {
            names.push(node);
        }
        let captures = node.one_of(&[py::CASE_PATTERN, py::AS_PATTERN]);
        pending.extend(node.named().into_iter().map(|child| (child, captures)));
    }
    names
}

/// `_calls_in`: where the calls of a loop's body stand.
fn calls_in(body: Syn<'_>) -> Vec<usize> {
    let mut found = Vec::new();
    let mut pending = vec![body];
    while let Some(node) = pending.pop() {
        if node.one_of(&NESTED_SCOPES) {
            continue;
        }
        if node.is(py::CALL) {
            found.push(node.start());
        }
        pending.extend(node.named());
    }
    found
}
