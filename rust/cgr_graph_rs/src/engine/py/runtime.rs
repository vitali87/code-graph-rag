//! What a Python module's names hold once it has run
//! (`eval_python_runtime_exports` in
//! `codebase_rag/parsers/python_runtime_exports.py`): its statements followed
//! in order, each way through its `if`s, loops, `try`s and `match`es by
//! itself until the ways meet.
//!
//! On each way a name holds what an import binds it to, nothing known once
//! another statement takes it, or, where a star import above it may have
//! taken a name it was bound to, what that name held then. The star imports
//! keep their place among the names, as one takes the names above it and not
//! those below.

pub mod paths;
mod writes;

use std::collections::HashMap;
use std::rc::Rc;

use tree_sitter::Node;

use super::bindings::{Bound, BoundByStart};
use super::guards::Guards;
use super::syntax as py;
use crate::engine::go::extract::named_children;
use paths::{are_same, Held, Name, Names, Path, Ways};
pub use writes::always_matches;
use writes::Reader;

/// How often a loop's body is followed before what it writes is given up
/// (`_MAX_LOOP_ITERS`).
const MOST_ROUNDS: usize = 8;
/// How deep the exits of a `finally` in a `finally` are followed one by one
/// (`_MAX_FINALLY_SPLIT_DEPTH`).
const MOST_SPLITS: usize = 3;
/// How deep statements may nest: the walk here is as deep as they are.
/// CPython refuses a module of more levels of indentation, and Python's walk
/// hits its recursion limit at twice as many.
const DEEPEST: usize = 100;
/// Statements an exception does not leave before they have run
/// (`_NO_PRE_ABORT_STMTS`).
const CANNOT_RAISE_FIRST: [&str; 4] = [
    py::TRY_STATEMENT,
    py::BREAK_STATEMENT,
    py::CONTINUE_STATEMENT,
    py::PASS_STATEMENT,
];

/// What a name holds in the end.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Value {
    Unknown,
    Target(String),
    /// The place of a row in `RuntimeExports::late`.
    Late(usize),
}

/// A name read where a star import may have bound it, and what was bound
/// then: its own binding and the star imports after it.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Late {
    pub among: Vec<(String, Value)>,
    pub name: String,
    pub attribute: Option<String>,
}

/// What a module's names hold once it has run, on each way through it that
/// is told apart (`PythonRuntimeExports`).
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct RuntimeExports {
    pub paths: Vec<Vec<(String, Value)>>,
    /// The late reads the paths name, each after those it names, in the order
    /// the project index writes them (`_LateReads` in
    /// `codebase_rag/handoff.py`).
    pub late: Vec<Late>,
}

/// Where the ways that do not run on to the next statement go; None where
/// nothing takes them (`_FlowCollectors`).
#[derive(Default)]
struct Exits<'w> {
    raised: Option<&'w mut Ways>,
    breaks: Option<&'w mut Ways>,
    continues: Option<&'w mut Ways>,
}

impl Exits<'_> {
    fn borrowed(&mut self) -> Exits<'_> {
        Exits {
            raised: self.raised.as_deref_mut(),
            breaks: self.breaks.as_deref_mut(),
            continues: self.continues.as_deref_mut(),
        }
    }

    fn get(&mut self, exit: Exit) -> Option<&mut Ways> {
        match exit {
            Exit::Raised => self.raised.as_deref_mut(),
            Exit::Break => self.breaks.as_deref_mut(),
            Exit::Continue => self.continues.as_deref_mut(),
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Exit {
    Raised,
    Break,
    Continue,
}

fn add(exit: Option<&mut Ways>, paths: &[Path]) {
    if let Some(ways) = exit {
        ways.add_all(paths);
    }
}

/// What the names of the module `root` hold once it has run, its import
/// statements binding `bound`. None for one whose statements nest too deep.
pub fn exports<'t>(
    root: Node<'t>,
    source: &'t [u8],
    bound: &BoundByStart,
    guards: &mut Guards<'t>,
) -> Option<RuntimeExports> {
    let mut names = Names::default();
    let imports = bound
        .iter()
        .map(|(start, bound)| {
            let bind = |(name, target): &Bound| (names.number(name), names.held(target));
            (*start, bound.iter().map(bind).collect())
        })
        .collect();
    let mut walk = Walk {
        source,
        imports,
        guards,
        names,
        splits: 0,
        depth: 0,
        too_deep: false,
        loops: 0,
        followed: HashMap::new(),
    };
    let start = vec![Path::default()];
    let paths = walk.statements(root, start, &mut Exits::default());
    (!walk.too_deep).then(|| written_out(&paths, &walk.names))
}

struct Walk<'t, 'w> {
    source: &'t [u8],
    imports: HashMap<(usize, usize), Vec<(Name, Held)>>,
    guards: &'w mut Guards<'t>,
    names: Names,
    /// How many `finally`s around are followed once for each exit.
    splits: usize,
    depth: usize,
    too_deep: bool,
    /// How many loops are around, and what those within them came to.
    loops: usize,
    followed: HashMap<Reached, Rc<Left>>,
}

/// A loop within another and the ways that reach it, each as its names in
/// order: its node, how many `finally`s around it are split, whether
/// something around it catches an exception, the ways. The body of one `with`
/// may be followed both with and without that last.
type Reached = (usize, usize, bool, Vec<Vec<(Name, Held)>>);

/// How ways leave a statement: by running on, and by each exit.
#[derive(Default)]
struct Left {
    on: Vec<Path>,
    raised: Ways,
    breaks: Ways,
    continues: Ways,
}

/// An `if`, `elif` or `else` that may run (`_runtime_if_arms`).
struct Arm<'t> {
    condition: Option<Node<'t>>,
    body: Option<Node<'t>>,
    /// No arm after it runs.
    last: bool,
}

/// `_child_block`.
fn block_of(node: Node<'_>) -> Option<Node<'_>> {
    node.child_by_field_name(py::FIELD_BODY)
        .or_else(|| child_of(node, py::BLOCK))
}

fn child_of<'t>(node: Node<'t>, kind: &str) -> Option<Node<'t>> {
    named_children(node)
        .into_iter()
        .find(|child| child.kind() == kind)
}

/// `_has_bare_except`.
fn catches_all(clause: &Node<'_>) -> bool {
    clause.child_by_field_name(py::FIELD_VALUE).is_none()
        && named_children(*clause)
            .iter()
            .all(|child| child.kind() == py::BLOCK)
}

impl<'t> Walk<'t, '_> {
    fn reader(&mut self) -> Reader<'t, '_> {
        Reader {
            source: self.source,
            names: &mut self.names,
        }
    }

    fn forget(&mut self, forgotten: &[Name], paths: &mut [Path]) {
        for path in paths {
            path.forget(forgotten, &mut self.names);
        }
    }

    fn forget_walrus(&mut self, node: Option<Node<'t>>, paths: &mut [Path]) {
        let bound = self.reader().walrus(node);
        self.forget(&bound, paths);
    }

    fn forget_targets(&mut self, node: Option<Node<'t>>, paths: &mut [Path]) {
        let bound = self.reader().targets(node);
        self.forget(&bound, paths);
    }

    /// `_eval_block`: the ways that reach the end of `block`.
    fn block(
        &mut self,
        block: Option<Node<'t>>,
        paths: Vec<Path>,
        exits: &mut Exits<'_>,
    ) -> Vec<Path> {
        let Some(block) = block.filter(|_| !paths.is_empty()) else {
            return paths;
        };
        self.depth += 1;
        self.too_deep |= self.depth > DEEPEST;
        let paths = if self.too_deep {
            paths
        } else {
            self.statements(block, paths, exits)
        };
        self.depth -= 1;
        paths
    }

    fn statements(
        &mut self,
        block: Node<'t>,
        mut paths: Vec<Path>,
        exits: &mut Exits<'_>,
    ) -> Vec<Path> {
        for statement in named_children(block) {
            if paths.is_empty() || self.too_deep {
                break;
            }
            if !CANNOT_RAISE_FIRST.contains(&statement.kind()) {
                add(exits.get(Exit::Raised), &paths);
            }
            paths = self.statement(statement, paths, exits);
        }
        paths
    }

    fn statement(
        &mut self,
        statement: Node<'t>,
        mut paths: Vec<Path>,
        exits: &mut Exits<'_>,
    ) -> Vec<Path> {
        match statement.kind() {
            py::RAISE_STATEMENT => Vec::new(),
            py::BREAK_STATEMENT => {
                add(exits.get(Exit::Break), &paths);
                Vec::new()
            }
            py::CONTINUE_STATEMENT => {
                add(exits.get(Exit::Continue), &paths);
                Vec::new()
            }
            py::IMPORT_STATEMENT | py::IMPORT_FROM_STATEMENT => {
                self.import(statement, paths, exits)
            }
            py::IF_STATEMENT => self.branches(statement, paths, exits),
            py::TRY_STATEMENT => self.attempt(statement, paths, exits),
            py::WITH_STATEMENT => self.with(statement, paths, exits),
            py::FOR_STATEMENT | py::WHILE_STATEMENT => self.looped(statement, paths, exits),
            py::MATCH_STATEMENT => self.choose(statement, paths, exits),
            _ => {
                let writes = self.reader().writes(statement);
                for path in &mut paths {
                    path.write(&writes, &mut self.names);
                }
                paths
            }
        }
    }

    fn imported(&self, statement: Node<'t>) -> Vec<(Name, Held)> {
        let start = statement.start_position();
        let bound = self.imports.get(&(start.row + 1, start.column));
        bound.cloned().unwrap_or_default()
    }

    /// `_eval_import_statement`.
    fn import(
        &mut self,
        statement: Node<'t>,
        mut paths: Vec<Path>,
        exits: &mut Exits<'_>,
    ) -> Vec<Path> {
        for (at, (name, held)) in self.imported(statement).into_iter().enumerate() {
            if at > 0 {
                add(exits.get(Exit::Raised), &paths);
            }
            for path in &mut paths {
                path.bind(name, held, &mut self.names);
            }
        }
        paths
    }

    fn arms(&mut self, statement: Node<'t>) -> Vec<Arm<'t>> {
        let clause = |node: Node<'t>| {
            let condition = node.child_by_field_name(py::FIELD_CONDITION);
            (condition, node.child_by_field_name(py::FIELD_CONSEQUENCE))
        };
        let rest = named_children(statement).into_iter();
        let clauses = rest.filter_map(|child| match child.kind() {
            py::ELIF_CLAUSE => Some(clause(child)),
            py::ELSE_CLAUSE => Some((None, child.child_by_field_name(py::FIELD_BODY))),
            _ => None,
        });
        let mut arms = Vec::new();
        for (condition, body) in std::iter::once(clause(statement)).chain(clauses) {
            if self.guards.is_false(condition, &[]) {
                continue;
            }
            let last = condition.is_none() || self.guards.is_true(condition, &[]);
            arms.push(Arm {
                condition,
                body,
                last,
            });
            if last {
                break;
            }
        }
        arms
    }

    /// `_eval_if_statement`.
    fn branches(
        &mut self,
        statement: Node<'t>,
        mut paths: Vec<Path>,
        exits: &mut Exits<'_>,
    ) -> Vec<Path> {
        let arms = self.arms(statement);
        match arms[..] {
            [] => return paths,
            [Arm {
                body, last: true, ..
            }] => return self.block(body, paths, exits),
            _ => {}
        }
        let mut ends = Ways::default();
        let mut runs_on = true;
        for arm in arms {
            if !arm.last {
                self.forget_walrus(arm.condition, &mut paths);
            }
            ends.add_all(&self.block(arm.body, paths.clone(), exits));
            runs_on = !arm.last;
        }
        if runs_on {
            ends.add_all(&paths);
        }
        ends.joined(&mut self.names)
    }

    /// `_eval_try_statement`.
    fn attempt(
        &mut self,
        statement: Node<'t>,
        paths: Vec<Path>,
        exits: &mut Exits<'_>,
    ) -> Vec<Path> {
        let finally = child_of(statement, py::FINALLY_CLAUSE).and_then(block_of);
        let Some(finally) = finally else {
            return self.caught(statement, paths, exits);
        };
        let (mut raised, mut breaks, mut continues) =
            (Ways::default(), Ways::default(), Ways::default());
        let mut inner = Exits {
            raised: Some(&mut raised),
            breaks: exits.breaks.is_some().then_some(&mut breaks),
            continues: exits.continues.is_some().then_some(&mut continues),
        };
        let ended = self.caught(statement, paths, &mut inner);
        self.finish(finally, ended, [raised, breaks, continues], exits)
    }

    /// The `try`, `except`s and `else` of a `try`.
    fn caught(
        &mut self,
        statement: Node<'t>,
        paths: Vec<Path>,
        exits: &mut Exits<'_>,
    ) -> Vec<Path> {
        let children = named_children(statement);
        let of = |kind: &'static str| children.iter().filter(move |child| child.kind() == kind);
        let mut raised = Ways::default();
        let mut within = exits.borrowed();
        within.raised = Some(&mut raised);
        let body = statement.child_by_field_name(py::FIELD_BODY);
        let ended = self.block(body, paths, &mut within);
        let raised = raised.joined(&mut self.names);

        let mut ends = Ways::default();
        if !ended.is_empty() {
            let other = of(py::ELSE_CLAUSE).next().copied().and_then(block_of);
            ends.add_all(&self.block(other, ended, exits));
        }
        if !raised.is_empty() {
            for clause in of(py::EXCEPT_CLAUSE) {
                let mut paths = raised.clone();
                let caught = self.reader().caught(*clause);
                self.forget(&caught, &mut paths);
                ends.add_all(&self.block(block_of(*clause), paths, exits));
            }
            if !of(py::EXCEPT_CLAUSE).any(catches_all) {
                add(exits.get(Exit::Raised), &raised);
            }
        }
        ends.joined(&mut self.names)
    }

    /// `_apply_finally`: each exit of a `try` runs the `finally` on its way
    /// out. `ended` are the ways that run on, and `left` those that leave by
    /// each of the exits.
    fn finish(
        &mut self,
        finally: Node<'t>,
        ended: Vec<Path>,
        left: [Ways; 3],
        exits: &mut Exits<'_>,
    ) -> Vec<Path> {
        let outside = [Exit::Raised, Exit::Break, Exit::Continue]
            .into_iter()
            .any(|exit| exits.get(exit).is_some());
        let [raised, breaks, continues] = left;
        // Each list of ways with where it goes, None for on.
        let mut leaving: Vec<(Vec<Path>, Vec<Option<Exit>>)> = Vec::new();
        let mut leave = |paths: Vec<Path>, to: Option<Exit>| {
            if paths.is_empty() {
                return;
            }
            match leaving.iter_mut().find(|(held, _)| are_same(held, &paths)) {
                Some((_, by)) => by.push(to),
                None => leaving.push((paths, vec![to])),
            }
        };
        leave(ended, None);
        leave(breaks.joined(&mut self.names), Some(Exit::Break));
        leave(continues.joined(&mut self.names), Some(Exit::Continue));
        if outside {
            leave(raised.joined(&mut self.names), Some(Exit::Raised));
        }
        if leaving.len() > 1 && self.splits >= MOST_SPLITS {
            let (mut all, mut by) = (Ways::default(), Vec::new());
            for (paths, to) in leaving {
                all.add_all(&paths);
                by.extend(to);
            }
            leaving = vec![(all.joined(&mut self.names), by)];
        }
        let split = usize::from(leaving.len() > 1);
        let mut on = Ways::default();
        for (paths, by) in leaving {
            self.splits += split;
            let ended = self.block(Some(finally), paths, exits);
            self.splits -= split;
            for to in by {
                match to {
                    Some(exit) => add(exits.get(exit), &ended),
                    None => on.add_all(&ended),
                }
            }
        }
        on.joined(&mut self.names)
    }

    /// `_eval_with_statement`.
    fn with(&mut self, statement: Node<'t>, paths: Vec<Path>, exits: &mut Exits<'_>) -> Vec<Path> {
        let items = self.reader().with_items(statement);
        let body = statement.child_by_field_name(py::FIELD_BODY);
        let (mut plain, mut suppressing) = (Vec::new(), Vec::new());
        for mut path in paths {
            if path.enter(&items, &mut self.names) {
                suppressing.push(path);
            } else {
                plain.push(path);
            }
        }
        let mut ends = Ways::default();
        if !plain.is_empty() {
            ends.add_all(&self.block(body, plain, exits));
        }
        if !suppressing.is_empty() {
            let mut raised = Ways::default();
            let mut within = exits.borrowed();
            within.raised = Some(&mut raised);
            ends.add_all(&self.block(body, suppressing.clone(), &mut within));
            if let Some(outer) = exits.get(Exit::Raised) {
                outer.extend(&raised);
            }
            if raised.is_empty() {
                ends.add_all(&suppressing);
            } else {
                ends.extend(&raised);
            }
        }
        ends.joined(&mut self.names)
    }

    /// A loop, followed once for all the rounds of the loops around it that
    /// reach it alike. Each round of a loop follows those in its body for two
    /// rounds or more of their own, so their number would double with every
    /// level.
    fn looped(
        &mut self,
        statement: Node<'t>,
        paths: Vec<Path>,
        exits: &mut Exits<'_>,
    ) -> Vec<Path> {
        if self.loops == 0 {
            return self.repeat(statement, paths, exits);
        }
        let from: Vec<Vec<(Name, Held)>> = paths.iter().map(Path::in_order).collect();
        let caught = exits.raised.is_some();
        let reached = (statement.id(), self.splits, caught, from);
        let left = match self.followed.get(&reached) {
            Some(left) => Rc::clone(left),
            None => {
                let mut left = Left::default();
                let mut within = Exits {
                    raised: caught.then_some(&mut left.raised),
                    breaks: exits.breaks.is_some().then_some(&mut left.breaks),
                    continues: exits.continues.is_some().then_some(&mut left.continues),
                };
                left.on = self.repeat(statement, paths, &mut within);
                let left = Rc::new(left);
                self.followed.insert(reached, Rc::clone(&left));
                left
            }
        };
        for (exit, ways) in [
            (Exit::Raised, &left.raised),
            (Exit::Break, &left.breaks),
            (Exit::Continue, &left.continues),
        ] {
            if let Some(outer) = exits.get(exit) {
                outer.extend(ways);
            }
        }
        left.on.clone()
    }

    /// `_eval_loop_statement`.
    fn repeat(
        &mut self,
        statement: Node<'t>,
        mut paths: Vec<Path>,
        exits: &mut Exits<'_>,
    ) -> Vec<Path> {
        let is_for = statement.kind() == py::FOR_STATEMENT;
        let header = statement.child_by_field_name(if is_for {
            py::FIELD_RIGHT
        } else {
            py::FIELD_CONDITION
        });
        let target = statement
            .child_by_field_name(py::FIELD_LEFT)
            .filter(|_| is_for);
        let body = statement.child_by_field_name(py::FIELD_BODY);

        self.forget_walrus(header, &mut paths);
        let mut breaks = Ways::default();
        let mut settled = false;
        for _ in 0..MOST_ROUNDS {
            let mut round = paths.clone();
            if !is_for {
                self.forget_walrus(header, &mut round);
            }
            self.forget_targets(target, &mut round);
            let mut continues = Ways::default();
            let mut within = Exits {
                raised: exits.raised.as_deref_mut(),
                breaks: Some(&mut breaks),
                continues: Some(&mut continues),
            };
            self.loops += 1;
            let ended = self.block(body, round, &mut within);
            self.loops -= 1;
            let mut ways = Ways::default();
            ways.add_all(&paths);
            ways.add_all(&ended);
            ways.extend(&continues);
            let met = ways.joined(&mut self.names);
            settled = met.len() == paths.len()
                && met.iter().zip(&paths).all(|(met, path)| met.is_same(path));
            if settled || self.too_deep {
                break;
            }
            paths = met;
        }
        if !settled {
            self.give_up(body, &mut paths);
        }
        let other = child_of(statement, py::ELSE_CLAUSE);
        if let Some(other) = other {
            paths = self.block(other.child_by_field_name(py::FIELD_BODY), paths, exits);
        }
        let mut ways = Ways::default();
        ways.add_all(&paths);
        ways.extend(&breaks);
        ways.joined(&mut self.names)
    }

    /// `_invalidate_loop_writes`: what the body of a loop writes that does
    /// not settle is unknown.
    fn give_up(&mut self, body: Option<Node<'t>>, paths: &mut [Path]) {
        let Some(body) = body else {
            return;
        };
        let (mut written, imports) = self.reader().written(body);
        let mut stars = Vec::new();
        for statement in imports {
            let imported = self.imported(statement).into_iter().map(|(name, _)| name);
            let (star, plain): (Vec<Name>, Vec<Name>) =
                imported.partition(|name| self.names.is_star(*name));
            stars.extend(star);
            written.extend(plain);
        }
        let mut forgotten = Vec::new();
        if !stars.is_empty() {
            forgotten.push(self.names.any_star());
        }
        written.sort_by(|left, right| self.names.text(*left).cmp(self.names.text(*right)));
        written.dedup();
        forgotten.extend(written);
        self.forget(&forgotten, paths);
    }

    /// `_eval_match_statement`.
    fn choose(
        &mut self,
        statement: Node<'t>,
        mut paths: Vec<Path>,
        exits: &mut Exits<'_>,
    ) -> Vec<Path> {
        self.forget_walrus(statement.child_by_field_name(py::FIELD_SUBJECT), &mut paths);
        let Some(body) = statement.child_by_field_name(py::FIELD_BODY) else {
            return paths;
        };
        let mut ends = Ways::default();
        let mut runs_on = true;
        for arm in named_children(body) {
            if arm.kind() != py::CASE_CLAUSE {
                continue;
            }
            let mut within = paths.clone();
            let captures = self.reader().captures(arm);
            self.forget(&captures, &mut within);
            let consequence = arm.child_by_field_name(py::FIELD_CONSEQUENCE);
            ends.add_all(&self.block(consequence, within, exits));
            if always_matches(arm) {
                runs_on = false;
                break;
            }
        }
        if runs_on {
            ends.add_all(&paths);
        }
        ends.joined(&mut self.names)
    }
}

/// The paths with their names and values as text, and the late reads they
/// name, numbered as `_LateReads` in `codebase_rag/handoff.py` does.
fn written_out(paths: &[Path], names: &Names) -> RuntimeExports {
    let mut out = RuntimeExports::default();
    let mut numbers: HashMap<usize, usize> = HashMap::new();
    for path in paths {
        let mut row = Vec::new();
        for (name, held) in path.in_order() {
            let mut pending: Vec<usize> = late_of(held).into_iter().collect();
            while let Some(late) = pending.last().copied() {
                let read = names.late_read(late);
                let unread = read.among.iter().filter_map(|(_, held)| late_of(*held));
                let unread: Vec<usize> =
                    unread.filter(|late| !numbers.contains_key(late)).collect();
                if !unread.is_empty() {
                    pending.extend(unread);
                    continue;
                }
                pending.pop();
                if numbers.contains_key(&late) {
                    continue;
                }
                let among = read.among.iter();
                let value = |(name, held): &(Name, Held)| {
                    (
                        names.text(*name).to_owned(),
                        value_of(*held, names, &numbers),
                    )
                };
                let row = Late {
                    among: among.map(value).collect(),
                    name: names.text(read.name).to_owned(),
                    attribute: read.attribute.map(|dotted| names.dotted_text(dotted)),
                };
                numbers.insert(late, out.late.len());
                out.late.push(row);
            }
            row.push((names.text(name).to_owned(), value_of(held, names, &numbers)));
        }
        out.paths.push(row);
    }
    if out.paths.is_empty() {
        // No way reaches the module's end.
        out.paths.push(Vec::new());
    }
    out
}

fn late_of(held: Held) -> Option<usize> {
    match held {
        Held::Late(late) => Some(late),
        _ => None,
    }
}

fn value_of(held: Held, names: &Names, numbers: &HashMap<usize, usize>) -> Value {
    match held {
        Held::Unknown => Value::Unknown,
        Held::Target(target) => Value::Target(names.dotted_text(target)),
        // Every late read was numbered before what names it.
        Held::Late(late) => numbers
            .get(&late)
            .map_or(Value::Unknown, |number| Value::Late(*number)),
    }
}

#[cfg(test)]
mod tests;
