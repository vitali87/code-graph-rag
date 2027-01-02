//! Where a call stands among the statements: the functions and classes around
//! it, and which part of a statement it is in.

use super::{
    Asked, Class, Function, Id, If, Kind as NodeKind, Lambda, Match, Name, Position, Statements,
    Try, With, DOT,
};

/// Before the line and, where several definitions stand on one, the column in
/// the name of a definition that shares it (`cs.DUP_QN_MARKER`,
/// `cs.DUP_QN_COLUMN_MARKER`).
const LINE_MARKER: char = '@';
const COLUMN_MARKER: char = '_';

/// How surely a name is bound (`bind_kind`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Kind {
    Conditional,
    Definite,
}

/// What runs before the place in a compound statement that holds a call
/// (`_py_compound_branch_for_pos`): what surely does, what may, how its header
/// binds the name, and the body the place is in.
#[derive(Debug, Default)]
pub struct Branch {
    pub eager: Vec<Id>,
    pub conservative: Vec<Id>,
    pub body: Vec<Id>,
    pub kind: Option<Kind>,
}

/// The functions around a place, the innermost last, and the body of the last
/// one, in which the lambdas around it stand (`_py_enclosing_with_closures`).
#[derive(Debug)]
pub struct Closures<'s> {
    pub functions: Vec<&'s Function>,
    pub body: &'s [Id],
    pub lambdas: Vec<&'s Lambda>,
}

/// `str.isdigit` of a marker's number, which is ASCII.
fn number(text: &str) -> Option<u32> {
    let is_number = !text.is_empty() && text.bytes().all(|byte| byte.is_ascii_digit());
    is_number.then(|| text.parse().ok()).flatten()
}

impl Statements {
    fn contains(&self, id: Id, position: Position) -> bool {
        let place = self.node(id).place;
        place.is_some_and(|place| place.contains(position))
    }

    /// The first of the statements of `body` that ends at `position` or after
    /// it: the one it stands in, or the next one.
    fn reached(&self, body: &[Id], position: Position) -> usize {
        body.partition_point(|id| {
            let place = self.node(*id).place;
            place.is_some_and(|place| place.end < position)
        })
    }

    /// The statement of `body` that `position` stands in, by its place there.
    pub fn containing(&self, body: &[Id], position: Position) -> Option<usize> {
        let at = self.reached(body, position);
        (at < body.len() && self.contains(body[at], position)).then_some(at)
    }

    /// The statements of `body` before `position`, and the one it stands in
    /// (`_py_module_prefix_for_pos`).
    pub fn before<'b>(&self, body: &'b [Id], position: Position) -> (&'b [Id], Option<Id>) {
        let at = self.reached(body, position);
        let containing = self.containing(body, position).map(|at| body[at]);
        (&body[..at], containing)
    }

    /// The nodes among `of` that `position` stands in, the last first, as a
    /// stack gives them.
    fn holding(&self, of: impl Iterator<Item = Id>, position: Position) -> Vec<Id> {
        of.filter(|id| self.contains(*id, position)).collect()
    }

    /// Those of a body, whose statements stand in order.
    fn holding_in(&self, body: &[Id], position: Position) -> Vec<Id> {
        let from = self.reached(body, position);
        let after = body[from..].iter().copied();
        let held = after.take_while(|id| self.contains(*id, position));
        held.collect()
    }

    /// `_py_enclosing_defs_located`: the functions around the definition
    /// `caller` of `module`, itself among them; None where the module has none
    /// of that name.
    pub fn enclosing(&self, module: &str, caller: &str) -> Option<Vec<&Function>> {
        if caller == module {
            return Some(Vec::new());
        }
        let path = caller.strip_prefix(module)?.strip_prefix(DOT)?;
        let mut functions = Vec::new();
        let mut body = &self.body;
        for part in path.split(DOT) {
            match &self.node(self.definition(body, part)?).kind {
                NodeKind::Function(function) => {
                    body = &function.body;
                    functions.push(&**function);
                }
                NodeKind::Class(class) => body = &class.body,
                _ => return None,
            }
        }
        Some(functions)
    }

    /// `_py_find_named_def`: the definition `part` of a qualified name in
    /// `body`: the first of its name, or the one its marker places.
    fn definition(&self, body: &[Id], part: &str) -> Option<Id> {
        let (name, marker) = match part.split_once(LINE_MARKER) {
            Some((name, marker)) => (name, Some(marker)),
            None => (part, None),
        };
        let found = self.definitions_of(body, self.asked(name));
        let start = |id: &Id| self.node(*id).place.map(|place| place.start);
        let Some(marker) = marker else {
            return found.into_iter().min_by_key(start);
        };
        let (line, column) = marker.split_once(COLUMN_MARKER).unwrap_or((marker, ""));
        let line = number(line)?;
        let column = number(column);
        let is_marked = |id: &Id| {
            let Some((at, indent)) = start(id) else {
                return false;
            };
            let decorated_at = match &self.node(*id).kind {
                NodeKind::Function(function) => function.decorated_at,
                NodeKind::Class(class) => class.decorated_at,
                _ => None,
            };
            (at == line || decorated_at == Some(line))
                && column.is_none_or(|column| column == indent)
        };
        let marked: Vec<Id> = found.into_iter().filter(is_marked).collect();
        match marked[..] {
            [only] => Some(only),
            _ => None,
        }
    }

    /// `_py_enclosing_with_closures`; None where the module has no definition
    /// of the caller's name.
    pub fn closures(
        &self,
        module: &str,
        caller: &str,
        position: Option<Position>,
    ) -> Option<Closures<'_>> {
        let functions = self.enclosing(module, caller)?;
        let body = functions.last().map_or(&self.body, |inner| &inner.body);
        let mut closures = Closures {
            functions,
            body: body.as_slice(),
            lambdas: Vec::new(),
        };
        if let Some(position) = position {
            self.enter(&mut closures, position);
        }
        Some(closures)
    }

    /// `_py_nested_closures_at_pos`: the functions and lambdas in `closures`
    /// around `position`.
    fn enter<'s>(&'s self, closures: &mut Closures<'s>, position: Position) {
        let mut nodes = self.holding_in(closures.body, position);
        while let Some(id) = self.closure(nodes, position) {
            nodes = match &self.node(id).kind {
                NodeKind::Function(function) => {
                    closures.functions.push(function);
                    closures.body = &function.body;
                    self.holding_in(&function.body, position)
                }
                NodeKind::Lambda(lambda) => {
                    closures.lambdas.push(lambda);
                    vec![lambda.body]
                }
                _ => return,
            };
        }
    }

    /// `_py_find_child_fn_or_lambda`: the outermost function or lambda under
    /// `nodes`, which hold `position`, whose body does.
    fn closure(&self, nodes: Vec<Id>, position: Position) -> Option<Id> {
        let mut stack = nodes;
        while let Some(id) = stack.pop() {
            let is_closure = match &self.node(id).kind {
                NodeKind::Function(function) => self.containing(&function.body, position).is_some(),
                NodeKind::Lambda(lambda) => self.contains(lambda.body, position),
                _ => false,
            };
            if is_closure {
                return Some(id);
            }
            stack.extend(self.holding(self.children(id), position));
        }
        None
    }

    /// `_py_enclosing_class_body`: the body of the innermost class in `body`
    /// that `position` stands right in, not in a function or a lambda of it.
    pub fn class_body(&self, body: &[Id], position: Position) -> Option<&[Id]> {
        let mut nodes = self.holding_in(body, position);
        let mut found = None;
        while let Some(class) = self.class_around(nodes, position)? {
            found = Some(class.body.as_slice());
            nodes = self.holding_in(&class.body, position);
        }
        found
    }

    /// `_py_find_child_class_for_pos`: the class under `nodes` whose body
    /// holds `position`, if there is one; None where a function or a lambda
    /// holds it first.
    fn class_around(&self, nodes: Vec<Id>, position: Position) -> Option<Option<&Class>> {
        let mut stack = nodes;
        while let Some(id) = stack.pop() {
            match &self.node(id).kind {
                NodeKind::Function(_) | NodeKind::Lambda(_) => return None,
                NodeKind::Class(class) => {
                    let first = class.body.first().and_then(|id| self.node(*id).place);
                    let is_in = first.is_some_and(|first| first.start <= position);
                    return Some(is_in.then_some(class));
                }
                _ => stack.extend(self.holding(self.children(id), position)),
            }
        }
        Some(None)
    }

    // The parts of a compound statement.

    /// `_py_compound_branch_for_pos`.
    pub fn branch(&self, id: Id, position: Position, name: Asked<'_>) -> Branch {
        match &self.node(id).kind {
            NodeKind::Loop => Branch {
                conservative: vec![id],
                ..Branch::default()
            },
            NodeKind::If(branches) => self.branch_of_if(branches, position, name),
            NodeKind::With(with) => Branch {
                body: self.body_at(&with.body, position),
                kind: self.bound_by_with(with, position, name),
                ..Branch::default()
            },
            NodeKind::Try(tried) => self.branch_of_try(id, tried, position, name),
            NodeKind::Match(matched) => self.branch_of_match(matched, position, name),
            _ => Branch::default(),
        }
    }

    pub fn is_compound(&self, id: Id) -> bool {
        matches!(
            self.node(id).kind,
            NodeKind::Loop
                | NodeKind::If(_)
                | NodeKind::With(_)
                | NodeKind::Try(_)
                | NodeKind::Match(_)
        )
    }

    /// `body` where `position` stands in it.
    fn body_at(&self, body: &[Id], position: Position) -> Vec<Id> {
        match self.containing(body, position) {
            Some(_) => body.to_vec(),
            None => Vec::new(),
        }
    }

    /// `_py_expr_touch_conditional`.
    pub fn touched(&self, id: Id, name: Asked<'_>) -> Option<Kind> {
        self.touches(id, name).then_some(Kind::Conditional)
    }

    fn branch_of_if(&self, branches: &If, position: Position, name: Asked<'_>) -> Branch {
        let body = if self.contains(branches.test, position) {
            Vec::new()
        } else if self.containing(&branches.body, position).is_some() {
            branches.body.clone()
        } else {
            self.body_at(&branches.orelse, position)
        };
        Branch {
            body,
            kind: self.touched(branches.test, name),
            ..Branch::default()
        }
    }

    /// `_py_with_binds_before_pos`.
    fn bound_by_with(&self, with: &With, position: Position, name: Asked<'_>) -> Option<Kind> {
        let binds = |names: &[Name]| name.name.is_some_and(|name| names.contains(&name));
        let mut kind = None;
        for item in &with.items {
            kind = kind.or_else(|| self.touched(item.context, name));
            if self.contains(item.context, position) {
                return kind;
            }
            let Some((target, names)) = &item.bound else {
                continue;
            };
            if !self.contains(*target, position) && binds(names) {
                return Some(Kind::Definite);
            }
            kind = kind.or_else(|| self.touched(*target, name));
            if self.contains(*target, position) {
                return kind;
            }
        }
        kind
    }

    /// `_py_try_branch_for_pos`.
    fn branch_of_try(&self, id: Id, tried: &Try, position: Position, name: Asked<'_>) -> Branch {
        let is_in = |body: &[Id]| self.containing(body, position).is_some();
        if is_in(&tried.body) {
            return Branch {
                body: tried.body.clone(),
                ..Branch::default()
            };
        }
        if let Some(at) = tried
            .handlers
            .iter()
            .position(|handler| is_in(&handler.body))
        {
            return self.branch_of_handler(tried, at, name);
        }
        if is_in(&tried.orelse) {
            return Branch {
                eager: tried.body.clone(),
                body: tried.orelse.clone(),
                ..Branch::default()
            };
        }
        if is_in(&tried.last) {
            let handled = tried.handlers.iter().flat_map(|handler| &handler.body);
            let before = tried.body.iter().chain(handled).chain(&tried.orelse);
            let handlers = 0..tried.handlers.len();
            let is_touched =
                |at: usize| self.names(tried, at, name) || self.catches(tried, at, name);
            return Branch {
                conservative: before.copied().collect(),
                body: tried.last.clone(),
                kind: handlers
                    .into_iter()
                    .any(is_touched)
                    .then_some(Kind::Conditional),
                ..Branch::default()
            };
        }
        Branch {
            conservative: vec![id],
            ..Branch::default()
        }
    }

    /// Whether the handler at `at` gives what it catches `name`.
    fn names(&self, tried: &Try, at: usize, name: Asked<'_>) -> bool {
        name.name.is_some() && tried.handlers[at].name == name.name
    }

    /// `_py_handler_type_touches_name`.
    fn catches(&self, tried: &Try, at: usize, name: Asked<'_>) -> bool {
        let caught = tried.handlers[at].caught;
        caught.is_some_and(|caught| self.touches(caught, name))
    }

    /// `_py_try_handler_bind_kind`.
    fn branch_of_handler(&self, tried: &Try, at: usize, name: Asked<'_>) -> Branch {
        let mut conservative = tried.body.clone();
        let mut is_touched = self.catches(tried, at, name);
        for earlier in 0..at {
            is_touched |= self.catches(tried, earlier, name);
            if tried.star {
                conservative.extend(&tried.handlers[earlier].body);
                is_touched |= self.names(tried, earlier, name);
            }
        }
        let kind = if self.names(tried, at, name) {
            Some(Kind::Definite)
        } else {
            is_touched.then_some(Kind::Conditional)
        };
        Branch {
            conservative,
            body: tried.handlers[at].body.clone(),
            kind,
            ..Branch::default()
        }
    }

    /// `_py_match_branch_for_pos`.
    fn branch_of_match(&self, matched: &Match, position: Position, name: Asked<'_>) -> Branch {
        let mut prior = self.touched(matched.subject, name);
        let of = |body: &[Id], kind: Option<Kind>| Branch {
            body: body.to_vec(),
            kind,
            ..Branch::default()
        };
        if self.contains(matched.subject, position) {
            return of(&[], prior);
        }
        for case in &matched.cases {
            let bound = name.name.filter(|name| case.pattern.binds.contains(name));
            let guard = case.guard.and_then(|guard| self.touched(guard, name));
            // `_py_match_case_bind_kind`.
            let kind = match bound {
                Some(_) => Some(Kind::Definite),
                None => prior.or(guard),
            };
            if self.containing(&case.body, position).is_some() {
                return of(&case.body, kind);
            }
            if case
                .guard
                .is_some_and(|guard| self.contains(guard, position))
            {
                return of(&[], kind);
            }
            // `_py_match_case_leaks_binding`.
            let is_total = case.guard.is_none() && case.pattern.total == bound;
            if guard.is_some() || (bound.is_some() && !is_total) {
                prior = Some(Kind::Conditional);
            }
        }
        of(&[], prior)
    }
}

impl Lambda {
    /// `_py_func_has_param` of a lambda.
    pub fn takes(&self, name: Asked<'_>) -> bool {
        let named = name.name;
        named.is_some_and(|name| self.parameters.contains(&name))
    }
}
