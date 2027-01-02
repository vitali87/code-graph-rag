//! What a name may be bound to where a call stands, by what runs before it in
//! the same body (`_py_reaching_body_bindings`).

use super::scopes::Query;
use crate::engine::py::statements::{BoundHow, Id, Kind, Position};

/// What reaches the call (`state`).
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub(super) struct Reaching {
    /// What imports may have bound the name to, each once.
    pub targets: Vec<String>,
    /// Whether something else may have bound it.
    pub other: bool,
    /// Whether one of the statements surely did.
    pub overwritten: bool,
}

impl Reaching {
    fn taken_by(targets: Vec<String>, other: bool) -> Self {
        Reaching {
            targets,
            other,
            overwritten: true,
        }
    }

    fn or_other(mut self) -> Self {
        self.other = true;
        self
    }

    /// `_py_apply_expr_bind_kind`.
    fn and(self, how: Option<BoundHow>) -> Self {
        match how {
            Some(BoundHow::Definite) => Reaching::taken_by(Vec::new(), true),
            Some(BoundHow::Conditional) => self.or_other(),
            None => self,
        }
    }

    /// The one import that reaches the call, if nothing else does.
    pub fn sole(mut self) -> Option<String> {
        let is_sole = !self.other && self.targets.len() == 1;
        is_sole.then(|| self.targets.pop()).flatten()
    }

    /// The same, where something surely bound the name before the call.
    pub fn taken(self) -> Option<String> {
        self.overwritten.then(|| self.sole()).flatten()
    }
}

impl Query<'_> {
    pub fn reaching(&self, body: &[Id], position: Position) -> Reaching {
        self.reached(body, Some(position), Reaching::default())
    }

    fn reached(&self, body: &[Id], position: Option<Position>, before: Reaching) -> Reaching {
        let statements = self.statements;
        let mut state = before;
        let mut inner: Option<Vec<Id>> = None;
        loop {
            let body = inner.as_deref().unwrap_or(body);
            let held = position.map(|position| statements.before(body, position));
            let (before, containing) = held.unwrap_or((body, None));
            for at in statements.binding(before, self.name) {
                state = self.after(before[at], state);
            }
            let (Some(position), Some(containing)) = (position, containing) else {
                return state;
            };
            if !statements.is_compound(containing) {
                return state.and(statements.touched(containing, self.name));
            }
            let branch = statements.branch(containing, position, self.name);
            if !branch.eager.is_empty() {
                state = self.reached(&branch.eager, None, state);
            }
            if !branch.conservative.is_empty() {
                state = self.after_some_of(&branch.conservative, state);
            }
            state = state.and(branch.kind);
            if branch.body.is_empty() {
                return state;
            }
            inner = Some(branch.body);
        }
    }

    /// `_py_reaching_stmt_step`: the state after the statement `id`, which
    /// binds the name in some way.
    fn after(&self, id: Id, state: Reaching) -> Reaching {
        let statements = self.statements;
        match &statements.node(id).kind {
            Kind::Import(import) => match self.target(import) {
                Some(target) => Reaching::taken_by(vec![target], false),
                None if import.star => state.or_other(),
                None => state,
            },
            Kind::Function(_) | Kind::Class(_) if statements.defines(id, self.name) => {
                Reaching::taken_by(Vec::new(), true)
            }
            _ if statements.is_compound(id) => self.after_some_of(&[id], state),
            _ if statements.overwrites(id, self.name) => Reaching::taken_by(Vec::new(), true),
            _ => state.or_other(),
        }
    }

    /// `_py_reaching_compound_step`: the state after statements that may have
    /// run.
    fn after_some_of(&self, body: &[Id], mut state: Reaching) -> Reaching {
        for target in self.targets_in(body) {
            if !state.targets.contains(&target) {
                state.targets.push(target);
            }
        }
        state.other |= self.statements.binds_otherwise(body, self.name)
            || self.statements.scope_defines(body, self.name);
        state
    }

    /// `_py_body_import_targets`: what the imports of `body` bind the name to,
    /// those in its branches too.
    pub fn targets_in(&self, body: &[Id]) -> Vec<String> {
        let imports = self.statements.imports_of(body, self.name).into_iter();
        imports
            .filter_map(|id| self.target(self.statements.import(id)?))
            .collect()
    }
}
