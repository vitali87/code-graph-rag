//! What statements that stand in one body, one after the other, do to a name.

use std::collections::BTreeSet;

use super::{Asked, By, Function, Id, Kind, Name, Node, Outer, Owner, Statements, Touch, STAR};

/// What a name of a body is once all of it has run (`_python_body_binding`).
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub enum State {
    #[default]
    Unbound,
    Defined,
    /// A star import after the definition may have taken the name.
    DefinedThenStar,
    Imported,
    Uncertain,
}

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct Bound {
    pub state: State,
    /// The last line of the definition.
    pub defined_at: u32,
    /// How many of the body's statements bind it.
    pub count: usize,
}

impl Statements {
    fn touches_of(&self, name: Option<Name>) -> &[Touch] {
        let touches = name.and_then(|name| self.touches.get(&name));
        touches.map_or(&[], Vec::as_slice)
    }

    /// The places between `from` and `end` where `name`, or a star import for
    /// any name, is bound as far as `of` evaluates it.
    fn touches_within<'s>(
        &'s self,
        name: Option<Name>,
        (from, end): (Id, Id),
        of: &'s Node,
    ) -> impl Iterator<Item = &'s Touch> {
        [name, Some(STAR)].into_iter().flat_map(move |name| {
            let touches = self.touches_of(name);
            let first = touches.partition_point(|touch| touch.at < from);
            let touches = touches[first..].iter();
            touches
                .take_while(move |touch| touch.at < end)
                .filter(move |touch| touch.scope == of.scope)
        })
    }

    /// `_py_nodes_touch_module_name`: whether evaluating `id` binds `name`,
    /// the bodies of the functions in it left out.
    pub(super) fn touches(&self, id: Id, name: Asked<'_>) -> bool {
        let node = self.node(id);
        let mut touches = self.touches_within(name.name, (id, node.end), node);
        touches.next().is_some()
    }

    /// `_py_def_header_touches_module_name`: whether defining the function or
    /// class `id` binds `name` besides its own.
    pub fn header_touches(&self, id: Id, name: Asked<'_>) -> bool {
        let node = self.node(id);
        let end = match &node.kind {
            Kind::Function(function) => function.header_end,
            Kind::Class(class) => class.header_end,
            _ => node.end,
        };
        let is_other = |touch: &Touch| touch.at != id || touch.by != By::Definition;
        let mut touches = self.touches_within(name.name, (id, end), node);
        touches.any(is_other)
    }

    /// The name the function or class `id` is given where it stands.
    pub fn defined_name(&self, id: Id) -> Option<Name> {
        match &self.node(id).kind {
            Kind::Function(function) => Some(function.name),
            Kind::Class(class) => Some(class.name),
            _ => None,
        }
    }

    /// Whether `id` defines `name`.
    pub fn defines(&self, id: Id, name: Asked<'_>) -> bool {
        name.name.is_some() && self.defined_name(id) == name.name
    }

    /// The places in `body` where `name` or any name is bound in its scope,
    /// each with the one of the statements it stands in.
    fn touched_in<'s>(
        &'s self,
        body: &'s [Id],
        name: Option<Name>,
    ) -> impl Iterator<Item = (usize, &'s Touch)> {
        let ends = body.first().zip(body.last()).into_iter();
        let touches = ends.flat_map(move |(first, last)| {
            let range = (*first, self.node(*last).end);
            self.touches_within(name, range, self.node(*first))
        });
        touches.filter_map(move |touch| {
            // `body` may be several blocks put together, with other nodes
            // between them.
            let at = body.partition_point(|id| *id <= touch.at).checked_sub(1)?;
            (touch.at < self.node(body[at]).end).then_some((at, touch))
        })
    }

    /// Which of the statements of `body` bind `name`, by their places in it.
    pub fn binding(&self, body: &[Id], name: Asked<'_>) -> Vec<usize> {
        let found: BTreeSet<usize> = self.touched_in(body, name.name).map(|(at, _)| at).collect();
        found.into_iter().collect()
    }

    /// `_python_body_binding`.
    pub fn bound(&self, body: &[Id], name: Asked<'_>) -> Bound {
        let mut bound = Bound::default();
        for at in self.binding(body, name) {
            let id = body[at];
            let (state, defined_at) = match &self.node(id).kind {
                Kind::Function(_) | Kind::Class(_) if self.defines(id, name) => {
                    let place = self.node(id).place;
                    let last = place.map_or(0, |place| place.end.0);
                    (State::Defined, last)
                }
                Kind::Import(import) if import.binds(name.text) => (State::Imported, 0),
                Kind::Import(_) => match bound.state {
                    State::Defined | State::DefinedThenStar => {
                        (State::DefinedThenStar, bound.defined_at)
                    }
                    State::Uncertain => (State::Uncertain, bound.defined_at),
                    State::Unbound | State::Imported => (State::Imported, 0),
                },
                _ => (State::Uncertain, 0),
            };
            bound = Bound {
                state,
                defined_at,
                count: bound.count + 1,
            };
        }
        bound
    }

    /// How many headers stand around the statements of `body` themselves.
    fn headers_of(&self, body: &[Id]) -> u16 {
        body.first().map_or(0, |id| self.node(*id).headers.all)
    }

    /// The imports in `body` that bind `name` or any name, in its branches
    /// too (`_py_scope_imports`).
    pub fn imports_of(&self, body: &[Id], name: Asked<'_>) -> BTreeSet<Id> {
        let headers = self.headers_of(body);
        let touches = self.touched_in(body, name.name);
        let imports = touches.filter(|(_, touch)| touch.by == By::Import);
        imports
            .filter(|(_, touch)| touch.headers == headers)
            .map(|(_, touch)| touch.at)
            .collect()
    }

    /// `_py_scope_defines_name`: whether `body` defines a function or a class
    /// `name`, in its branches too.
    pub fn scope_defines(&self, body: &[Id], name: Asked<'_>) -> bool {
        let headers = self.headers_of(body);
        self.touched_in(body, name.name)
            .any(|(_, touch)| touch.by == By::Definition && touch.headers == headers)
    }

    /// `_py_scope_has_non_import_binding`: whether `body` binds `name` in
    /// another way than by an import, a `def` or a class.
    pub fn binds_otherwise(&self, body: &[Id], name: Asked<'_>) -> bool {
        let headers = self.headers_of(body);
        self.touched_in(body, name.name)
            .any(|(_, touch)| touch.by == By::Other || touch.headers > headers)
    }

    /// `_py_stmt_definitely_overwrites`.
    pub fn overwrites(&self, id: Id, name: Asked<'_>) -> bool {
        match (&self.node(id).kind, name.name) {
            (Kind::Write(names), Some(name)) => names.contains(&name),
            _ => false,
        }
    }

    /// `_py_ast_directly_binds_name`: whether the module binds `name` itself,
    /// its star imports left out.
    pub fn binds_directly(&self, name: Asked<'_>) -> bool {
        self.binding(&self.body, name)
            .into_iter()
            .any(|at| match self.import(self.body[at]) {
                Some(import) => import.binds(name.text),
                None => true,
            })
    }

    /// `_py_deferred_can_run_before_rebind`: whether a function may run
    /// before the last statement of the module that binds `name`, from the one
    /// at `from` on, which is none where the call stands in none of them.
    pub fn may_run_before_rebind(&self, name: Asked<'_>, from: Option<usize>) -> bool {
        let last = self.binding(&self.body, name).pop().unwrap_or_default();
        from.is_some_and(|from| from < last && self.runs_code[from..last].contains(&true))
    }

    // Functions.

    /// `_py_func_declares_outer`.
    pub fn outer(&self, function: &Function, name: Asked<'_>) -> Option<Outer> {
        function.declared.get(&name.name?).copied()
    }

    /// `_py_func_has_param`.
    pub fn has_parameter(&self, function: &Function, name: Asked<'_>) -> bool {
        let named = name.name;
        named.is_some_and(|name| function.parameters.contains(&name))
    }

    /// The functions that say `name` is somebody else's and bind it.
    fn declarers_of(&self, name: Asked<'_>, outer: Outer) -> Vec<&Function> {
        let declarers = name.name.and_then(|name| self.declarers.get(&name));
        let declarers = declarers.into_iter().flatten();
        declarers
            .filter_map(|id| self.function(*id))
            .filter(|function| self.outer(function, name) == Some(outer))
            .filter(|function| self.bound(&function.body, name).state != State::Unbound)
            .collect()
    }

    /// `_py_global_writer_fns`: the functions that bind the module's `name`.
    pub fn global_writers(&self, name: Asked<'_>) -> Vec<&Function> {
        self.declarers_of(name, Outer::Global)
    }

    /// `_py_nested_nonlocal_writer_fns`: the functions in `owner` that bind
    /// its `name`.
    pub fn nonlocal_writers(&self, owner: &Function, name: Asked<'_>) -> Vec<&Function> {
        let mut writers = self.declarers_of(name, Outer::Nonlocal);
        writers.retain(|writer| self.reaches(owner, writer, name));
        writers
    }

    /// Whether `name` in `inner` is the one of `owner`, around it: no function
    /// between them has one of its own.
    fn reaches(&self, owner: &Function, inner: &Function, name: Asked<'_>) -> bool {
        let Owner::Function(mut at) = self.scopes[inner.scope as usize] else {
            return false;
        };
        loop {
            let node = self.node(at);
            if node.headers.closures > 0 {
                return false;
            }
            if node.scope == owner.scope {
                return true;
            }
            at = match self.scopes[node.scope as usize] {
                Owner::Class(class) => class,
                Owner::Function(around) => {
                    let Some(function) = self.function(around) else {
                        return false;
                    };
                    let passes = match self.outer(function, name) {
                        Some(outer) => outer == Outer::Nonlocal,
                        None => {
                            self.bound(&function.body, name).state == State::Unbound
                                && !self.has_parameter(function, name)
                        }
                    };
                    if !passes {
                        return false;
                    }
                    around
                }
                Owner::Module | Owner::Lambda => return false,
            };
        }
    }

    /// Whether the module binds `name` by an import anywhere in its scope.
    pub fn module_imports(&self, name: Asked<'_>) -> bool {
        !self.imports_of(&self.body, name).is_empty()
    }

    /// The definitions of `name` in `body`, in its branches too
    /// (`_py_scope_defs`).
    pub(super) fn definitions_of(&self, body: &[Id], name: Asked<'_>) -> Vec<Id> {
        let headers = self.headers_of(body);
        let named = name.name;
        self.touched_in(body, name.name)
            .filter(|(_, touch)| touch.by == By::Definition && touch.headers == headers)
            .map(|(_, touch)| touch.at)
            .filter(|id| self.defined_name(*id) == named)
            .collect()
    }
}
