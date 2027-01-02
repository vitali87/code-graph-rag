//! What a name means by the scopes around the call: the functions and the
//! class it stands in, then the module (`_py_scope_visible_import`).

use super::{Asked as Question, Imports};
use crate::engine::py::statements::{
    Asked, Bound, Closures, Function, Id, Import, Outer, Position, State, Statements,
};

/// What a bare name means where a call stands.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Meaning {
    /// An import of a function or a class around the call binds it.
    Local(String),
    /// An import of the module does.
    Module(String),
    /// A star import may have brought it, this definition if one is known.
    Star(Option<String>),
    /// No import does, or nobody can say which.
    Unknown,
    /// The module is none of the project's.
    Foreign,
}

impl Meaning {
    /// Its name in Python, and the target.
    pub fn parts(self) -> (&'static str, Option<String>) {
        match self {
            Meaning::Local(target) => ("local_import", Some(target)),
            Meaning::Module(target) => ("module_import", Some(target)),
            Meaning::Star(target) => ("wildcard", target),
            Meaning::Unknown => ("none", None),
            Meaning::Foreign => ("fallback", None),
        }
    }
}

/// A name in one module.
#[derive(Clone, Copy)]
pub(super) struct Query<'q> {
    pub imports: &'q Imports<'q>,
    pub statements: &'q Statements,
    pub module_qn: &'q str,
    pub name: Asked<'q>,
    /// Of a question: `visible::Asked::is_local`.
    pub is_local: bool,
}

/// An import a function around the call takes the name from, as written and
/// as the definition it leads to.
struct Required {
    target: String,
    leads: String,
}

/// What a function around the call says of the name.
enum Step {
    /// Nothing: the next one out is asked, for the same import if one is
    /// named.
    Outward(Option<Required>),
    /// The module is asked.
    Module,
    Answer(Meaning),
}

impl Bound {
    /// Whether the name may be one of several things once the module has run
    /// (`_python_call_is_position_dependent`).
    pub(super) fn is_open(&self) -> bool {
        self.count > 1 || matches!(self.state, State::Uncertain | State::DefinedThenStar)
    }
}

impl Imports<'_> {
    /// `_py_scope_visible_import`.
    pub(super) fn meaning(&self, asked: &Question) -> Meaning {
        if !self.view.has_module(&asked.module_qn) {
            return Meaning::Foreign;
        }
        let Some(query) = self.query(&asked.module_qn, &asked.name) else {
            return Meaning::Unknown;
        };
        let position = asked.point.map(|point| query.statements.position(point));
        let caller = asked.caller.as_deref().unwrap_or(&asked.module_qn);
        let query = Query {
            is_local: asked.is_local,
            ..query
        };
        query.meaning(caller, position)
    }
}

impl<'q> Query<'q> {
    /// `_python_final_module_binding`.
    pub fn bound(&self) -> Bound {
        self.statements.bound(&self.statements.body, self.name)
    }

    pub fn binds_directly(&self) -> bool {
        self.statements.binds_directly(self.name)
    }

    /// The imports among the module's own statements that bind the name or
    /// any name.
    pub fn top_imports(&self) -> Vec<&'q Import> {
        let body = &self.statements.body;
        let binding = self.statements.binding(body, self.name).into_iter();
        binding
            .filter_map(|at| self.statements.import(body[at]))
            .collect()
    }

    /// What `import` binds the name to.
    pub fn target(&self, import: &Import) -> Option<String> {
        self.imports.target(import, self.name.text, self.module_qn)
    }

    /// The name as the module's own.
    pub fn own(&self) -> String {
        super::joined(self.module_qn, self.name.text)
    }

    pub fn meaning(&self, caller: &str, position: Option<Position>) -> Meaning {
        let closures = self.statements.closures(self.module_qn, caller, position);
        let Some(closures) = closures else {
            return if self.is_local || self.statements.is_local_name(self.name) {
                Meaning::Unknown
            } else {
                self.of_module(position, false)
            };
        };
        if let Some(meaning) = self.around(&closures, position) {
            return meaning;
        }
        let runs_with_module = closures.functions.is_empty() && closures.lambdas.is_empty();
        self.of_module(position, runs_with_module)
    }

    /// `_py_enclosing_scope_import`, where the caller was found.
    fn around(&self, closures: &Closures<'_>, position: Option<Position>) -> Option<Meaning> {
        if closures.lambdas.iter().any(|inner| inner.takes(self.name)) {
            return Some(Meaning::Unknown);
        }
        if let Some(meaning) = self.of_class(closures.body, position) {
            return Some(meaning);
        }
        let mut required = None;
        for (at, function) in closures.functions.iter().rev().enumerate() {
            let position = position.filter(|_| at == 0 && closures.lambdas.is_empty());
            match self.of_function(function, required, position) {
                Step::Outward(still) => required = still,
                Step::Module => return None,
                Step::Answer(meaning) => return Some(meaning),
            }
        }
        required.map(|_| Meaning::Unknown)
    }

    /// `_py_class_suite_import`: what the class the call stands right in says.
    fn of_class(&self, body: &[Id], position: Option<Position>) -> Option<Meaning> {
        let position = position?;
        let class = self.statements.class_body(body, position)?;
        let reaching = self.reaching(class, position);
        if reaching.overwritten {
            return Some(reaching.sole().map_or(Meaning::Unknown, Meaning::Local));
        }
        let is_bound = reaching.other || !reaching.targets.is_empty();
        is_bound.then_some(Meaning::Unknown)
    }

    /// `_py_enclosing_fn_step`.
    fn of_function(
        &self,
        function: &Function,
        required: Option<Required>,
        position: Option<Position>,
    ) -> Step {
        let Some(outer) = self.statements.outer(function, self.name) else {
            return self.of_owner(function, required, position);
        };
        let bound = self.statements.bound(&function.body, self.name);
        if bound.state == State::Unbound {
            return match (outer, required) {
                (Outer::Nonlocal, required) => Step::Outward(required),
                (Outer::Global, None) => Step::Module,
                (Outer::Global, Some(required)) => Step::Answer(self.matched(required)),
            };
        }
        let Some(unique) = self.sole_import(function) else {
            return Step::Answer(Meaning::Unknown);
        };
        if required.is_some_and(|required| required.leads != unique.leads) {
            return Step::Answer(Meaning::Unknown);
        }
        match outer {
            Outer::Nonlocal => Step::Outward(Some(unique)),
            Outer::Global => Step::Answer(self.matched(unique)),
        }
    }

    /// `_py_enclosing_local_step`: a function that may have the name for
    /// itself.
    fn of_owner(
        &self,
        function: &Function,
        required: Option<Required>,
        position: Option<Position>,
    ) -> Step {
        let bound = self.statements.bound(&function.body, self.name);
        if bound.state == State::Unbound && !self.statements.has_parameter(function, self.name) {
            return Step::Outward(required);
        }
        let target = match position {
            Some(position) => self.reaching(&function.body, position).taken(),
            None => (bound.state == State::Imported && bound.count == 1)
                .then(|| self.last_import(&function.body))
                .flatten(),
        };
        let Some(target) = target else {
            return Step::Answer(Meaning::Unknown);
        };
        let leads = self.imports.definition(&target);
        let writers = self.statements.nonlocal_writers(function, self.name);
        if self.disagree(&writers, leads.as_deref())
            || required.is_some_and(|required| Some(required.leads) != leads)
        {
            return Step::Answer(Meaning::Unknown);
        }
        Step::Answer(Meaning::Local(target))
    }

    /// `_py_match_module_import`: what the import of a function that writes
    /// the module's name means, if the module imports the same.
    fn matched(&self, unique: Required) -> Meaning {
        let Meaning::Module(target) = self.of_module(None, false) else {
            return Meaning::Unknown;
        };
        if self.imports.definition(&target) == Some(unique.leads) {
            Meaning::Local(unique.target)
        } else {
            Meaning::Unknown
        }
    }

    /// The import of `function` where it binds the name just once
    /// (`_py_unique_body_resolved_import`).
    fn sole_import(&self, function: &Function) -> Option<Required> {
        let bound = self.statements.bound(&function.body, self.name);
        if bound.state != State::Imported || bound.count != 1 {
            return None;
        }
        let target = self.last_import(&function.body)?;
        let leads = self.imports.definition(&target)?;
        Some(Required { target, leads })
    }

    /// `_py_find_unique_body_import`.
    fn last_import(&self, body: &[Id]) -> Option<String> {
        let binding = self.statements.binding(body, self.name).into_iter().rev();
        let mut imports = binding.filter_map(|at| self.statements.import(body[at]));
        imports.find_map(|import| self.target(import))
    }

    /// Whether `writers`, functions that bind a name of somebody else, bind it
    /// to something else than `leads` (`_py_nonlocal_writers_conflict`).
    fn disagree(&self, writers: &[&Function], leads: Option<&str>) -> bool {
        writers.iter().any(|writer| {
            let unique = self.sole_import(writer);
            unique.is_none() || unique.map(|unique| unique.leads).as_deref() != leads
        })
    }

    /// `_py_global_writers_conflict`.
    fn is_written_elsewhere(&self, target: &str) -> bool {
        let writers = self.statements.global_writers(self.name);
        !writers.is_empty() && {
            let leads = self.imports.definition(target);
            self.disagree(&writers, leads.as_deref())
        }
    }

    /// `_py_module_visible_import`.
    fn of_module(&self, position: Option<Position>, runs_with_module: bool) -> Meaning {
        let statements = self.statements;
        let body = &statements.body;
        let Some(position) = position.filter(|_| runs_with_module) else {
            let from = match position {
                Some(position) => statements.containing(body, position),
                None => Some(0),
            };
            return self.of_statements(body, from);
        };
        let (before, containing) = statements.before(body, position);
        let Some(containing) = containing else {
            return self.of_statements(before, None);
        };
        if !statements.is_compound(containing) {
            return match statements.touched(containing, self.name) {
                Some(_) => Meaning::Unknown,
                None => self.of_statements(before, None),
            };
        }
        let Some(target) = self.reaching(body, position).taken() else {
            return Meaning::Unknown;
        };
        if self.is_written_elsewhere(&target) {
            return Meaning::Unknown;
        }
        Meaning::Module(target)
    }

    /// `_py_visible_import_in_stmts`: what the last of the module's statements
    /// `body` that binds the name makes of it; `from` is the one a function
    /// that holds the call stands in, or the first.
    fn of_statements(&self, body: &[Id], from: Option<usize>) -> Meaning {
        let statements = self.statements;
        let bound = statements.bound(body, self.name);
        if !matches!(bound.state, State::Imported | State::DefinedThenStar) {
            return Meaning::Unknown;
        }
        if bound.count > 1
            && (self.imports.is_in_circle(self.module_qn)
                || statements.may_run_before_rebind(self.name, from))
        {
            return Meaning::Unknown;
        }
        for at in statements.binding(body, self.name).into_iter().rev() {
            if bound.state == State::DefinedThenStar && statements.defines(body[at], self.name) {
                break;
            }
            let Some(import) = statements.import(body[at]) else {
                continue;
            };
            if let Some(target) = self.target(import) {
                return if self.is_written_elsewhere(&target) {
                    Meaning::Unknown
                } else {
                    Meaning::Module(target)
                };
            }
            let source = import
                .star
                .then(|| self.imports.source_of(import, self.module_qn));
            let Some(source) = source.flatten() else {
                continue;
            };
            let star = self
                .imports
                .walk(Some(self.own()))
                .star(&source, self.name.text);
            if star.shadows {
                return Meaning::Star(star.found);
            }
        }
        Meaning::Unknown
    }
}
