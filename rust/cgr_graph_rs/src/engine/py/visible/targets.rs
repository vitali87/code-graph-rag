//! Every definition a name may be, where it is not one import's for sure
//! (`_py_possible_import_targets`).

use std::collections::{HashSet, VecDeque};
use std::sync::Arc;

use super::reexports::Export;
use super::scopes::{Meaning, Query};
use super::{joined, keep, kept, split_last, Asked as Question, Imports, Possible, DOT, STAR};
use crate::engine::py::statements::{Function, Id, Import, Outer, Position, State};

/// The names a call's own may be, before they are followed, and whether it
/// may be something else too.
#[derive(Debug, Default)]
struct Entries {
    names: Vec<String>,
    is_open: bool,
}

impl Entries {
    fn add(&mut self, other: Entries) {
        self.names.extend(other.names);
        self.is_open |= other.is_open;
    }

    fn is_empty(&self) -> bool {
        self.names.is_empty() && !self.is_open
    }
}

/// What a name of one module may be: definitions, names of other modules, and
/// whether something else.
#[derive(Debug, Default)]
struct Expanded {
    found: HashSet<String>,
    next: Vec<String>,
    is_open: bool,
}

/// What the statements that bring a name to a module, the last first, say of
/// it (`_py_visible_wildcard_step`).
#[derive(Debug, Default)]
struct Brought {
    name: Option<String>,
    is_open: bool,
    /// Nothing before it matters.
    is_last: bool,
    /// It is one definition for sure.
    is_exact: bool,
}

impl Imports<'_> {
    /// `_py_possible_import_targets`, sorted.
    pub(super) fn possible(&self, asked: &Question) -> Option<Vec<String>> {
        if asked.name.contains(DOT) {
            return None;
        }
        let entries = self.entries(asked);
        if entries.names.is_empty() {
            return None;
        }
        let mut candidates: HashSet<String> = HashSet::new();
        for name in &entries.names {
            candidates.extend(self.possible_targets(name).0.iter().cloned());
        }
        let own = joined(&asked.module_qn, &asked.name);
        let is_own = candidates.len() == 1 && candidates.contains(&own);
        if candidates.is_empty() || (is_own && entries.names == [own] && !entries.is_open) {
            return None;
        }
        let mut candidates: Vec<String> = candidates.into_iter().collect();
        candidates.sort_unstable();
        Some(candidates)
    }

    /// `_collect_python_possible_targets`.
    fn possible_targets(&self, entry: &str) -> Possible {
        let key = entry.to_owned();
        if let Some(known) = kept(&self.possible, &key) {
            return known;
        }
        let mut found: HashSet<String> = HashSet::new();
        let mut is_open = false;
        let mut seen = HashSet::from([key.clone()]);
        let mut pending = VecDeque::from([key.clone()]);
        while let Some(current) = pending.pop_front() {
            if let Some((known, known_open)) = kept(&self.possible, &current) {
                found.extend(known.iter().cloned());
                is_open |= known_open;
                continue;
            }
            let step = self.expanded(&current);
            found.extend(step.found);
            is_open |= step.is_open;
            for next in step.next {
                if seen.insert(next.clone()) {
                    pending.push_back(next);
                }
            }
        }
        let possible = (Arc::new(found), is_open);
        keep(&self.possible, key, possible.clone());
        possible
    }

    /// `_py_expand_possible_target`.
    fn expanded(&self, qualified_name: &str) -> Expanded {
        let split = split_last(qualified_name);
        let query = split.and_then(|(module_qn, name)| self.query(module_qn, name));
        let is_shortcut = query.is_none_or(|query| {
            query.bound().count <= 1 || !query.statements.may_run_before_rebind(query.name, Some(0))
        });
        let exact = is_shortcut.then(|| self.follow(qualified_name)).flatten();
        let is_registered = |name: &str| self.is_registered(name);
        let of = |name: &str| HashSet::from([name.to_owned()]);
        if let Some(exact) = exact {
            let is_open = !is_registered(&exact);
            return Expanded {
                found: if is_open { HashSet::new() } else { of(&exact) },
                next: Vec::new(),
                is_open,
            };
        }
        let Some((module_qn, name)) = split else {
            return Expanded {
                is_open: true,
                ..Expanded::default()
            };
        };
        let itself = || {
            if is_registered(qualified_name) {
                of(qualified_name)
            } else {
                HashSet::new()
            }
        };
        let Some(query) = query else {
            return Expanded {
                found: itself(),
                next: self.mapped_entries(module_qn, name).names,
                is_open: true,
            };
        };
        let (statements, body) = (query.statements, &query.statements.body);
        let mut step = Expanded {
            found: if statements.scope_defines(body, query.name) {
                itself()
            } else {
                HashSet::new()
            },
            next: Vec::new(),
            is_open: statements.binds_otherwise(body, query.name),
        };
        for id in statements.imports_of(body, query.name) {
            if let Some(import) = statements.import(id) {
                query.add_next(import, &mut step);
            }
        }
        step
    }

    /// `_py_fallback_import_entries`: what the import map says of a module
    /// whose statements nobody can read.
    fn mapped_entries(&self, module_qn: &str, name: &str) -> Entries {
        let mut entries = Entries::default();
        entries
            .names
            .extend(self.target_of(module_qn, name).map(str::to_owned));
        for (key, source) in self.imports_of(module_qn) {
            if key.starts_with(STAR) {
                entries.is_open = true;
                entries.names.push(joined(source, name));
            }
        }
        let rebound = self.view.linked.tables.rebound(module_qn);
        let rebound = rebound.and_then(|rebound| rebound.get(name));
        entries.names.extend(rebound.into_iter().flatten().cloned());
        let mut seen = HashSet::new();
        entries.names.retain(|name| seen.insert(name.clone()));
        entries
    }

    /// `_py_ambiguous_entries`.
    fn entries(&self, asked: &Question) -> Entries {
        let meaning = self.meaning(asked);
        if let Meaning::Local(target) | Meaning::Module(target) = meaning {
            let is_known = self.definition(&target).is_some();
            return Entries {
                names: if is_known { Vec::new() } else { vec![target] },
                is_open: false,
            };
        }
        let Some(query) = self.query(&asked.module_qn, &asked.name) else {
            return self.mapped_entries(&asked.module_qn, &asked.name);
        };
        let position = asked.point.map(|point| query.statements.position(point));
        let caller = asked.caller.as_deref();
        let query = Query {
            is_local: asked.is_local,
            ..query
        };
        match meaning {
            Meaning::Star(_) => query.brought(query.visible(caller, position)),
            Meaning::Unknown => query.unmapped(caller, position),
            _ => Entries::default(),
        }
    }
}

impl<'q> Query<'q> {
    /// `_py_stmt_next_targets`: the names `import` may bring the name from.
    fn add_next(&self, import: &Import, step: &mut Expanded) {
        step.next.extend(self.target(import));
        if !import.star {
            return;
        }
        let Some(source) = self.imports.source_of(import, self.module_qn) else {
            step.is_open = true;
            return;
        };
        let export = self.imports.export(&source, self.name.text);
        if export == Export::Kept {
            return;
        }
        step.is_open |= export == Export::Unknown;
        step.next.push(joined(&source, self.name.text));
    }

    /// `_py_visible_module_stmts`: the module's statements that ran before a
    /// call that runs with the module, or all of them.
    fn visible(&self, caller: Option<&str>, position: Option<Position>) -> &'q [Id] {
        let body = self.statements.body.as_slice();
        let Some(position) = position.filter(|_| self.runs_with_module(caller, position)) else {
            return body;
        };
        match self.statements.before(body, position) {
            (_, Some(containing)) if self.statements.is_compound(containing) => body,
            (before, _) => before,
        }
    }

    /// Whether the call stands in no function or lambda of the module.
    fn runs_with_module(&self, caller: Option<&str>, position: Option<Position>) -> bool {
        let caller = caller.unwrap_or(self.module_qn);
        let closures = self.statements.closures(self.module_qn, caller, position);
        closures
            .is_some_and(|closures| closures.functions.is_empty() && closures.lambdas.is_empty())
    }

    /// `_py_visible_wildcard_entries`.
    fn brought(&self, body: &[Id]) -> Entries {
        let mut entries = Entries::default();
        for at in self.statements.binding(body, self.name).into_iter().rev() {
            let step = self.brought_by(body[at]);
            if step.is_exact && entries.is_empty() {
                return Entries::default();
            }
            entries.is_open |= step.is_open;
            entries.names.extend(step.name);
            if step.is_last {
                break;
            }
        }
        entries
    }

    /// `_py_visible_wildcard_step`.
    fn brought_by(&self, id: Id) -> Brought {
        let last = |name: String| Brought {
            name: Some(name),
            is_last: true,
            ..Brought::default()
        };
        if self.statements.defines(id, self.name) {
            return last(self.own());
        }
        let Some(import) = self.statements.import(id) else {
            return Brought::default();
        };
        if let Some(target) = self.target(import) {
            return last(target);
        }
        if !import.star {
            return Brought::default();
        }
        // `_py_wildcard_stmt_entry`.
        let Some(source) = self.imports.source_of(import, self.module_qn) else {
            return Brought {
                is_open: true,
                ..Brought::default()
            };
        };
        let export = self.imports.export(&source, self.name.text);
        let star = self
            .imports
            .walk(Some(self.own()))
            .star(&source, self.name.text);
        if export == Export::Kept || !star.shadows {
            return Brought::default();
        }
        let is_exact = star.found.is_some();
        Brought {
            name: Some(joined(&source, self.name.text)),
            is_open: export == Export::Unknown,
            is_last: export == Export::Listed || is_exact,
            is_exact,
        }
    }

    /// `_py_unmapped_scope_entries`: what the name may be where no import
    /// binds it for sure.
    fn unmapped(&self, caller: Option<&str>, position: Option<Position>) -> Entries {
        let caller = caller.filter(|caller| !caller.is_empty());
        let scoped = match caller {
            Some(caller) => self.outer(caller, position),
            None => self.of_class_entries(&self.statements.body, position),
        };
        if let Some(scoped) = scoped {
            return scoped;
        }
        if let Some(written) = self.written_by_functions(caller) {
            return written;
        }
        if let Some(position) = position.filter(|_| self.runs_with_module(caller, position)) {
            let reaching = self.reaching(&self.statements.body, position);
            if reaching.targets.is_empty() {
                return Entries::default();
            }
            let mut names = reaching.targets;
            names.extend(reaching.other.then(|| self.own()));
            return Entries {
                names,
                is_open: reaching.other,
            };
        }
        let mut entries = Entries::default();
        if self.is_ambiguous(caller, position) {
            entries.names.push(self.own());
        }
        entries
    }

    /// What the class the call stands right in leaves open
    /// (`_py_class_suite_entries`), with the module's own name where it did
    /// not surely bind it; None where it says nothing.
    fn of_class_entries(&self, body: &[Id], position: Option<Position>) -> Option<Entries> {
        let (mut entries, is_overwritten) = self.in_class(body, position);
        if !is_overwritten && !entries.is_empty() {
            entries.names.push(self.own());
        }
        (is_overwritten || !entries.is_empty()).then_some(entries)
    }

    /// `_py_class_suite_entries`, and whether the class surely bound the name.
    fn in_class(&self, body: &[Id], position: Option<Position>) -> (Entries, bool) {
        let class = position.and_then(|position| {
            let class = self.statements.class_body(body, position)?;
            Some(self.reaching(class, position))
        });
        let reaching = class.unwrap_or_default();
        let entries = Entries {
            names: reaching.targets,
            is_open: reaching.other,
        };
        (entries, reaching.overwritten)
    }

    /// `_py_global_nonlocal_entries`: what the scopes around the call leave
    /// open; None where they say nothing.
    fn outer(&self, caller: &str, position: Option<Position>) -> Option<Entries> {
        let closures = self.statements.closures(self.module_qn, caller, position)?;
        if closures.lambdas.iter().any(|inner| inner.takes(self.name)) {
            return Some(Entries {
                names: Vec::new(),
                is_open: true,
            });
        }
        let (mut entries, is_overwritten) = self.in_class(closures.body, position);
        if !is_overwritten {
            let is_in_class = !entries.is_empty();
            let position = position.filter(|_| closures.lambdas.is_empty());
            let (around, is_settled) = self.in_functions(&closures.functions, position);
            entries.add(around);
            if !is_settled && is_in_class {
                entries.names.push(self.own());
            }
        }
        (!entries.is_empty()).then_some(entries)
    }

    /// `_py_walk_enclosing_entries`, and whether one of the functions settled
    /// whose the name is.
    fn in_functions(&self, functions: &[&Function], position: Option<Position>) -> (Entries, bool) {
        let mut entries = Entries::default();
        for (at, function) in functions.iter().rev().enumerate() {
            let Some(outer) = self.statements.outer(function, self.name) else {
                let position = position.filter(|_| at == 0);
                if let Some(owned) = self.owned(function, position) {
                    entries.add(owned);
                    return (entries, true);
                }
                continue;
            };
            entries.add(self.written_by(function));
            if outer == Outer::Global {
                // `_py_finalize_global_entries`.
                entries.add(self.written_globally());
                if !entries.is_empty() {
                    entries.names.push(self.own());
                }
                return (entries, true);
            }
        }
        (entries, false)
    }

    /// `_py_outer_owner_entries`: what a function that has the name for
    /// itself binds it to.
    fn owned(&self, function: &Function, position: Option<Position>) -> Option<Entries> {
        let bound = self.statements.bound(&function.body, self.name);
        let has_parameter = self.statements.has_parameter(function, self.name);
        if bound.state == State::Unbound && !has_parameter {
            return None;
        }
        let mut entries = match position {
            None => Entries {
                names: self.targets_in(&function.body),
                is_open: has_parameter || !matches!(bound.state, State::Unbound | State::Imported),
            },
            Some(position) => {
                let reaching = self.reaching(&function.body, position);
                Entries {
                    names: reaching.targets,
                    is_open: reaching.other || (has_parameter && !reaching.overwritten),
                }
            }
        };
        for writer in self.statements.nonlocal_writers(function, self.name) {
            entries.add(self.written_by(writer));
        }
        Some(entries)
    }

    /// `_py_scope_write_entries`.
    fn written_by(&self, function: &Function) -> Entries {
        let bound = self.statements.bound(&function.body, self.name);
        if bound.state == State::Unbound {
            return Entries::default();
        }
        Entries {
            names: self.targets_in(&function.body),
            is_open: bound.state != State::Imported,
        }
    }

    /// `_py_all_global_writer_entries`.
    fn written_globally(&self) -> Entries {
        let mut entries = Entries::default();
        for writer in self.statements.global_writers(self.name) {
            entries.add(self.written_by(writer));
        }
        entries
    }

    /// `_py_module_global_fallback_entries`.
    fn written_by_functions(&self, caller: Option<&str>) -> Option<Entries> {
        if caller.is_some_and(|caller| self.has_its_own(caller)) {
            return None;
        }
        let mut entries = self.written_globally();
        let imports = || self.statements.module_imports(self.name);
        if entries.names.is_empty() && !(entries.is_open && imports()) {
            return None;
        }
        entries.names.push(self.own());
        Some(entries)
    }

    /// `_py_caller_shadows_module_import`: whether a function around the call
    /// has the name for itself (`_py_enclosing_scope_state`).
    fn has_its_own(&self, caller: &str) -> bool {
        let Some(functions) = self.statements.enclosing(self.module_qn, caller) else {
            return self.is_local;
        };
        for function in functions.into_iter().rev() {
            let bound = self.statements.bound(&function.body, self.name);
            let is_bound = bound.state != State::Unbound;
            match self.statements.outer(function, self.name) {
                Some(_) if is_bound => return true,
                Some(Outer::Global) => return false,
                Some(Outer::Nonlocal) => {}
                None if is_bound || self.statements.has_parameter(function, self.name) => {
                    return true;
                }
                None => {}
            }
        }
        false
    }

    /// `_py_module_has_ambiguous_import`.
    fn is_ambiguous(&self, caller: Option<&str>, position: Option<Position>) -> bool {
        if caller.is_some_and(|caller| self.has_its_own(caller)) {
            return false;
        }
        let bound = self.bound();
        let statements = self.statements;
        let from = match position {
            Some(position) => statements.containing(&statements.body, position),
            None => Some(0),
        };
        if bound.count > 1
            && (self.imports.is_in_circle(self.module_qn)
                || statements.may_run_before_rebind(self.name, from))
        {
            return true;
        }
        bound.state == State::Uncertain && statements.module_imports(self.name)
    }
}
