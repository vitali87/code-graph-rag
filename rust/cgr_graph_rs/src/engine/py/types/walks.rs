//! The walks the types of a function's variables are read by: what each
//! binding form binds, where, and which binding of a name decides
//! (`codebase_rag/parsers/py/ast_analyzer.py`).

use std::collections::{BTreeMap, BTreeSet, HashMap, HashSet};

use super::scopes::{
    bindings_in, capture_targets, parameter_names, pattern_names, COMPREHENSIONS, IMPORTS,
    NESTED_SCOPES,
};
use super::syntax_node::Syn;
use super::Types;
use crate::engine::py::{kind_of, syntax as py};
use crate::trees::Preorder;

/// What a walrus is bound in: a lambda is a scope for it, a comprehension is
/// none (PEP 572).
const WALRUS_SCOPES: [&str; 4] = [
    py::FUNCTION_DEFINITION,
    py::CLASS_DEFINITION,
    py::MODULE,
    py::LAMBDA,
];

/// Each node of a kind under `node`, itself included, in source order.
pub fn of_kind<'f>(node: Syn<'f>, kind: &str) -> Vec<Syn<'f>> {
    let nodes = Preorder::new(node.node).filter(|node| kind_of(*node) == kind);
    nodes.map(|found| node.file.at(found)).collect()
}

/// `_identifier_type`: the type a bare-name value holds in `types`.
pub fn identifier_type(node: Syn<'_>, types: &Types) -> Option<String> {
    let known = node.is(py::IDENTIFIER).then(|| node.text());
    types.get(known?.as_ref()).cloned()
}

/// `_walrus_scope_id`: the def, class, module or lambda whose body a walrus
/// sits in directly.
pub fn walrus_scope(walrus: Syn<'_>) -> Option<usize> {
    let mut around = walrus.around();
    around.find(|node| node.one_of(&WALRUS_SCOPES)).map(Syn::id)
}

/// `_walrus_belongs_to`: whether a walrus binds a name of `scope`'s own: it
/// sits in its body, or in a nested def that declares the name `nonlocal`.
pub fn walrus_belongs_to(walrus: Syn<'_>, scope: Syn<'_>) -> bool {
    let at = walrus_scope(walrus);
    if at == Some(scope.id()) {
        return true;
    }
    if walrus.scope().map(Syn::id) != at || at.is_none() {
        return false;
    }
    let (name, _) = walrus_parts(walrus);
    name.is_some_and(|name| nonlocal_names(walrus, scope).contains(&name))
}

/// `_walrus_parts`: the name and the value of a `named_expression`, its first
/// two children where the grammar gives it no fields.
pub fn walrus_parts(walrus: Syn<'_>) -> (Option<String>, Option<Syn<'_>>) {
    let mut name = walrus.field(py::FIELD_NAME);
    let mut value = walrus.field(py::FIELD_VALUE);
    if name.is_none() || value.is_none() {
        if let [first, second, ..] = walrus.named()[..] {
            (name, value) = (Some(first), Some(second));
        }
    }
    (name.map(|name| name.text().into_owned()), value)
}

/// `_walrus_target_start`: where a walrus's target starts: the point it binds
/// from.
pub fn walrus_target_start(walrus: Syn<'_>) -> usize {
    let target = walrus.field(py::FIELD_NAME).or_else(|| walrus.first());
    target.unwrap_or(walrus).start()
}

/// `_walrus_nodes_under`, in source order: each walrus under `node` that no
/// nested def, class or lambda has for its own.
pub fn walruses_under(node: Syn<'_>) -> Vec<Syn<'_>> {
    let mut found = Vec::new();
    let mut nodes = Preorder::new(node.node);
    nodes.next();
    while let Some(current) = nodes.next() {
        if kind_of(current) == py::NAMED_EXPRESSION {
            found.push(node.file.at(current));
        }
        if NESTED_SCOPES.contains(&kind_of(current)) {
            nodes.skip_children();
        }
    }
    found.sort_by_key(|walrus| walrus.start());
    found
}

/// `_references_any`: whether an identifier under `node` is one of `names`.
pub fn references_any(node: Syn<'_>, names: &BTreeSet<String>) -> bool {
    let identifiers = of_kind(node, py::IDENTIFIER).into_iter();
    identifiers
        .into_iter()
        .any(|identifier| names.contains(identifier.text().as_ref()))
}

/// A with statement's item whose `as` target is one plain name
/// (`WithTarget`).
#[derive(Clone, PartialEq)]
pub struct WithTarget<'f> {
    pub name: String,
    pub manager: Syn<'f>,
    pub is_async: bool,
    pub binds_at: usize,
}

/// `_with_items`.
fn with_items(statement: Syn<'_>) -> Vec<WithTarget<'_>> {
    let is_async = statement.children().iter().any(|child| child.is(py::ASYNC));
    let target = |item: Syn<'_>| -> Option<(String, usize)> {
        let target = item.field(py::FIELD_ALIAS)?.only()?;
        let name = target.is(py::IDENTIFIER).then(|| target.text())?;
        (!name.is_empty()).then(|| (name.into_owned(), target.start()))
    };
    let items = statement.named().into_iter().flat_map(Syn::named);
    items
        .filter_map(|item| item.field(py::FIELD_VALUE))
        .filter(|value| value.is(py::AS_PATTERN))
        .filter_map(|value| {
            let (name, binds_at) = target(value)?;
            Some(WithTarget {
                name,
                manager: value.first()?,
                is_async,
                binds_at,
            })
        })
        .collect()
}

/// `_with_targets`: the with targets `scope`'s own body binds, each only
/// where no later binding there rebinds the name: the map holds one type per
/// name, and the later one describes the value from there on.
pub fn with_targets<'f>(
    scope: Syn<'f>,
    statements: &[Syn<'f>],
    clauses: &[Syn<'f>],
) -> Vec<WithTarget<'f>> {
    let own = statements
        .iter()
        .filter(|statement| statement.scope() == Some(scope));
    let targets: Vec<WithTarget<'f>> = own.flat_map(|statement| with_items(*statement)).collect();
    if targets.is_empty() {
        return targets;
    }
    let last = last_bindings(scope, &aliases_of(clauses));
    let is_last = |target: &WithTarget<'_>| last.get(&target.name) == Some(&target.binds_at);
    targets.into_iter().filter(is_last).collect()
}

/// Where each name is last bound: by the statements of `scope`'s own body, or
/// by one of `aliases`, `case ... as` targets, which the census of a scope's
/// bindings leaves out.
fn last_bindings<'f>(scope: Syn<'f>, aliases: &[Syn<'f>]) -> HashMap<String, usize> {
    let mut last = HashMap::new();
    let bound = bindings_in(scope).into_iter().map(|(_, name)| name);
    for name in bound.chain(aliases.iter().copied()) {
        let text = name.text();
        if !text.is_empty() {
            let at = last.entry(text.into_owned()).or_insert(name.start());
            *at = name.start().max(*at);
        }
    }
    last
}

/// `_pattern_aliases`: the `as t` names under a `case` pattern, at any depth.
fn pattern_aliases(pattern: Syn<'_>) -> Vec<Syn<'_>> {
    let mut nodes = Preorder::new(pattern.node);
    nodes.next();
    nodes
        .filter_map(|node| alias_parts(pattern.file.at(node)))
        .map(|(_, alias)| alias)
        .collect()
}

/// `_alias_parts`: the pattern and the name of a `... as t` pattern.
pub fn alias_parts(node: Syn<'_>) -> Option<(Syn<'_>, Syn<'_>)> {
    let children = node.is(py::AS_PATTERN).then(|| node.named())?;
    match children[..] {
        [pattern, .., alias] if alias.is(py::IDENTIFIER) => Some((pattern, alias)),
        _ => None,
    }
}

/// `_case_patterns`: each of `clauses` that has a pattern, and that.
pub fn case_patterns<'f>(clauses: &[Syn<'f>]) -> Vec<(Syn<'f>, Syn<'f>)> {
    let pattern = |clause: &Syn<'f>| {
        let children = clause.named().into_iter();
        let pattern = children
            .into_iter()
            .find(|child| child.is(py::CASE_PATTERN));
        pattern.map(|pattern| (*clause, pattern))
    };
    clauses.iter().filter_map(pattern).collect()
}

/// The `as` names of `clauses`' patterns (`_alias_positions`).
fn aliases_of<'f>(clauses: &[Syn<'f>]) -> Vec<Syn<'f>> {
    let patterns = case_patterns(clauses).into_iter();
    patterns
        .flat_map(|(_, pattern)| pattern_aliases(pattern))
        .collect()
}

/// `_match_last_bindings`: the last byte at which `scope` binds each name,
/// `case ... as` names included.
pub fn match_last_bindings<'f>(scope: Syn<'f>, clauses: &[Syn<'f>]) -> HashMap<String, usize> {
    last_bindings(scope, &aliases_of(clauses))
}

/// `_case_patterns_in`: the outermost `case` patterns of `scope`'s own body.
fn case_patterns_in(scope: Syn<'_>) -> Vec<Syn<'_>> {
    let mut found = Vec::new();
    let mut nodes = Preorder::new(scope.node);
    nodes.next();
    while let Some(node) = nodes.next() {
        let is_pattern = kind_of(node) == py::CASE_PATTERN;
        if is_pattern {
            found.push(scope.file.at(node));
        }
        if is_pattern || NESTED_SCOPES.contains(&kind_of(node)) {
            nodes.skip_children();
        }
    }
    found
}

/// `_comprehension_last_bindings`: the last byte at which `scope` binds each
/// name, for the comprehension pass, which runs after the assignments'.
pub fn comprehension_last_bindings(scope: Syn<'_>) -> HashMap<String, usize> {
    let patterns = case_patterns_in(scope).into_iter();
    let aliases: Vec<Syn<'_>> = patterns.flat_map(pattern_aliases).collect();
    last_bindings(scope, &aliases)
}

/// `pattern_rebinds`: whether a match alias in `scope`'s own body binds
/// `name`, even where the matched type is unknown.
pub fn pattern_rebinds(scope: Syn<'_>, name: &str) -> bool {
    scope.field(py::FIELD_BODY).is_some()
        && case_patterns_in(scope)
            .into_iter()
            .flat_map(pattern_aliases)
            .any(|alias| alias.spells(name))
}

/// `_pattern_nodes`: every named node under a `case` pattern, itself included.
pub fn pattern_nodes(pattern: Syn<'_>) -> Vec<Syn<'_>> {
    let mut found = Vec::new();
    let mut pending = vec![pattern];
    while let Some(node) = pending.pop() {
        found.push(node);
        pending.extend(node.named());
    }
    found
}

/// `_match_binding_positions`: the bytes at which `clauses` bind each name, by
/// an alias or a capture at any depth of a pattern.
pub fn match_binding_positions(clauses: &[Syn<'_>]) -> HashMap<String, BTreeSet<usize>> {
    let mut positions: HashMap<String, BTreeSet<usize>> = HashMap::new();
    let patterns = case_patterns(clauses).into_iter();
    for node in patterns.flat_map(|(_, pattern)| pattern_nodes(pattern)) {
        let binders = if node.is(py::CASE_PATTERN) {
            capture_targets(node)
        } else {
            alias_parts(node)
                .map(|(_, alias)| alias)
                .into_iter()
                .collect()
        };
        for name in binders {
            let text = name.text();
            if !text.is_empty() {
                let at = positions.entry(text.into_owned()).or_default();
                at.insert(name.start());
            }
        }
    }
    positions
}

/// `_match_pattern_class`, as written: the class a case pattern matches:
/// exactly one class pattern, or a union of those of one class. None where a
/// capture, a value or several classes leave none.
pub fn match_pattern_class(pattern: Syn<'_>) -> Option<String> {
    match pattern.kind() {
        py::CASE_PATTERN => match_pattern_class(pattern.only()?),
        py::CLASS_PATTERN => Some(pattern.first()?.text().into_owned()),
        py::UNION_PATTERN => {
            let members = pattern.named().into_iter().map(match_pattern_class);
            let classes: HashSet<Option<String>> = members.collect();
            if classes.len() == 1 {
                classes.into_iter().next().flatten()
            } else {
                None
            }
        }
        py::AS_PATTERN => match_pattern_class(pattern.first()?),
        _ => None,
    }
}

/// What the match passes decided for a name a `case` alias or capture binds
/// last, and what a with target a factory left untyped decided: a type, or
/// None for none (`_BindingDecisions`).
#[derive(Clone)]
pub struct Decisions {
    /// Where each name is bound last.
    pub last: HashMap<String, usize>,
    /// Where each decision starts to hold: a name's first `case` binding,
    /// every one of which agrees with it, or the with target. A read before
    /// that sees the type the map holds from the earlier binding.
    pub since: HashMap<String, usize>,
    pub types: BTreeMap<String, Option<String>>,
}

impl Decisions {
    /// `reads_at`: the map as a read at `position` sees it.
    pub fn reads_at(&self, types: &Types, position: usize) -> Types {
        let mut view = types.clone();
        let holds = |name: &String| self.since.get(name).is_none_or(|since| position >= *since);
        let held = self.types.iter().filter(|(name, _)| holds(name));
        for (name, decided) in held {
            write(&mut view, name, decided.as_deref());
        }
        view
    }

    /// `apply`: write every decision into the map.
    pub fn apply(&self, types: &mut Types) {
        for (name, decided) in &self.types {
            write(types, name, decided.as_deref());
        }
    }
}

/// Give `name` its type, or take away the one it has.
fn write(types: &mut Types, name: &str, decided: Option<&str>) {
    match decided.filter(|decided| !decided.is_empty()) {
        Some(decided) => types.insert(name.to_owned(), decided.to_owned()),
        None => types.remove(name),
    };
}

/// `_names_bound_by_others`: the names of `names` that a binding in `scope`
/// other than the `literals`, each a binding node and a name, binds too.
pub fn names_bound_by_others(
    scope: Syn<'_>,
    literals: &HashSet<(usize, String)>,
    names: &HashSet<&str>,
) -> HashSet<String> {
    let bound = bindings_in(scope).into_iter();
    let bound = bound.map(|(binder, name)| (binder.id(), name.text().into_owned()));
    bound
        .filter(|binding| names.contains(binding.1.as_str()) && !literals.contains(binding))
        .map(|(_, name)| name)
        .collect()
}

/// `_call_bound_by`: the call a plain `p = call()` binds to its whole target.
pub fn call_bound_by(binder: Syn<'_>) -> Option<Syn<'_>> {
    let target = binder
        .is(py::ASSIGNMENT)
        .then(|| binder.field(py::FIELD_LEFT));
    target
        .flatten()
        .filter(|target| target.is(py::IDENTIFIER))?;
    binder
        .field(py::FIELD_RIGHT)
        .filter(|value| value.is(py::CALL))
}

/// The bindings of `name` in `scope`'s own body: what binds it, and the
/// identifier.
fn bindings_of<'f>(scope: Syn<'f>, name: &str) -> Vec<(Syn<'f>, Syn<'f>)> {
    let bound = bindings_in(scope).into_iter();
    bound
        .filter(|(_, identifier)| identifier.spells(name))
        .collect()
}

/// `_defining_call`: the call an unpacking's right-hand side comes from: the
/// call itself, or for `parsed = f(); a, b = parsed` the one that the nearest
/// earlier binding of the name in the same scope gave it. A nearer binding to
/// anything but a call leaves none.
pub fn defining_call<'f>(right: Syn<'f>, caller: Syn<'f>) -> Option<Syn<'f>> {
    if right.is(py::CALL) {
        return Some(right);
    }
    if !right.is(py::IDENTIFIER) || right.text().is_empty() {
        return None;
    }
    let (binder, _) = nearest_before(caller, &right.text(), right.start())?;
    call_bound_by(binder)
}

/// The last binding of `name` in `caller`'s own body that ends by `before`;
/// of two at one place the one Python's walk meets first.
fn nearest_before<'f>(caller: Syn<'f>, name: &str, before: usize) -> Option<(Syn<'f>, Syn<'f>)> {
    let earlier = bindings_of(caller, name).into_iter();
    let earlier = earlier.filter(|(_, identifier)| identifier.end() <= before);
    // `max` of Python keeps the first of equal ones, Rust's the last.
    earlier
        .rev()
        .max_by_key(|(_, identifier)| identifier.start())
}

/// `_annotates`: whether a binding carries the annotation it binds
/// (`p: T = v`).
pub fn annotates(binder: Syn<'_>) -> bool {
    binder.is(py::ASSIGNMENT) && binder.field(py::FIELD_TYPE).is_some()
}

/// `_supersedes_annotation`: whether anything rebound `name` between its
/// annotation and `before`. The nearest binding before decides; the
/// annotation stands for it only where it is the annotated statement itself,
/// or the assignment a bare `q: T` was declared for. A parameter has no
/// binding in the body, and keeps its annotation.
pub fn supersedes_annotation(name: &str, before: usize, caller: Syn<'_>) -> bool {
    nearest_before(caller, name, before)
        .is_some_and(|(binder, _)| !annotates(binder) && !declared_before(name, binder, caller))
}

/// `_declared_before`: whether `binder` is the first binding after the
/// nearest bare `name: T` before it.
fn declared_before(name: &str, binder: Syn<'_>, caller: Syn<'_>) -> bool {
    let bindings = bindings_of(caller, name);
    let binders = || bindings.iter().map(|(other, _)| *other);
    let declarations = binders().filter(|other| {
        annotates(*other) && other.field(py::FIELD_RIGHT).is_none() && other.end() <= binder.start()
    });
    let Some(declared) = declarations.map(Syn::end).max() else {
        return false;
    };
    let after = binders().filter(|other| !annotates(*other) && other.start() >= declared);
    after.map(Syn::start).min() == Some(binder.start())
}

/// `_returns_for`: whether a `return` returns for `function` rather than for
/// a def or class nested in it.
pub fn returns_for<'f>(statement: Syn<'f>, function: Syn<'f>) -> bool {
    !function.is(py::FUNCTION_DEFINITION) || statement.scope() == Some(function)
}

/// `_nonlocal_names`: the names `binding` rebinds in `scope` through a
/// `nonlocal` of its own body.
pub fn nonlocal_names(binding: Syn<'_>, scope: Syn<'_>) -> BTreeSet<String> {
    let Some(own) = binding.scope().filter(|own| own.id() != scope.id()) else {
        return BTreeSet::new();
    };
    let facts = own.facts();
    let names = facts.nonlocals.iter();
    names
        .filter(|name| owned_by(own, name, scope))
        .cloned()
        .collect()
}

/// `_owned_by`: whether a `nonlocal name` in `own` rebinds `scope`'s: the
/// nearest function around that binds the name without declaring it is the
/// one, or `scope` where none does.
fn owned_by(own: Syn<'_>, name: &str, scope: Syn<'_>) -> bool {
    for node in own.around() {
        if node.is(py::FUNCTION_DEFINITION) {
            let facts = node.facts();
            let declares = facts.declared.iter().any(|declared| declared == name);
            if (facts.binds(name) || facts.takes(name)) && !declares {
                return node.id() == scope.id();
            }
        }
        if node.id() == scope.id() {
            break;
        }
    }
    true
}

/// `_belongs_to`: whether an assignment or `for` binds into `scope`'s own
/// names: it sits in its body, or rebinds one of them through `nonlocal`.
pub fn belongs_to(binding: Syn<'_>, scope: Syn<'_>) -> bool {
    if binding.scope().map(Syn::id) == Some(scope.id()) {
        return true;
    }
    let Some(left) = binding.field(py::FIELD_LEFT) else {
        return false;
    };
    let declared = nonlocal_names(binding, scope);
    !declared.is_empty()
        && pattern_names(left)
            .into_iter()
            .any(|name| declared.contains(name.text().as_ref()))
}

/// `_comprehension_names`: the names a comprehension's `for` clauses bind.
pub fn comprehension_names(comprehension: Syn<'_>) -> BTreeSet<String> {
    let clauses = comprehension.children().into_iter();
    clauses
        .filter(|clause| clause.is(py::FOR_IN_CLAUSE))
        .filter_map(|clause| clause.field(py::FIELD_LEFT))
        .flat_map(pattern_names)
        .map(|name| name.text().into_owned())
        .filter(|name| !name.is_empty())
        .collect()
}

/// `_inner_scope_bindings`: what a comprehension's `for` targets or a
/// lambda's parameters bind.
pub fn inner_scope_bindings(scope: Syn<'_>) -> Vec<String> {
    if scope.is(py::LAMBDA) {
        return parameter_names(scope);
    }
    comprehension_names(scope).into_iter().collect()
}

/// `_binds_only_its_own_class`: whether `name` is a class the nearest def
/// that binds it defines, and nothing else there.
pub fn binds_only_its_own_class(caller: Syn<'_>, name: &str) -> bool {
    let functions = std::iter::once(caller).chain(caller.around());
    for scope in functions.filter(|scope| scope.is(py::FUNCTION_DEFINITION)) {
        if scope.facts().takes(name) {
            return false;
        }
        let bound = bindings_of(scope, name);
        if !bound.is_empty() {
            return bound
                .iter()
                .all(|(binder, _)| binder.is(py::CLASS_DEFINITION));
        }
    }
    false
}

/// `_reimported`: whether `target`, what the import map has for a name, is
/// what one of `paths` binds it to.
fn is_reimported(target: Option<&str>, paths: &[String]) -> bool {
    let Some(target) = target.filter(|target| !target.is_empty()) else {
        return false;
    };
    let ends = |path: &String| {
        let before = target.strip_suffix(path.as_str());
        before.is_some_and(|before| before.is_empty() || before.ends_with('.'))
    };
    paths.iter().any(|path| !path.is_empty() && ends(path))
}

/// `_locally_bound_names`: every name the caller's body reads as a local: its
/// parameters, what its own statements bind, and what each def around it
/// binds. A body-level import that `target`, the import map, reflects is a
/// re-import and no shadow.
pub fn locally_bound_names<'a>(
    caller: Syn<'_>,
    target: impl Fn(&str) -> Option<&'a str>,
) -> HashSet<String> {
    let mut names: HashSet<String> = HashSet::new();
    // What an inner def declares `global` is the module's name for it and for
    // the defs in it, whatever the defs further out bind.
    let mut module_names: HashSet<String> = HashSet::new();
    let around = caller
        .around()
        .filter(|node| node.is(py::FUNCTION_DEFINITION));
    for scope in std::iter::once(caller).chain(around) {
        let facts = scope.facts();
        let declares = |name: &String| facts.declared.binary_search(name).is_ok();
        let plain = facts.plain.iter().filter(|name| !declares(name));
        let shadows = facts
            .conditional
            .iter()
            .filter(|(name, paths)| !declares(name) && !is_reimported(target(name), paths));
        let bound = facts.params.iter().chain(plain);
        let bound = bound.chain(shadows.map(|(name, _)| name));
        names.extend(bound.filter(|name| !module_names.contains(*name)).cloned());
        let declared = facts.declared.iter();
        module_names.extend(
            declared
                .filter(|name| !facts.is_nonlocal(name) && !names.contains(*name))
                .cloned(),
        );
    }
    names
}

/// `is_name_shadowed_at`: whether `name` at `node` is a comprehension's, a
/// lambda's, a function's or a class body's own around it.
pub fn is_name_shadowed_at<'a>(
    node: Syn<'_>,
    name: &str,
    target: impl Fn(&str) -> Option<&'a str> + Copy,
) -> bool {
    let mut in_nested_function = false;
    let mut child = node;
    for scope in node.around() {
        let is_body = || scope.field(py::FIELD_BODY) == Some(child);
        let holds = |names: Vec<String>| names.iter().any(|held| held == name);
        let (shadows, enters) = match scope.kind() {
            kind if COMPREHENSIONS.contains(&kind) && !in_first_iterable(node, scope) => {
                (holds(inner_scope_bindings(scope)), true)
            }
            py::LAMBDA if is_body() => (holds(inner_scope_bindings(scope)), true),
            py::FUNCTION_DEFINITION if is_body() => {
                (locally_bound_names(scope, target).contains(name), true)
            }
            py::CLASS_DEFINITION if !in_nested_function && is_body() => {
                (locally_bound_names(scope, target).contains(name), false)
            }
            _ => (false, false),
        };
        if shadows {
            return true;
        }
        in_nested_function |= enters;
        child = scope;
    }
    false
}

/// `_in_first_comprehension_iterable`: whether `node` is in the iterable of a
/// comprehension's first clause, which runs in the scope around it.
fn in_first_iterable(node: Syn<'_>, comprehension: Syn<'_>) -> bool {
    let clauses = comprehension.named().into_iter();
    let first = clauses
        .into_iter()
        .find(|child| child.is(py::FOR_IN_CLAUSE));
    let iterable = first.and_then(|clause| clause.field(py::FIELD_RIGHT));
    iterable
        .is_some_and(|iterable| iterable.start() <= node.start() && node.end() <= iterable.end())
}

/// `_import_binding_path`: the path an import binds `name` to, its leading
/// dots dropped.
fn import_binding_path(statement: Syn<'_>, name: &str) -> Option<String> {
    let module = statement.field(py::FIELD_MODULE_NAME);
    let written = module.map(|module| module.text());
    let prefix = written.as_deref().unwrap_or("").trim_start_matches('.');
    let items = statement.named().into_iter();
    let mut items = items.filter(|item| Some(item.id()) != module.map(Syn::id));
    let leaf = items.find_map(|item| {
        let (bound, leaf) = match item.kind() {
            py::ALIASED_IMPORT => {
                let alias = item.field(py::FIELD_ALIAS)?.text().into_owned();
                (alias, item.field(py::FIELD_NAME)?.text().into_owned())
            }
            py::DOTTED_NAME if module.is_some() => {
                let text = item.text().into_owned();
                (text.clone(), text)
            }
            py::DOTTED_NAME => {
                let text = item.text();
                let first = text.split('.').next().unwrap_or_default().to_owned();
                (first.clone(), first)
            }
            _ => return None,
        };
        (bound == name && !leaf.is_empty()).then_some(leaf)
    })?;
    Some(if prefix.is_empty() {
        leaf
    } else {
        format!("{prefix}.{leaf}")
    })
}

/// `_deleted_names`: each name a `del a, b` unbinds.
fn deleted_names(statement: Syn<'_>) -> Vec<Syn<'_>> {
    let targets = statement.named().into_iter().flat_map(|target| {
        if target.is(py::EXPRESSION_LIST) {
            target.named()
        } else {
            vec![target]
        }
    });
    targets.flat_map(pattern_names).collect()
}

/// `_single_module_bindings`: what alone binds each name of the module, on
/// every way through it; a name written again, deleted, or declared `global`
/// in a def has none. Nor has one a def declares `nonlocal`, which is none of
/// the module's, where the file holds the word `global` too.
pub(super) fn single_module_bindings(root: Syn<'_>) -> HashMap<String, Syn<'_>> {
    let mut bound = bindings_in(root);
    let mut pending = root.children();
    while let Some(node) = pending.pop() {
        if node.is(py::DELETE_STATEMENT) {
            bound.extend(deleted_names(node).into_iter().map(|name| (node, name)));
        }
        if !node.one_of(&NESTED_SCOPES) {
            pending.extend(node.children());
        }
    }
    let mut bindings: HashMap<String, Option<Syn<'_>>> = HashMap::new();
    for (binder, name) in bound {
        let text = name.text();
        if text.is_empty() {
            continue;
        }
        let known = bindings.entry(text.into_owned());
        known.and_modify(|held| *held = None).or_insert_with(|| {
            let wrappers = [py::EXPRESSION_STATEMENT, py::DECORATED_DEFINITION];
            let outer = binder.parent();
            let statement = outer.filter(|outer| outer.one_of(&wrappers));
            let parent = statement.map_or(outer, Syn::parent);
            (parent == Some(root)).then_some(binder)
        });
    }
    let source = root.file.source;
    if source.windows(GLOBAL.len()).any(|word| word == GLOBAL) {
        for name in declared_anywhere_in(root) {
            bindings.remove(&name);
        }
    }
    let sole = bindings.into_iter();
    sole.filter_map(|(name, binder)| Some((name, binder?)))
        .collect()
}

/// `_declared_anywhere_in`: every name a `global` or `nonlocal` under `scope`
/// declares, its nested defs' included.
fn declared_anywhere_in(scope: Syn<'_>) -> HashSet<String> {
    let mut statements = of_kind(scope, py::GLOBAL_STATEMENT);
    statements.extend(of_kind(scope, py::NONLOCAL_STATEMENT));
    let names = statements.into_iter().flat_map(Syn::named);
    names
        .filter(|name| name.is(py::IDENTIFIER))
        .map(|name| name.text().into_owned())
        .filter(|name| !name.is_empty())
        .collect()
}

/// `cs.PY_TYPEVAR_FUNCTIONS`.
pub const TYPEVARS: [&str; 2] = ["typing.TypeVar", "typing_extensions.TypeVar"];
const BOUND: &str = "bound";
const GLOBAL: &[u8] = b"global";

/// `_makes_a_typevar`: whether a call is `TypeVar(...)` as the module imports
/// it.
fn makes_a_typevar(call: Syn<'_>, bindings: &HashMap<String, Syn<'_>>) -> bool {
    let Some(function) = call.field(py::FIELD_FUNCTION) else {
        return false;
    };
    let function = function.text();
    let (head, rest) = function.split_at(function.find('.').unwrap_or(function.len()));
    let Some(imported) = bindings.get(head).filter(|held| held.one_of(&IMPORTS)) else {
        return false;
    };
    let module = imported.field(py::FIELD_MODULE_NAME);
    if module.is_some_and(|module| module.text().starts_with('.')) {
        return false;
    }
    let path = import_binding_path(*imported, head);
    path.is_some_and(|path| TYPEVARS.contains(&format!("{path}{rest}").as_str()))
}

/// The value of `bound=` among a call's arguments.
pub fn bound_argument(call: Syn<'_>) -> Option<String> {
    let arguments = call.field(py::FIELD_ARGUMENTS)?.named().into_iter();
    let bound = arguments.into_iter().filter(|argument| {
        argument.is(py::KEYWORD_ARGUMENT)
            && argument
                .field(py::FIELD_NAME)
                .is_some_and(|name| name.spells(BOUND))
    });
    let values = bound.map(|argument| argument.field(py::FIELD_VALUE));
    values
        .map(|value| value.map_or_else(String::new, |value| value.text().into_owned()))
        .find(|value| !value.is_empty())
}

/// `_typevar_bound` of `ast_analyzer.py`: the class of its own module that
/// bounds the TypeVar `name`, which a top-level function's annotation names.
pub fn own_typevar_bound(function: Syn<'_>, name: &str) -> Option<String> {
    let scope = function.scope().filter(|scope| scope.is(py::MODULE))?;
    let children = function.named().into_iter();
    if children
        .into_iter()
        .any(|child| child.is(py::TYPE_PARAMETER))
    {
        return None;
    }
    let bindings = scope.file.bindings();
    let call = call_bound_by(*bindings.get(name)?)?;
    if !makes_a_typevar(call, &bindings) {
        return None;
    }
    let bound = bound_argument(call)?;
    let bound = bound.trim_matches(['"', '\'']);
    let declared = bindings.get(bound)?;
    declared.is(py::CLASS_DEFINITION).then(|| bound.to_owned())
}
