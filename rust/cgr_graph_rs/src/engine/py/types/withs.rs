//! The type of a `with` statement's `as` target
//! (`codebase_rag/parsers/py/with_analyzer.py`): what the manager's
//! `__enter__` returns, or the class entered where nothing in the project
//! defines that; and for a `@contextmanager` factory what the generator
//! yields.

use std::collections::{BTreeMap, BTreeSet, HashSet};

use super::annotations::{annotation_text, is_dotted_name, split_top_level, unquoted, COMMA};
use super::answers::Answered;
use super::infer::Infer;
use super::lookups::head_of;
use super::returns::{is_capitalised, return_statements, CLS, SELF};
use super::scopes::{binding_targets, own_identifier, pattern_names};
use super::syntax_node::Syn;
use super::traversal::{bound_name, call_head};
use super::walks::WithTarget;
use super::Types;
use crate::engine::ignore::python_str::strip;
use crate::engine::merge::Label;
use crate::engine::py::syntax as py;
use crate::trees::Preorder;

const DOT: char = '.';
const OPEN: char = '(';
const ENTER: &str = "__enter__";
const ASYNC_ENTER: &str = "__aenter__";
const SELF_TYPE: &str = "Self";
/// `cs.PY_CONTEXTMANAGER_DECORATOR_QNS`.
const FACTORY_DECORATORS: [&str; 2] = [
    "contextlib.contextmanager",
    "contextlib.asynccontextmanager",
];
/// The annotations whose first argument is what a generator yields
/// (`cs.PY_GENERATOR_ANNOTATIONS`), and the modules they are imported from
/// (`cs.PY_GENERATOR_ANNOTATION_QNS`).
const GENERATORS: [&str; 4] = ["Iterator", "Generator", "AsyncIterator", "AsyncGenerator"];
const GENERATOR_MODULES: [&str; 3] = ["typing", "typing_extensions", "collections.abc"];
/// What may leave out a part of it (`cs.PY_MAYBE_SKIPPED_TYPES`).
const MAYBE_SKIPPED: [&str; 8] = [
    py::BOOLEAN_OPERATOR,
    py::CASE_CLAUSE,
    py::CONDITIONAL_EXPRESSION,
    py::DICTIONARY_COMPREHENSION,
    py::ELIF_CLAUSE,
    py::GENERATOR_EXPRESSION,
    py::LIST_COMPREHENSION,
    py::SET_COMPREHENSION,
];
const NESTED: [&str; 3] = [py::FUNCTION_DEFINITION, py::CLASS_DEFINITION, py::LAMBDA];

/// A function and the module it is defined in.
type Defined<'f> = (Syn<'f>, String);

/// `_own_yield_values`: what a generator yields itself, None for a bare
/// `yield`.
fn yielded(definition: Syn<'_>) -> Vec<Option<Syn<'_>>> {
    let Some(body) = definition.field(py::FIELD_BODY) else {
        return Vec::new();
    };
    let mut found = Vec::new();
    let mut nodes = Preorder::new(body.node);
    nodes.next();
    while let Some(node) = nodes.next() {
        let is_yield = node.kind() == py::YIELD;
        if is_yield {
            found.push(body.file.at(node).first());
        }
        if is_yield || NESTED.contains(&node.kind()) {
            nodes.skip_children();
        }
    }
    found
}

/// `_always_runs_before`: whether `binding` runs on every way to `position`:
/// the block that holds it holds that too.
fn always_runs_before(binding: Syn<'_>, position: usize) -> bool {
    for outer in binding.around() {
        if outer.one_of(&MAYBE_SKIPPED) {
            return false;
        }
        if outer.is(py::BLOCK) {
            return outer.start() <= position && position < outer.end();
        }
    }
    false
}

/// `first_parameter`: a def's first parameter, past a comment.
pub fn first_parameter(function: Syn<'_>) -> Option<Syn<'_>> {
    let parameters = function.field(py::FIELD_PARAMETERS)?.named().into_iter();
    parameters
        .into_iter()
        .find(|parameter| !parameter.is(py::COMMENT))
}

/// `_constructs_by_name`: whether the manager is a call of a capitalised
/// name.
fn constructs_by_name(manager: Syn<'_>) -> bool {
    let callee = manager
        .is(py::CALL)
        .then(|| manager.field(py::FIELD_FUNCTION));
    callee
        .flatten()
        .filter(|callee| callee.one_of(&[py::IDENTIFIER, py::ATTRIBUTE]))
        .is_some_and(|callee| is_capitalised(callee.text().rsplit(DOT).next().unwrap_or("")))
}

/// The bindings a factory's own body makes up to a `yield` (`_FactoryCensus`):
/// what each name may hold, and its type while only one is possible.
struct Census {
    before: usize,
    types: Types,
    possible: BTreeMap<String, BTreeSet<Option<String>>>,
}

impl Census {
    fn bind(&mut self, name: &str, found: Option<String>, binding: Syn<'_>) {
        if always_runs_before(binding, self.before) {
            self.possible
                .insert(name.to_owned(), BTreeSet::from([found]));
        } else {
            // Skipped, it leaves the value the name held before.
            let unknown = || BTreeSet::from([None]);
            let possible = self.possible.entry(name.to_owned());
            possible.or_insert_with(unknown).insert(found);
        }
        let possible = &self.possible[name];
        match possible.first() {
            Some(Some(only)) if possible.len() == 1 && !only.is_empty() => {
                self.types.insert(name.to_owned(), only.clone());
            }
            _ => {
                self.types.remove(name);
            }
        }
    }

    /// `_bind_unread`: every other binding form gives a name what the census
    /// does not read.
    fn bind_unread(&mut self, node: Syn<'_>) {
        for name in binding_targets(node).into_iter().flat_map(pattern_names) {
            if !name.text().is_empty() {
                self.bind(&name.text(), None, node);
            }
        }
        let alias = node.is(py::AS_PATTERN).then(|| node.last()).flatten();
        if let Some(name) = alias.and_then(bound_name) {
            self.bind(&name, None, node);
        }
    }
}

/// An assignment's or a walrus's target and value.
type Pair<'f> = (Option<Syn<'f>>, Option<Syn<'f>>);

/// `_binding_pair`.
fn binding_pair(node: Syn<'_>) -> Option<Pair<'_>> {
    let fields = match node.kind() {
        py::ASSIGNMENT => (py::FIELD_LEFT, py::FIELD_RIGHT),
        py::NAMED_EXPRESSION => (py::FIELD_NAME, py::FIELD_VALUE),
        _ => return None,
    };
    Some((node.field(fields.0), node.field(fields.1)))
}

impl<'f> Infer<'f> {
    /// `_type_with_targets`: type each target, and return those whose manager
    /// has no type yet. One of a factory whose yields name no single type is
    /// left untyped and added to `dropped`.
    pub fn type_with_targets(
        &self,
        targets: Vec<WithTarget<'f>>,
        types: &mut Types,
        module_qn: &str,
        dropped: &mut HashSet<String>,
    ) -> Answered<Vec<WithTarget<'f>>> {
        let mut pending = Vec::new();
        for target in targets {
            if let Some((factory, owner)) = self.decorated_factory(target.manager, module_qn) {
                match self.factory_yields(factory, &owner)? {
                    Some(entered) => {
                        types.insert(target.name, entered);
                    }
                    None => {
                        types.remove(&target.name);
                        dropped.insert(target.name);
                    }
                }
                continue;
            }
            // `_manager_type`.
            let manager = target.manager;
            let manager = if manager.is(py::IDENTIFIER) {
                types.get(manager.text().as_ref()).cloned()
            } else {
                match self.simple_type(manager, module_qn) {
                    Some(found) => Some(found),
                    None => self.complex_type(manager, module_qn, types)?,
                }
            };
            let Some(manager) = manager.filter(|manager| !manager.is_empty()) else {
                pending.push(target);
                continue;
            };
            if let Some(entered) = self.entered_type(&target, manager, module_qn)? {
                types.insert(target.name, entered);
            }
        }
        Ok(pending)
    }

    /// `_entered_type`.
    fn entered_type(
        &self,
        target: &WithTarget<'f>,
        manager: String,
        module_qn: &str,
    ) -> Answered<Option<String>> {
        let Some(class) = self.indexed_class(&manager, module_qn, Some(target.manager)) else {
            // An external class's `__enter__` cannot be read: it gives an
            // instance, by convention, but for what a factory returns.
            let is_class = constructs_by_name(target.manager) && self.is_class_path(&manager);
            return Ok(is_class.then_some(manager));
        };
        let dunder = if target.is_async { ASYNC_ENTER } else { ENTER };
        for owner in self.view.order(&class) {
            let method_qn = format!("{owner}{DOT}{dunder}");
            if let Some(method) = self.method_node(&method_qn) {
                let entered = self.enter_returns(method, &method_qn, &class)?;
                // The class entered keeps the manager's spelling.
                let is_own = entered.as_ref() == Some(&class);
                return Ok(if is_own { Some(manager) } else { entered });
            }
        }
        Ok(Some(manager))
    }

    /// `_is_class_path`: a plain or dotted name.
    fn is_class_path(&self, name: &str) -> bool {
        is_dotted_name(name, self.view.interpreter)
    }

    /// `_decorated_contextmanager`: the `@contextmanager` factory a manager
    /// calls, and its module.
    fn decorated_factory(&self, manager: Syn<'f>, module_qn: &str) -> Option<Defined<'f>> {
        let callee = manager
            .is(py::CALL)
            .then(|| manager.field(py::FIELD_FUNCTION))??;
        if self.is_bound_around(callee, manager, module_qn) {
            return None;
        }
        let text = callee.text();
        let found = match callee.kind() {
            py::IDENTIFIER if !text.is_empty() => self.factory_function(&text, module_qn),
            py::ATTRIBUTE => match text.split_once(DOT)? {
                (SELF | CLS, method) if !method.contains(DOT) => {
                    self.factory_method(method, manager, module_qn)
                }
                (head, rest) => self.factory_by_import(head, rest, module_qn),
            },
            _ => None,
        };
        found.filter(|(definition, owner)| self.is_factory(*definition, owner))
    }

    /// `_defined_function`.
    fn defined_function(&self, function_qn: &str) -> Option<Defined<'f>> {
        if !self.view.is(function_qn, Label::Function) {
            return None;
        }
        let definition = self.function_node(function_qn)?;
        let (owner, _) = function_qn.rsplit_once(DOT)?;
        Some((definition, owner.to_owned()))
    }

    /// `_module_function_factory`.
    fn factory_function(&self, name: &str, module_qn: &str) -> Option<Defined<'f>> {
        let own = self.defined_function(&format!("{module_qn}{DOT}{name}"));
        own.or_else(|| {
            let imported = self.view.imported(module_qn, name)?;
            self.defined_function(&self.view.follow(imported))
        })
    }

    /// `_own_method_factory`: an inherited one is found as an inherited
    /// `__enter__` is.
    fn factory_method(
        &self,
        method: &str,
        manager: Syn<'f>,
        module_qn: &str,
    ) -> Option<Defined<'f>> {
        // `_enclosing_class_qn`.
        let class = manager
            .around()
            .find(|outer| outer.is(py::CLASS_DEFINITION))?;
        let class = class.field(py::FIELD_NAME)?.text();
        let order = self.view.order(&format!("{module_qn}{DOT}{class}"));
        order.into_iter().find_map(|owner| {
            let definition = self.method_node(&format!("{owner}{DOT}{method}"))?;
            let module = owner
                .rsplit_once(DOT)
                .map_or(owner.as_str(), |(module, _)| module);
            Some((definition, module.to_owned()))
        })
    }

    /// `_imported_function_factory`.
    fn factory_by_import(&self, head: &str, rest: &str, module_qn: &str) -> Option<Defined<'f>> {
        let target = self.view.target(module_qn, head)?;
        let own = format!("{module_qn}{DOT}{head}");
        let bases = [target, own.as_str()];
        let mut bases = bases.iter().filter(|base| !base.is_empty());
        bases.find_map(|base| {
            let function = self.view.follow(&format!("{base}{DOT}{rest}"));
            self.defined_function(&function)
        })
    }

    /// `_callee_bound_locally`: whether the function around the `with` binds
    /// the callee's first name itself; `self` and `cls` are not counted.
    fn is_bound_around(&self, callee: Syn<'f>, manager: Syn<'f>, module_qn: &str) -> bool {
        let objects = |node: &Syn<'f>| {
            let object = node.is(py::ATTRIBUTE).then(|| node.field(py::FIELD_OBJECT));
            object.flatten()
        };
        let first = std::iter::successors(Some(callee), objects).last();
        let Some(name) = first.and_then(bound_name) else {
            return false;
        };
        if [SELF, CLS].contains(&name.as_str()) {
            return false;
        }
        let mut around = manager.around();
        let caller = around.find(|outer| outer.is(py::FUNCTION_DEFINITION));
        caller.is_some_and(|caller| self.local_names(caller, module_qn).contains(&name))
    }

    /// `_is_contextmanager_factory`.
    fn is_factory(&self, definition: Syn<'f>, owner: &str) -> bool {
        let statement = definition.parent();
        let statement = statement.filter(|outer| outer.is(py::DECORATED_DEFINITION));
        let decorators = statement.map(Syn::named).unwrap_or_default().into_iter();
        decorators
            .filter(|child| child.is(py::DECORATOR))
            .filter_map(|decorator| self.decorator_name(decorator, owner))
            .any(|name| FACTORY_DECORATORS.contains(&name.as_str()))
    }

    /// `_decorator_qn`: what a decorator names by the module's imports; None
    /// for a bare name it does not import.
    fn decorator_name(&self, decorator: Syn<'f>, module_qn: &str) -> Option<String> {
        let spelled: String = decorator.first()?.text().split_whitespace().collect();
        let name = spelled.split(OPEN).next().filter(|name| !name.is_empty())?;
        let (head, rest) = name.split_once(DOT).unwrap_or((name, ""));
        match self.view.target(module_qn, head) {
            Some(target) if rest.is_empty() => Some(target.to_owned()),
            Some(target) => Some(format!("{target}{DOT}{rest}")),
            None => (!rest.is_empty()).then(|| name.to_owned()),
        }
    }

    /// `_contextmanager_yield_type`: by the annotation, else by what the
    /// `yield` expressions give.
    fn factory_yields(&self, definition: Syn<'f>, module_qn: &str) -> Answered<Option<String>> {
        let annotation = definition.field(py::FIELD_RETURN_TYPE);
        let annotated = annotation.and_then(|annotation| {
            let text = annotation.text();
            self.yield_annotation(unquoted(strip(&text)), module_qn)
        });
        match annotated {
            Some(annotated) => Ok(Some(annotated)),
            None => self.yielded_type(definition, module_qn),
        }
    }

    /// `_yield_annotation_type`: `T` of `Iterator[T]` and its like.
    pub fn yield_annotation(&self, text: &str, module_qn: &str) -> Option<String> {
        let (base, arguments) = text.split_once('[')?;
        let arguments = arguments.strip_suffix(']')?;
        if !self.is_generator(strip(base), module_qn) {
            return None;
        }
        let first = split_top_level(arguments, COMMA).into_iter().next()?;
        let first = unquoted(strip(first));
        if first.is_empty() {
            return None;
        }
        self.resolved_type(first, module_qn)
    }

    /// `_is_generator_annotation`.
    fn is_generator(&self, base: &str, module_qn: &str) -> bool {
        if GENERATORS.contains(&base) && self.view.target(module_qn, base).is_none() {
            return true;
        }
        let name = self.annotated_name(base, module_qn);
        name.rsplit_once(DOT).is_some_and(|(module, name)| {
            GENERATOR_MODULES.contains(&module) && GENERATORS.contains(&name)
        })
    }

    /// `annotated_name_qn`: what a dotted name in an annotation stands for, by
    /// the module's imports: `import collections.abc` maps `collections` to
    /// `collections.abc`, whose last parts are not repeated.
    pub fn annotated_name(&self, spelled: &str, module_qn: &str) -> String {
        let mut parts = spelled.split(DOT);
        let head = parts.next().unwrap_or_default();
        let Some(target) = self.view.target(module_qn, head) else {
            return spelled.to_owned();
        };
        let ends = |part: &&str| {
            let before = target.strip_suffix(*part);
            before.is_some_and(|before| before.ends_with(DOT))
        };
        let rest = parts.skip_while(ends);
        std::iter::once(target)
            .chain(rest)
            .collect::<Vec<_>>()
            .join(".")
    }

    /// `_factory_local_types`: what the factory's own bindings give its
    /// locals where it yields at `before`. One that may not run before that
    /// adds a type the name may have.
    fn factory_types(
        &self,
        definition: Syn<'f>,
        module_qn: &str,
        shadowed: &HashSet<String>,
        before: usize,
    ) -> Answered<Types> {
        let mut census = Census {
            before,
            types: Types::new(),
            possible: BTreeMap::new(),
        };
        // A node, and the type read for its value where that is read already:
        // the value's type is read first, then the walruses in it bind, and
        // the target last.
        let children = |node: Syn<'f>| node.children().into_iter().rev().map(|child| (child, None));
        let body = definition.field(py::FIELD_BODY);
        let mut pending: Vec<(Syn<'f>, Option<Option<String>>)> =
            body.into_iter().flat_map(children).collect();
        while let Some((node, read)) = pending.pop() {
            if node.start() > before {
                continue;
            }
            let Some((target, value)) = binding_pair(node) else {
                census.bind_unread(node);
                if !node.one_of(&NESTED) {
                    pending.extend(children(node));
                }
                continue;
            };
            let name = target.and_then(bound_name);
            match (value, read, name) {
                (Some(value), None, name) => {
                    let found = match name {
                        Some(_) => self.factory_value(value, module_qn, &census.types, shadowed)?,
                        None => None,
                    };
                    pending.push((node, Some(found)));
                    pending.push((value, None));
                }
                (_, Some(found), Some(name)) => census.bind(&name, found, node),
                // `t: Thing` declares a type and binds nothing.
                (None, None, Some(_)) => {}
                (_, _, None) => census.bind_unread(node),
            }
        }
        Ok(census.types)
    }

    /// `_factory_value_type`: a call through a name the factory binds itself
    /// is a call through that binding, not the module's of that name.
    fn factory_value(
        &self,
        value: Syn<'f>,
        module_qn: &str,
        types: &Types,
        shadowed: &HashSet<String>,
    ) -> Answered<Option<String>> {
        if let Some(head) = call_head(value) {
            let name = head.text();
            if shadowed.contains(name.as_ref()) && ![SELF, CLS].contains(&name.as_ref()) {
                let is_callee = value.field(py::FIELD_FUNCTION) == Some(head);
                if is_callee || !types.contains_key(name.as_ref()) {
                    return Ok(None);
                }
                return self.complex_type(value, module_qn, types);
            }
        }
        self.read_type(value, module_qn, types)
    }

    /// `_yield_expression_type`: the one type every `yield` gives.
    fn yielded_type(&self, definition: Syn<'f>, module_qn: &str) -> Answered<Option<String>> {
        let mut found: BTreeSet<Option<String>> = BTreeSet::new();
        let shadowed = self.local_names(definition, module_qn);
        for value in yielded(definition) {
            let Some(value) = value else {
                found.insert(None);
                continue;
            };
            let types = self.factory_types(definition, module_qn, &shadowed, value.start())?;
            let given = if value.is(py::IDENTIFIER) {
                types.get(value.text().as_ref()).cloned()
            } else {
                self.factory_value(value, module_qn, &types, &shadowed)?
            };
            found.insert(given.and_then(|given| self.resolved_type(&given, module_qn)));
        }
        Ok(only(found))
    }

    /// `_enter_return_type`: what `__enter__` gives when `class` is entered.
    fn enter_returns(
        &self,
        method: Syn<'f>,
        method_qn: &str,
        class: &str,
    ) -> Answered<Option<String>> {
        let owner = method_qn.rsplitn(3, DOT).last().unwrap_or(method_qn);
        let first = first_parameter(method);
        let receiver = first.and_then(own_identifier);
        let receiver = receiver.map(|name| name.text().into_owned());
        if let Some(annotation) = method.field(py::FIELD_RETURN_TYPE) {
            let text = annotation_text(annotation).unwrap_or_default();
            let text = unquoted(strip(&text));
            // `-> Self`, or `def __enter__(self: T) -> T`.
            let own = first
                .filter(|first| !first.is(py::IDENTIFIER))
                .and_then(|first| first.field(py::FIELD_TYPE))
                .and_then(annotation_text);
            let is_own = own.is_some_and(|own| unquoted(strip(&own)) == text);
            if is_own || text.rsplit(DOT).next() == Some(SELF_TYPE) {
                return Ok(Some(class.to_owned()));
            }
            let declared = self.annotated(text, method_qn);
            return Ok(declared.and_then(|declared| self.resolved_type(&declared, owner)));
        }
        let is_own = |statement: &Syn<'f>| {
            let mut around = statement.around();
            let definition =
                around.find(|outer| outer.one_of(&[py::FUNCTION_DEFINITION, py::CLASS_DEFINITION]));
            definition == Some(method)
        };
        let mut found: BTreeSet<Option<String>> = BTreeSet::new();
        for statement in return_statements(method).into_iter().filter(is_own) {
            found.insert(match statement.first() {
                Some(value) => self.enter_value(value, receiver.as_deref(), class, owner)?,
                None => None,
            });
        }
        Ok(only(found))
    }

    /// `_returned_type`.
    fn enter_value(
        &self,
        value: Syn<'f>,
        receiver: Option<&str>,
        class: &str,
        module_qn: &str,
    ) -> Answered<Option<String>> {
        let receiver = receiver.filter(|receiver| !receiver.is_empty());
        if value.is(py::IDENTIFIER) {
            let is_receiver = receiver.is_some_and(|receiver| value.spells(receiver));
            return Ok(is_receiver.then(|| class.to_owned()));
        }
        // An attribute holds a value of unknown type, not the receiver.
        if !value.is(py::CALL) {
            return Ok(None);
        }
        let known = receiver.map(|receiver| (receiver.to_owned(), class.to_owned()));
        let found = match self.simple_type(value, module_qn) {
            Some(found) => Some(found),
            None => self.complex_type(value, module_qn, &known.into_iter().collect())?,
        };
        Ok(found.and_then(|found| self.resolved_type(&found, module_qn)))
    }

    /// `_resolved_type`: a class as the module names it, spelled so that it
    /// resolves anywhere; None for a builtin, a type variable, a container.
    pub fn resolved_type(&self, name: &str, module_qn: &str) -> Option<String> {
        if let Some(class) = self.indexed_class(name, module_qn, None) {
            return Some(class);
        }
        let path = if name.contains(DOT) {
            name
        } else {
            self.view.imported(module_qn, name)?
        };
        self.is_class_path(path).then(|| path.to_owned())
    }

    /// `_indexed_class_qn`: the project's class `name` is, through re-exports,
    /// read at `scope`.
    pub fn indexed_class(
        &self,
        name: &str,
        module_qn: &str,
        scope: Option<Syn<'f>>,
    ) -> Option<String> {
        if name.contains(DOT) {
            let class = self.view.follow(name);
            if self.view.is_class(&class) {
                return Some(class);
            }
            let is_own = self.rebinds_import(module_qn, head_of(name), scope);
            return self.dotted_class(name, module_qn, is_own);
        }
        let named = self.view.class_named(name, module_qn);
        let class = self.view.follow(&named.filter(|named| !named.is_empty())?);
        self.view.is_class(&class).then_some(class)
    }
}

/// The one type of a set, None where there are several.
fn only(mut found: BTreeSet<Option<String>>) -> Option<String> {
    let first = found.pop_first().flatten();
    first.filter(|_| found.is_empty())
}
