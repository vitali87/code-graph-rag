//! What pytest hands a test's or a fixture's parameters, read without running
//! the suite (`codebase_rag/parsers/py/dependency_injection.py`).

use std::collections::{BTreeMap, BTreeSet, HashMap, HashSet};
use std::rc::Rc;
use std::sync::Arc;

use super::answers::Answered;
use super::infer::{Infer, Work};
use super::lookups::{head_of, parted};
use super::returns::{CLS, SELF};
use super::scopes::NESTED_SCOPES;
use super::syntax_node::Syn;
use super::view::CONFTEST;
use crate::engine::ignore::python_str::strip;
use crate::engine::merge::Label;
use crate::engine::py::syntax as py;
use crate::trees::Preorder;

const DOT: char = '.';
const COMMA: char = ',';
/// What a star import is kept under in front of its module
/// (`cs.IMPORTED_NAME_WILDCARD`).
const STAR: char = '*';
const UNDERSCORE: char = '_';
const QUOTES: [char; 2] = ['"', '\''];
const PYTEST: &str = "pytest";
/// `cs.PYTEST_FIXTURE_NAMES`.
const FIXTURES: [&str; 2] = ["pytest.fixture", "pytest_asyncio.fixture"];
const USE_FIXTURES: &str = "pytest.mark.usefixtures";
const PARAMETRIZE: &str = "pytest.mark.parametrize";
const MODULE_MARKS: &str = "pytestmark";
const TEST: &str = "test";
const NAME: &str = "name";
const AUTOUSE: &str = "autouse";
/// The arguments of `parametrize` by their names and places.
const ARGNAMES: (usize, &str) = (0, "argnames");
const INDIRECT: (usize, &str) = (2, "indirect");

/// A fixture, by where its function is (`Fixture`).
#[derive(Debug, PartialEq, Eq)]
pub struct Fixture {
    module: String,
    pub qualified_name: String,
    /// What tests ask for it by: its `name=`, or the function's own name.
    name: String,
    is_named: bool,
    is_autouse: bool,
    requests: Vec<String>,
    pub span: (usize, usize),
}

/// What the marks on a function, a class or a module say of its tests
/// (`_Marks`).
#[derive(Debug, Default, Clone)]
struct Marks {
    uses: BTreeSet<String>,
    /// Parameters `parametrize` fills, which no fixture does then.
    direct: BTreeSet<String>,
}

impl Marks {
    fn join(&mut self, other: &Marks) {
        self.uses.extend(other.uses.iter().cloned());
        self.direct.extend(other.direct.iter().cloned());
    }
}

/// Fixtures by the names they are bound to, in the order of a Python dict: a
/// name bound again keeps its place.
#[derive(Debug, Default)]
struct Bindings {
    held: Vec<(String, Arc<Fixture>)>,
    places: HashMap<String, usize>,
}

impl Bindings {
    fn bind(&mut self, name: &str, fixture: &Arc<Fixture>) {
        match self.places.get(name) {
            Some(place) => self.held[*place].1 = Arc::clone(fixture),
            None => {
                self.places.insert(name.to_owned(), self.held.len());
                self.held.push((name.to_owned(), Arc::clone(fixture)));
            }
        }
    }

    fn get(&self, name: &str) -> Option<&Arc<Fixture>> {
        self.places.get(name).map(|place| &self.held[*place].1)
    }

    fn extend(&mut self, other: &Bindings) {
        for (name, fixture) in &other.held {
            self.bind(name, fixture);
        }
    }
}

/// One class's or module's fixtures (`_Scope`).
#[derive(Debug, Default)]
pub struct FixtureScope {
    bindings: Bindings,
    marks: Marks,
    /// What it offers tests, by the names they ask by.
    offered: BTreeMap<String, Arc<Fixture>>,
}

impl FixtureScope {
    fn new(bindings: Bindings, marks: Marks) -> Self {
        let offered = bindings.held.iter().map(|(binding, fixture)| {
            let name = if fixture.is_named {
                &fixture.name
            } else {
                binding
            };
            (name.clone(), Arc::clone(fixture))
        });
        FixtureScope {
            offered: offered.collect(),
            bindings,
            marks,
        }
    }
}

/// Where a function's fixtures are looked up, the nearest scope first, and the
/// names a mark gives a value instead (`_View`).
#[derive(Debug, Default, PartialEq, Eq)]
pub struct Sight {
    owners: Vec<String>,
    direct: BTreeSet<String>,
}

/// The fixture whose value is being read, and where the function it is read
/// for looks its own up.
pub type Requester = (Arc<Fixture>, Rc<Sight>);

/// The fixtures a function asks for (`_Uses`).
#[derive(Default)]
pub struct Uses {
    sight: Rc<Sight>,
    /// Each by the name it is asked for, and whether a parameter takes it.
    injections: Vec<(String, Arc<Fixture>, bool)>,
    /// The names that no fixture has.
    pub missed: Vec<String>,
    is_test: bool,
}

impl Uses {
    /// Whether the function asks for a fixture by `name`.
    pub fn takes(&self, name: &str) -> bool {
        self.injections.iter().any(|(held, ..)| held == name)
    }
}

/// What a fixture's decorator says: the name it gives, and whether every test
/// takes it.
type Declared = (Option<String>, bool);

/// `_definitions`: the definitions of a kind written directly in `body`.
fn definitions<'f>(body: Syn<'f>, kind: &str) -> Vec<Syn<'f>> {
    let children = body.named().into_iter();
    let plain = children.map(|child| {
        let decorated = child.is(py::DECORATED_DEFINITION);
        let definition = decorated.then(|| child.field(py::FIELD_DEFINITION));
        definition.flatten().unwrap_or(child)
    });
    plain.filter(|definition| definition.is(kind)).collect()
}

/// `_decorators`: the expressions that decorate a definition.
fn decorators(definition: Syn<'_>) -> Vec<Syn<'_>> {
    let parent = definition.parent();
    let parent = parent.filter(|parent| parent.is(py::DECORATED_DEFINITION));
    let children = parent.into_iter().flat_map(Syn::named);
    children
        .filter(|child| child.is(py::DECORATOR))
        .filter_map(Syn::first)
        .collect()
}

/// `_enclosing`.
fn enclosing(definition: Syn<'_>) -> Option<Syn<'_>> {
    let parent = definition.parent()?;
    if parent.is(py::DECORATED_DEFINITION) {
        return parent.parent();
    }
    Some(parent)
}

fn callee(expression: Syn<'_>) -> Syn<'_> {
    expression.field(py::FIELD_FUNCTION).unwrap_or(expression)
}

/// `_arguments`: a call's arguments by place, and those by name.
fn arguments(call: Syn<'_>) -> (Vec<Syn<'_>>, HashMap<String, Syn<'_>>) {
    let (mut placed, mut named) = (Vec::new(), HashMap::new());
    let arguments = call.field(py::FIELD_ARGUMENTS);
    for argument in arguments.into_iter().flat_map(Syn::named) {
        if argument.is(py::KEYWORD_ARGUMENT) {
            if let Some(value) = argument.field(py::FIELD_VALUE) {
                let name = argument.name().unwrap_or_default();
                named.insert(name.into_owned(), value);
            }
        } else if !argument.is(py::COMMENT) {
            placed.push(argument);
        }
    }
    (placed, named)
}

/// `_string`: a string literal's text; None for an f-string.
fn string(node: Syn<'_>) -> Option<String> {
    let parts = node.is(py::STRING).then(|| node.named())?;
    if parts.iter().any(|part| part.is(py::INTERPOLATION)) {
        return None;
    }
    let contents = parts.iter().filter(|part| part.is(py::STRING_CONTENT));
    Some(contents.map(|part| part.text()).collect())
}

/// `_elements`: what a list or tuple holds, or the one expression `node` is.
fn elements(node: Syn<'_>) -> Vec<Syn<'_>> {
    if !node.one_of(&[py::LIST, py::TUPLE]) {
        return vec![node];
    }
    super::pairs::without_comments(node)
}

/// `_strings`.
fn strings(nodes: Vec<Syn<'_>>) -> BTreeSet<String> {
    let strings = nodes.into_iter().filter_map(string);
    strings.filter(|text| !text.is_empty()).collect()
}

/// `_direct_names`: the parameters a `parametrize` mark gives values of its
/// own: those it names but for the ones `indirect` hands to their fixtures.
fn direct_names(call: Syn<'_>) -> BTreeSet<String> {
    let (placed, named) = arguments(call);
    let argument = |(place, name): (usize, &str)| {
        let placed = placed.get(place);
        placed.or_else(|| named.get(name)).copied()
    };
    let Some(names) = argument(ARGNAMES) else {
        return BTreeSet::new();
    };
    // One string lists the names with commas between them.
    let names = strings(elements(names));
    let names = names.iter().flat_map(|text| text.split(COMMA));
    let names: BTreeSet<String> = names.map(|name| strip(name).to_owned()).collect();
    match argument(INDIRECT) {
        None => names,
        Some(indirect) if indirect.is(py::TRUE) => BTreeSet::new(),
        Some(indirect) => &names - &strings(elements(indirect)),
    }
}

/// `_module_marks`: the marks the `pytestmark` of a module or a class holds.
fn module_marks(body: Syn<'_>) -> Vec<Syn<'_>> {
    let statements = body.named().into_iter();
    let statements = statements.filter(|statement| statement.is(py::EXPRESSION_STATEMENT));
    let assignments = statements.flat_map(Syn::named);
    let marks = assignments
        .filter(|assignment| assignment.is(py::ASSIGNMENT))
        .filter_map(|assignment| {
            let target = assignment.field(py::FIELD_LEFT)?;
            let value = assignment.field(py::FIELD_RIGHT)?;
            target.spells(MODULE_MARKS).then_some(value)
        });
    marks.last().map(elements).unwrap_or_default()
}

/// `_parameters`: the parameters pytest fills: those without a default.
fn requested(function: Syn<'_>) -> Vec<String> {
    let parameters = function.field(py::FIELD_PARAMETERS);
    let parameters = parameters.into_iter().flat_map(Syn::named);
    parameters
        .map(|parameter| {
            let typed = parameter.is(py::TYPED_PARAMETER).then(|| parameter.first());
            typed.flatten().unwrap_or(parameter)
        })
        .filter(|name| name.is(py::IDENTIFIER))
        .map(|name| name.text().into_owned())
        .filter(|name| !name.is_empty() && name != SELF && name != CLS)
        .collect()
}

/// `_first_yield`: the first `yield` of the function's own body.
fn first_yield(function: Syn<'_>) -> Option<Syn<'_>> {
    let body = function.field(py::FIELD_BODY)?;
    let mut nodes = Preorder::new(body.node);
    while let Some(node) = nodes.next() {
        if node.kind() == py::YIELD {
            return Some(body.file.at(node));
        }
        if NESTED_SCOPES.contains(&node.kind()) {
            nodes.skip_children();
        }
    }
    None
}

/// The scopes read for one of them: those that are read, and what the ones
/// still being read have of their own, which stands for them where modules
/// import from each other in a circle.
#[derive(Default)]
struct Reading {
    read: HashMap<String, Arc<FixtureScope>>,
    open: HashMap<String, Arc<FixtureScope>>,
    is_circular: bool,
}

impl<'f> Infer<'f> {
    /// `_uses`: the fixtures `caller` asks for.
    pub fn fixtures_of(&self, caller: Syn<'f>, module_qn: &str) -> Uses {
        if !caller.is(py::FUNCTION_DEFINITION) {
            return Uses::default();
        }
        let name = caller.name().unwrap_or_default();
        let is_fixture = self.declared_fixture(caller, module_qn).is_some();
        if !is_fixture && !name.starts_with(TEST) {
            return Uses::default();
        }
        let Some(owner) = owner_of(caller, module_qn) else {
            return Uses::default();
        };
        if !is_fixture {
            return self.test_uses(caller, module_qn, &owner);
        }
        let scope = self.fixture_scope(&owner);
        let Some(fixture) = scope.bindings.get(&name) else {
            return Uses::default();
        };
        let requester = self.requester.borrow().clone();
        let sight = match requester.filter(|(requested, _)| requested == fixture) {
            Some((_, sight)) => sight,
            None => Rc::new(Sight {
                owners: self.fixture_chain(&owner),
                direct: BTreeSet::new(),
            }),
        };
        let wanted = fixture.requests.iter();
        let injections = wanted.filter_map(|wanted| {
            let found = self.fixture_named(wanted, &sight, Some(fixture))?;
            Some((wanted.clone(), found, true))
        });
        Uses {
            injections: injections.collect(),
            missed: Vec::new(),
            sight,
            is_test: false,
        }
    }

    /// `_test_uses`.
    fn test_uses(&self, caller: Syn<'f>, module_qn: &str, owner: &str) -> Uses {
        let owners = self.fixture_chain(owner);
        let scopes: Vec<Arc<FixtureScope>> = owners
            .iter()
            .map(|owner| self.fixture_scope(owner))
            .collect();
        let mut marks = self.marks(&decorators(caller), module_qn);
        for scope in &scopes {
            marks.join(&scope.marks);
        }
        let parameters = requested(caller);
        let mut wanted: BTreeSet<String> = parameters.iter().cloned().collect();
        wanted.extend(marks.uses);
        // A nearer fixture takes the place of an autouse one without saying
        // so again: pytest still asks for the name.
        for scope in &scopes {
            let offered = scope.offered.iter();
            let autouse = offered.filter(|(_, fixture)| fixture.is_autouse);
            wanted.extend(autouse.map(|(name, _)| name.clone()));
        }
        let sight = Sight {
            owners,
            direct: marks.direct,
        };
        let wanted = wanted.difference(&sight.direct);
        let (mut injections, mut missed) = (Vec::new(), Vec::new());
        for name in wanted {
            match self.fixture_named(name, &sight, None) {
                Some(found) => injections.push((name.clone(), found, parameters.contains(name))),
                None => missed.push(name.clone()),
            }
        }
        Uses {
            injections,
            missed,
            sight: Rc::new(sight),
            is_test: true,
        }
    }

    /// `requested`: the fixtures that pytest runs for a function of these
    /// `uses`, each by its qualified name with the name it is asked for.
    pub fn requested_fixtures(&self, uses: &Uses) -> Vec<(String, String)> {
        let mut found: Vec<(String, String)> = Vec::new();
        for (name, fixture, _) in &uses.injections {
            let known = found
                .iter_mut()
                .find(|(held, _)| *held == fixture.qualified_name);
            match known {
                Some((_, asked)) => asked.clone_from(name),
                None => found.push((fixture.qualified_name.clone(), name.clone())),
            }
        }
        if uses.is_test {
            for (name, fixture) in self.nearer_dependencies(uses) {
                if !found
                    .iter()
                    .any(|(held, _)| *held == fixture.qualified_name)
                {
                    found.push((fixture.qualified_name.clone(), name));
                }
            }
        }
        found
    }

    /// `_nearer_dependencies`: what the test's fixtures ask for and find
    /// nearer to the test than they would by themselves, through any number
    /// of fixtures.
    fn nearer_dependencies(&self, uses: &Uses) -> Vec<(String, Arc<Fixture>)> {
        let injected = uses.injections.iter();
        let mut pending: Vec<Arc<Fixture>> = injected
            .map(|(_, fixture, _)| Arc::clone(fixture))
            .collect();
        let mut seen = pending.clone();
        let mut nearer = Vec::new();
        while let Some(fixture) = pending.pop() {
            let own = Sight {
                owners: self.fixture_chain(parted(&fixture.qualified_name).0),
                direct: BTreeSet::new(),
            };
            for name in &fixture.requests {
                let Some(target) = self.fixture_named(name, &uses.sight, Some(&fixture)) else {
                    continue;
                };
                if self.fixture_named(name, &own, Some(&fixture)).as_ref() != Some(&target) {
                    nearer.push((name.clone(), Arc::clone(&target)));
                }
                if !seen.contains(&target) {
                    seen.push(Arc::clone(&target));
                    pending.push(target);
                }
            }
        }
        nearer
    }

    /// `parameter_types`: the types of the values pytest passes to parameters.
    pub(super) fn injected_types(&self, uses: &Uses) -> Answered<Vec<(String, String)>> {
        let mut types = Vec::new();
        for (name, fixture, by_parameter) in &uses.injections {
            if !by_parameter {
                continue;
            }
            let work = Work::Fixture {
                fixture: Arc::clone(fixture),
                sight: Rc::clone(&uses.sight),
            };
            let found = self.type_of(work)?;
            if let Some(found) = found.filter(|found| !found.is_empty()) {
                types.push((name.clone(), found));
            }
        }
        Ok(types)
    }

    /// `_lookup`: the nearest fixture offered as `name`; for one that asks for
    /// its own name, the next one, which it overrides.
    fn fixture_named(
        &self,
        name: &str,
        sight: &Sight,
        requester: Option<&Arc<Fixture>>,
    ) -> Option<Arc<Fixture>> {
        if sight.direct.contains(name) {
            return None;
        }
        let owners = sight.owners.iter();
        let found = owners.filter_map(|owner| self.fixture_scope(owner).offered.get(name).cloned());
        let found: Vec<Arc<Fixture>> = found.collect();
        let place = requester.and_then(|requester| found.iter().position(|held| held == requester));
        let Some(place) = place else {
            return found.into_iter().next();
        };
        let mut after = found.into_iter().skip(place);
        after.find(|fixture| Some(fixture) != requester)
    }

    /// `_module_of`: the module a qualified name is, or is defined in.
    fn module_around<'n>(&self, qualified_name: &'n str) -> Option<&'n str> {
        if self.view.has_module(qualified_name) {
            return Some(qualified_name);
        }
        self.view.module_of(qualified_name)
    }

    /// `_chain`: the scopes a function in `owner` sees fixtures of, the
    /// nearest first: its class and those it extends, the classes around it,
    /// its module, and each `conftest.py` above.
    fn fixture_chain(&self, owner: &str) -> Vec<String> {
        let Some(module_qn) = self.module_around(owner) else {
            return Vec::new();
        };
        let mut owners: Vec<String> = Vec::new();
        let mut scope = owner;
        while scope != module_qn {
            owners.extend(self.view.order(scope));
            scope = parted(scope).0;
        }
        owners.push(module_qn.to_owned());
        let above = self.view.conftests_above(module_qn).into_iter();
        owners.extend(above.map(str::to_owned));
        let mut seen = HashSet::new();
        owners.retain(|owner| seen.insert(owner.clone()));
        owners
    }

    /// `_scope`: the fixtures of one class or module. In a circle of modules
    /// each is read from itself, so that none depends on who asked first.
    fn fixture_scope(&self, owner: &str) -> Arc<FixtureScope> {
        if let Some((known, _)) = self.view.fixture_scope(owner) {
            return known;
        }
        let mut reading = Reading::default();
        let scope = self.read_scope(owner, &mut reading);
        if reading.is_circular {
            reading.read = HashMap::from([(owner.to_owned(), Arc::clone(&scope))]);
        }
        self.view
            .keep_fixture_scopes(reading.read, reading.is_circular);
        scope
    }

    fn read_scope(&self, owner: &str, reading: &mut Reading) -> Arc<FixtureScope> {
        if let Some(known) = reading.read.get(owner) {
            return Arc::clone(known);
        }
        if let Some(own) = reading.open.get(owner) {
            reading.is_circular = true;
            return Arc::clone(own);
        }
        if let Some((known, false)) = self.view.fixture_scope(owner) {
            return known;
        }
        let module_qn = self.module_around(owner);
        let file = module_qn.and_then(|module_qn| self.file(module_qn));
        let Some((module_qn, file)) = module_qn.zip(file) else {
            return Arc::default();
        };
        let scope = if owner == module_qn {
            self.module_fixtures(file.root(), module_qn, reading)
        } else {
            self.class_fixtures(file.root(), module_qn, owner)
        };
        let scope = Arc::new(scope);
        reading.open.remove(owner);
        reading.read.insert(owner.to_owned(), Arc::clone(&scope));
        scope
    }

    /// `_module_scope`.
    fn module_fixtures(
        &self,
        root: Syn<'f>,
        module_qn: &str,
        reading: &mut Reading,
    ) -> FixtureScope {
        // A `pytestmark` in a `conftest.py` marks no test.
        let claim = self.view.claim(module_qn);
        let is_conftest =
            claim.is_some_and(|claim| claim.path.rsplit('/').next() == Some(CONFTEST));
        let marks = if is_conftest {
            Marks::default()
        } else {
            self.marks(&module_marks(root), module_qn)
        };
        let own = FixtureScope::new(
            self.defined_fixtures(root, module_qn, module_qn),
            marks.clone(),
        );
        let own = Arc::new(own);
        reading.open.insert(module_qn.to_owned(), Arc::clone(&own));
        let mut bindings = self.imported_fixtures(module_qn, reading);
        bindings.extend(&own.bindings);
        FixtureScope::new(bindings, marks)
    }

    /// `_class_scope`.
    fn class_fixtures(&self, root: Syn<'f>, module_qn: &str, owner: &str) -> FixtureScope {
        let mut body = root;
        let mut marks = Vec::new();
        for name in owner[module_qn.len() + 1..].split(DOT) {
            let classes = definitions(body, py::CLASS_DEFINITION).into_iter();
            let class = classes
                .into_iter()
                .find(|class| class.name().unwrap_or_default() == name);
            let block = class.and_then(|class| class.field(py::FIELD_BODY));
            let Some((class, block)) = class.zip(block) else {
                return FixtureScope::default();
            };
            marks = decorators(class);
            body = block;
        }
        marks.extend(module_marks(body));
        let marks = self.marks(&marks, module_qn);
        FixtureScope::new(self.defined_fixtures(body, module_qn, owner), marks)
    }

    /// `_defined`: the fixtures written in `body`.
    fn defined_fixtures(&self, body: Syn<'f>, module_qn: &str, owner: &str) -> Bindings {
        let mut found = Bindings::default();
        for function in definitions(body, py::FUNCTION_DEFINITION) {
            let Some((named, is_autouse)) = self.declared_fixture(function, module_qn) else {
                continue;
            };
            let name = function.name().unwrap_or_default().into_owned();
            let fixture = Fixture {
                module: module_qn.to_owned(),
                qualified_name: format!("{owner}{DOT}{name}"),
                is_named: named.is_some(),
                name: named.unwrap_or_else(|| name.clone()),
                is_autouse,
                requests: requested(function),
                span: (function.start(), function.end()),
            };
            found.bind(&name, &Arc::new(fixture));
        }
        found
    }

    /// `_imported`: the fixtures a module imports, by the names it binds them
    /// to: those by star imports first.
    fn imported_fixtures(&self, module_qn: &str, reading: &mut Reading) -> Bindings {
        let (mut starred, mut named) = (Bindings::default(), Bindings::default());
        for (local, target) in self.view.linked.tables.imports(module_qn) {
            if !local.starts_with(STAR) {
                if let Some(fixture) = self.fixture_at(target, reading) {
                    named.bind(local, &fixture);
                }
            } else if self.view.has_module(target) {
                let scope = self.read_scope(target, reading);
                let held = scope.bindings.held.iter();
                for (name, fixture) in held.filter(|(name, _)| !name.starts_with(UNDERSCORE)) {
                    starred.bind(name, fixture);
                }
            }
        }
        starred.extend(&named);
        starred
    }

    /// `_fixture_at`: the fixture an import's target names, through any
    /// re-export.
    fn fixture_at(&self, target: &str, reading: &mut Reading) -> Option<Arc<Fixture>> {
        let (module_qn, name) = parted(target);
        if !self.view.has_module(module_qn) {
            return None;
        }
        // Only a function, or a name the module passes on, can be a fixture.
        if self.view.contains(target) {
            if !self.view.is(target, Label::Function) {
                return None;
            }
        } else {
            let imports = self.view.linked.tables.imports(module_qn).iter();
            let mut names = imports.map(|(local, _)| local);
            if !names.any(|local| local == name || local.starts_with(STAR)) {
                return None;
            }
        }
        let scope = self.read_scope(module_qn, reading);
        scope.bindings.get(name).cloned()
    }

    /// `_resolved`: the qualified name a decorator's or a mark's name stands
    /// for, through the project's own re-exports.
    fn decorator_target(&self, expression: Syn<'f>, module_qn: &str) -> String {
        let text = expression.text();
        let mut spelled: String = text.split(char::is_whitespace).collect();
        let mut module_qn = module_qn.to_owned();
        let mut seen: HashSet<(String, String)> = HashSet::new();
        while seen.insert((module_qn.clone(), spelled.clone())) {
            let head = head_of(&spelled);
            let Some(target) = self.view.target(&module_qn, head) else {
                let star = format!("{STAR}{PYTEST}");
                return if self.view.target(&module_qn, &star).is_some() {
                    format!("{PYTEST}{DOT}{spelled}")
                } else {
                    spelled
                };
            };
            spelled = format!("{target}{}", &spelled[head.len()..]);
            let Some(owner) = self.module_around(&spelled) else {
                return spelled;
            };
            let inside = spelled.get(owner.len() + 1..).unwrap_or_default();
            if parted(owner).1 == PYTEST {
                // pytest's own repository defines the package.
                return format!("{PYTEST}{DOT}{inside}");
            }
            (module_qn, spelled) = (owner.to_owned(), inside.to_owned());
        }
        String::new()
    }

    /// `_declared`: what a function's fixture decorator says; None where no
    /// such decorator is on it.
    fn declared_fixture(&self, function: Syn<'f>, module_qn: &str) -> Option<Declared> {
        let mut decorators = decorators(function).into_iter();
        let decorator = decorators.find(|decorator| {
            let target = self.decorator_target(callee(*decorator), module_qn);
            FIXTURES.contains(&target.as_str())
        })?;
        let (_, named) = arguments(decorator);
        let name = named.get(NAME).and_then(|name| string(*name));
        let is_autouse = named.get(AUTOUSE).is_some_and(|value| value.is(py::TRUE));
        Some((name.filter(|name| !name.is_empty()), is_autouse))
    }

    /// `_marks`.
    fn marks(&self, expressions: &[Syn<'f>], module_qn: &str) -> Marks {
        let mut marks = Marks::default();
        for call in expressions
            .iter()
            .filter(|expression| expression.is(py::CALL))
        {
            match self.decorator_target(callee(*call), module_qn).as_str() {
                USE_FIXTURES => marks.uses.extend(strings(arguments(*call).0)),
                PARAMETRIZE => marks.direct.extend(direct_names(*call)),
                _ => {}
            }
        }
        marks
    }

    /// `_read_value_type`: the type of the value a fixture gives a function
    /// that looks its fixtures up in `sight`.
    pub(super) fn read_fixture(
        &self,
        fixture: &Arc<Fixture>,
        sight: &Rc<Sight>,
    ) -> Answered<Option<String>> {
        let Some(function) = self.fixture_function(fixture) else {
            return Ok(None);
        };
        // The fixture's own parameters take what that function sees.
        let requester = (Arc::clone(fixture), Rc::clone(sight));
        let before = self.requester.replace(Some(requester));
        let found = self.fixture_value(function, fixture);
        self.requester.replace(before);
        let found = found?.filter(|found| !found.is_empty());
        Ok(found.map(|found| self.project_class(&found, &fixture.module).unwrap_or(found)))
    }

    /// `_function`.
    fn fixture_function(&self, fixture: &Fixture) -> Option<Syn<'f>> {
        let file = self.file(&fixture.module)?;
        let (start, end) = fixture.span;
        let node = file.root().node.descendant_for_byte_range(start, end)?;
        let node = file.at(node);
        let mut around = std::iter::once(node).chain(node.around());
        around.find(|node| node.is(py::FUNCTION_DEFINITION))
    }

    /// `_body_type`.
    fn fixture_value(&self, function: Syn<'f>, fixture: &Fixture) -> Answered<Option<String>> {
        let (name, module_qn) = (&fixture.qualified_name, &fixture.module);
        let Some(yielded) = first_yield(function) else {
            return self.returned(function, name, module_qn);
        };
        // A generator gives the value it yields, not the iterator its
        // annotation names.
        if let Some(annotation) = function.field(py::FIELD_RETURN_TYPE) {
            let text = annotation.text();
            let text = strip(&text).trim_matches(QUOTES);
            let element = self.yield_annotation(text, module_qn);
            if let Some(element) = element.filter(|element| !element.is_empty()) {
                return Ok(Some(element));
            }
        }
        let delegates = yielded.children().iter().any(|child| child.is(py::FROM));
        match yielded.first().filter(|_| !delegates) {
            Some(value) => self.returned_by(value, name, module_qn),
            None => Ok(None),
        }
    }
}

impl Fixture {
    /// Where the one who asks looks, for the question what this gives: nowhere
    /// for one without parameters, which gives the same everywhere.
    pub fn seen_from(&self, sight: &Sight) -> Vec<String> {
        if self.requests.is_empty() {
            return Vec::new();
        }
        let owners = sight.owners.iter().cloned();
        let owners = owners.chain([String::new()]);
        owners.chain(sight.direct.iter().cloned()).collect()
    }
}

/// `_owner`: the class or module `function` is written in; None for one in a
/// function or a branch, which pytest does not collect.
fn owner_of(function: Syn<'_>, module_qn: &str) -> Option<String> {
    let mut names = Vec::new();
    let mut scope = enclosing(function);
    while let Some(block) = scope.filter(|scope| scope.is(py::BLOCK)) {
        let class = block
            .parent()
            .filter(|owner| owner.is(py::CLASS_DEFINITION))?;
        names.push(class.name().unwrap_or_default());
        scope = enclosing(class);
    }
    scope.filter(|scope| scope.is(py::MODULE))?;
    let mut owner = module_qn.to_owned();
    for name in names.iter().rev() {
        owner.push(DOT);
        owner.push_str(name);
    }
    Some(owner)
}
