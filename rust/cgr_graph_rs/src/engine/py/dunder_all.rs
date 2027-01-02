//! The names a Python module's `__all__` lists, which a star import of it
//! binds (`_DunderAllReader` in `codebase_rag/parsers/import_processor.py`,
//! issue #2989).
//!
//! The list is read from its literal, one top-level statement after the
//! other, with what `+=`, `.append` and `.extend` add, through any other name
//! the module gives the list. A change the source does not spell out (in a
//! block, through a call the list is passed to) leaves it unread until a
//! later assignment spells it again, and one a function body makes, which may
//! run at any time, for good. A star import of a module that sets none, or
//! whose list is unread, binds every public name.
//!
//! Not what `exports` reads: a name is exported when any statement may list
//! it, so that reader takes a list in a block too.

use std::collections::{BTreeSet, HashMap, HashSet};
use std::sync::LazyLock;

use regex::Regex;
use tree_sitter::Node;

use super::scopes::{entries, first_named, holds, is_field, Module, Site, Use, NAMED_PARAMETERS};
use super::syntax as py;
use crate::engine::go::extract::{children, named_children};

/// `cs.PY_DUNDER_ALL`, and the two methods that add to a list
/// (`cs.PY_LIST_APPEND`, `cs.PY_LIST_EXTEND`).
const DUNDER_ALL: &str = "__all__";
const APPEND: &[u8] = b"append";
const EXTEND: &[u8] = b"extend";
/// The operator that adds to a list in place (`cs.PY_AUG_ASSIGN_ADD`).
const ADD_IN_PLACE: &str = "+=";
/// The operators between a list and a literal that run no code of the
/// project's (`cs.PY_OP_IN`, `cs.PY_COMPARISON_DUNDERS`,
/// `cs.PY_EQUALITY_OPERATORS`, `cs.PY_OP_ADD`, `cs.PY_OP_MUL`).
const IN: &str = "in";
const COMPARISONS: [&str; 6] = ["<", "<=", ">", ">=", "==", "!="];
const EQUALITIES: [&str; 2] = ["==", "!="];
const ADD: &[u8] = b"+";
const MULTIPLY: &[u8] = b"*";
/// Builtins that read a sequence and hand no reference to it on
/// (`cs.PY_READONLY_SEQUENCE_BUILTINS`).
const READERS: [&str; 14] = [
    "list",
    "tuple",
    "set",
    "frozenset",
    "len",
    "sorted",
    "reversed",
    "iter",
    "enumerate",
    "bool",
    "repr",
    "str",
    "any",
    "all",
];
/// Literals whose comparisons run no code of the project's
/// (`cs.PY_HARMLESS_SCALAR_TYPES`, `cs.PY_HARMLESS_CONTAINER_TYPES`).
const SCALARS: [&str; 7] = [
    py::INTEGER,
    py::FLOAT,
    py::TRUE,
    py::FALSE,
    py::NONE,
    py::STRING,
    py::CONCATENATED_STRING,
];
const CONTAINERS: [&str; 4] = [py::LIST, py::TUPLE, py::SET, py::DICTIONARY];
const NUMBERS: [&str; 2] = [py::INTEGER, py::FLOAT];
/// Where a parameter with a default stands.
const PARAMETER_LISTS: [&str; 2] = [py::PARAMETERS, py::LAMBDA_PARAMETERS];

/// What keeps a statement's change to `__all__` from being read.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Unread {
    /// The source does not spell it out (`_UnreadableDunderAll`).
    Unspelled,
    /// A def or lambda body makes it, which can run after any later
    /// statement (`_LateDunderAll`).
    Late,
}

type Names = Vec<String>;
type Read<T> = Result<T, Unread>;

/// The names bound to one list, `__all__` among them.
type Aliases = HashSet<String>;

/// The names `__all__` lists; None when the module sets none at its top
/// level, or builds it in a way the source does not spell out.
pub fn listed(root: Node<'_>, source: &[u8]) -> Option<BTreeSet<String>> {
    // Most modules hold no `__all__` at all.
    if !holds(source, DUNDER_ALL.as_bytes()) {
        return None;
    }
    let module = Module::new(root, source);
    Reader::new(&module).read()
}

/// What a `\w` of Python's `re` matches besides ASCII: no combining mark,
/// though an identifier may hold one.
static WORDS: LazyLock<Option<Regex>> = LazyLock::new(|| Regex::new(r"\A[\p{L}\p{N}_]*\z").ok());

fn is_word(text: &str) -> bool {
    let ascii = |each: u8| each == b'_' || each.is_ascii_alphanumeric();
    text.bytes().all(ascii) || WORDS.as_ref().is_some_and(|words| words.is_match(text))
}

/// `_python_string_literal`: what a plain string in single or double quotes
/// spells, where that is a name.
fn string_name(node: Node<'_>, source: &[u8]) -> Option<String> {
    if node.kind() != py::STRING {
        return None;
    }
    let text = std::str::from_utf8(&source[node.byte_range()]).ok()?;
    let quote = text.chars().next().filter(|quote| "'\"".contains(*quote))?;
    let name = text.strip_prefix(quote)?.strip_suffix(quote)?;
    let starts = |first: char| first == '_' || first.is_ascii_alphabetic();
    (name.starts_with(starts) && is_word(name)).then(|| name.to_owned())
}

/// `_unwrap_py_parens`.
fn in_parens(node: Option<Node<'_>>) -> Option<Node<'_>> {
    let mut node = node?;
    while node.kind() == py::PARENTHESIZED_EXPRESSION {
        node = first_named(node)?;
    }
    Some(node)
}

/// `_unwrap_python_parens`: the same, but a comment beside the expression
/// keeps its parentheses on.
fn in_sole_parens(node: Node<'_>) -> Node<'_> {
    let mut node = node;
    while node.kind() == py::PARENTHESIZED_EXPRESSION && node.named_child_count() == 1 {
        match first_named(node) {
            Some(inner) => node = inner,
            None => break,
        }
    }
    node
}

/// `_python_literal_names`: the names a list or tuple literal spells.
fn literal_names(node: Option<Node<'_>>, source: &[u8]) -> Read<Names> {
    let literal = in_parens(node).filter(|node| [py::LIST, py::TUPLE].contains(&node.kind()));
    literal
        .and_then(|literal| {
            let entries = entries(literal).into_iter();
            entries.map(|entry| string_name(entry, source)).collect()
        })
        .ok_or(Unread::Unspelled)
}

/// `_python_statement_assignment`: the assignment an expression statement is.
fn assignment_of(statement: Node<'_>) -> Option<Node<'_>> {
    if statement.kind() != py::EXPRESSION_STATEMENT {
        return None;
    }
    first_named(statement).filter(|expression| expression.kind() == py::ASSIGNMENT)
}

/// The bare names a plain `a = b = value` binds and its value
/// (`_python_assignment_chain`).
struct Chain<'t> {
    targets: Vec<String>,
    value: Option<Node<'t>>,
}

/// `_python_operand_type`: the kind of what `-x`, `+x` or `~x` applies to.
fn operand_kind<'t>(unary: Node<'t>) -> Option<&'t str> {
    let operand = unary.child_by_field_name(py::FIELD_ARGUMENT)?;
    Some(in_sole_parens(operand).kind())
}

/// `_python_only_reads`: whether `parent` tests, loops over or indexes
/// `child`, or drops it.
fn only_reads(parent: Node<'_>, child: Node<'_>) -> bool {
    match parent.kind() {
        py::EXPRESSION_STATEMENT | py::NOT_OPERATOR => true,
        py::ASSERT_STATEMENT => {
            first_named(parent).is_some_and(|condition| condition.id() == child.id())
        }
        py::IF_STATEMENT | py::ELIF_CLAUSE | py::WHILE_STATEMENT | py::IF_CLAUSE => {
            is_field(parent, py::FIELD_CONDITION, child)
        }
        py::FOR_STATEMENT | py::FOR_IN_CLAUSE => is_field(parent, py::FIELD_RIGHT, child),
        py::SUBSCRIPT => is_field(parent, py::FIELD_VALUE, child),
        _ => false,
    }
}

impl<'t> Module<'t> {
    fn spelled(&self, node: Node<'t>) -> &'t str {
        std::str::from_utf8(self.text(node)).unwrap_or_default()
    }

    /// Whether `node` is an identifier spelled as one of `aliases`.
    fn is_alias(&self, node: Node<'t>, aliases: &Aliases) -> bool {
        node.kind() == py::IDENTIFIER && aliases.contains(self.spelled(node))
    }

    /// `_is_dunder_all_target`.
    fn sets_all(&self, assignment: Node<'t>) -> bool {
        assignment
            .child_by_field_name(py::FIELD_LEFT)
            .is_some_and(|left| self.text(left) == DUNDER_ALL.as_bytes())
    }

    /// `_python_assignment_chain`: None when any target is an unpacking,
    /// attribute or subscript.
    fn chain(&self, assignment: Node<'t>) -> Option<Chain<'t>> {
        let mut targets = Vec::new();
        let mut value = Some(assignment);
        while let Some(node) = value.filter(|node| node.kind() == py::ASSIGNMENT) {
            let left = node
                .child_by_field_name(py::FIELD_LEFT)
                .filter(|left| left.kind() == py::IDENTIFIER)?;
            targets.push(self.spelled(left).to_owned());
            value = node.child_by_field_name(py::FIELD_RIGHT);
        }
        Some(Chain { targets, value })
    }

    /// `_python_dunder_all_added_part`: what `<alias> += [...]` adds; None
    /// when it assigns to another name.
    fn added(&self, augmented: Node<'t>, aliases: &Aliases) -> Read<Option<Names>> {
        let left = augmented.child_by_field_name(py::FIELD_LEFT);
        if !left.is_some_and(|left| self.is_alias(left, aliases)) {
            return Ok(None);
        }
        if !children(augmented)
            .iter()
            .any(|token| token.kind() == ADD_IN_PLACE)
        {
            return Err(Unread::Unspelled);
        }
        let right = augmented.child_by_field_name(py::FIELD_RIGHT);
        literal_names(right, self.source).map(Some)
    }

    /// `_python_dunder_all_call_part`: what an `<alias>.extend([...])` or
    /// `<alias>.append("x")` adds; None when the call is on no tracked name.
    fn called(&self, call: Node<'t>, aliases: &Aliases) -> Read<Option<Names>> {
        let function = call
            .child_by_field_name(py::FIELD_FUNCTION)
            .filter(|function| function.kind() == py::ATTRIBUTE);
        let field = |name| function.and_then(|function| function.child_by_field_name(name));
        let (Some(owner), Some(method)) = (field(py::FIELD_OBJECT), field(py::FIELD_ATTRIBUTE))
        else {
            return Ok(None);
        };
        if !self.is_alias(owner, aliases) {
            return Ok(None);
        }
        let arguments = call.child_by_field_name(py::FIELD_ARGUMENTS);
        let arguments = arguments.map(entries).unwrap_or_default();
        let [argument] = arguments[..] else {
            return Err(Unread::Unspelled);
        };
        match self.text(method) {
            APPEND => string_name(argument, self.source)
                .map(|name| Some(vec![name]))
                .ok_or(Unread::Unspelled),
            EXTEND => literal_names(Some(argument), self.source).map(Some),
            _ => Err(Unread::Unspelled),
        }
    }

    /// `_python_is_module_alias_read`.
    fn reads_alias(&self, node: Node<'t>, statement: Node<'t>, aliases: &Aliases) -> bool {
        self.is_alias(node, aliases) && self.reads_modules(node, statement)
    }

    /// `_python_harmless_value`: whether `node` is a literal of builtins (or
    /// reads a tracked list) whose comparisons run no code of the project's.
    fn is_harmless_value(&self, node: Node<'t>, statement: Node<'t>, aliases: &Aliases) -> bool {
        let mut pending = vec![node];
        while let Some(node) = pending.pop() {
            let value = in_sole_parens(node);
            let harmless = match value.kind() {
                kind if SCALARS.contains(&kind) => true,
                py::IDENTIFIER => self.reads_alias(value, statement, aliases),
                py::UNARY_OPERATOR => {
                    operand_kind(value).is_some_and(|operand| NUMBERS.contains(&operand))
                }
                py::DICTIONARY => entries(value).into_iter().all(|pair| {
                    let parts = named_children(pair);
                    let whole = pair.kind() == py::PAIR && parts.len() == 2;
                    pending.extend(parts);
                    whole
                }),
                py::LIST | py::TUPLE | py::SET => {
                    pending.extend(entries(value));
                    true
                }
                _ => false,
            };
            if !harmless {
                return false;
            }
        }
        true
    }

    /// `_python_is_list_read`: a list display or a read of a tracked name.
    fn is_list_read(&self, node: Node<'t>, statement: Node<'t>, aliases: &Aliases) -> bool {
        let value = in_sole_parens(node);
        value.kind() == py::LIST || self.reads_alias(value, statement, aliases)
    }

    /// `_python_comparison_is_harmless`.
    fn comparison_is_harmless(
        &self,
        comparison: Node<'t>,
        list: Node<'t>,
        statement: Node<'t>,
        aliases: &Aliases,
    ) -> bool {
        let compared = self.compared(comparison);
        let Some(operands) = compared.as_ref() else {
            return false;
        };
        let pairs = operands.get(&list.id()).into_iter().flatten();
        pairs.copied().all(|(left, operator, right)| {
            let operator = self.spelled(operator);
            self.operator_is_harmless((left, operator, right), list, statement, aliases)
        })
    }

    /// `_python_operator_is_harmless`: for one operator of a chain, whose
    /// left or right is `list`.
    fn operator_is_harmless(
        &self,
        (left, operator, right): (Node<'t>, &str, Node<'t>),
        list: Node<'t>,
        statement: Node<'t>,
        aliases: &Aliases,
    ) -> bool {
        if operator.split_whitespace().any(|word| word == IN) {
            return left.id() != list.id()
                || (CONTAINERS.contains(&in_sole_parens(right).kind())
                    && self.is_harmless_value(right, statement, aliases));
        }
        if !COMPARISONS.contains(&operator) || left.id() == right.id() {
            return true;
        }
        let other = if left.id() == list.id() { right } else { left };
        (EQUALITIES.contains(&operator) || self.is_list_read(other, statement, aliases))
            && self.is_harmless_value(other, statement, aliases)
    }

    /// `_python_binary_is_harmless`: `__all__ + [...]` and `__all__ * 2`.
    fn binary_is_harmless(
        &self,
        binary: Node<'t>,
        list: Node<'t>,
        statement: Node<'t>,
        aliases: &Aliases,
    ) -> bool {
        let field = |name| binary.child_by_field_name(name);
        let (Some(left), Some(right)) = (field(py::FIELD_LEFT), field(py::FIELD_RIGHT)) else {
            return false;
        };
        let other = in_sole_parens(if left.id() == list.id() { right } else { left });
        match field(py::FIELD_OPERATOR).map(|operator| self.text(operator)) {
            Some(ADD) => {
                self.is_list_read(other, statement, aliases)
                    && self.is_harmless_value(other, statement, aliases)
            }
            Some(MULTIPLY) => match other.kind() {
                py::INTEGER | py::TRUE | py::FALSE => true,
                py::UNARY_OPERATOR => operand_kind(other) == Some(py::INTEGER),
                _ => false,
            },
            _ => false,
        }
    }

    /// `_python_passed_to_reader`: whether the call these arguments belong to
    /// is one of a builtin that only reads a sequence.
    fn passed_to_reader(&self, arguments: Node<'t>) -> bool {
        self.parent(arguments)
            .filter(|call| call.kind() == py::CALL)
            .and_then(|call| call.child_by_field_name(py::FIELD_FUNCTION))
            .is_some_and(|function| {
                function.kind() == py::IDENTIFIER
                    && READERS.contains(&self.spelled(function))
                    && self.names_builtin(function)
            })
    }

    /// `_python_read_is_harmless`: whether reading `identifier` cannot bind
    /// another reference to the list or pass it to code that changes it.
    fn read_is_harmless(
        &self,
        identifier: Node<'t>,
        statement: Node<'t>,
        aliases: &Aliases,
    ) -> bool {
        if self.never_runs(identifier, self.name_scope(identifier, false)) {
            return true;
        }
        let outer = self.outermost_callable(identifier, statement);
        if outer.is_some_and(|outer| !self.may_run(outer)) {
            return true;
        }
        let mut child = identifier;
        let mut at = self.parent(identifier);
        while let Some(node) = at.filter(|node| {
            [py::PARENTHESIZED_EXPRESSION, py::BOOLEAN_OPERATOR].contains(&node.kind())
        }) {
            child = node;
            at = self.parent(node);
        }
        let Some(parent) = at else {
            return true;
        };
        match parent.kind() {
            py::COMPARISON_OPERATOR => {
                self.comparison_is_harmless(parent, child, statement, aliases)
            }
            py::BINARY_OPERATOR => self.binary_is_harmless(parent, child, statement, aliases),
            py::ARGUMENT_LIST => self.passed_to_reader(parent),
            _ => only_reads(parent, child),
        }
    }

    /// `_python_dunder_all_writes`: each `__all__` the statement rebinds or
    /// mutates that is the module's.
    fn writes(&self, statement: Node<'t>, mutable_list: bool) -> Vec<Node<'t>> {
        let sites = self.sites(statement, DUNDER_ALL.as_bytes());
        let writes = |site: &&Site<'t>| {
            let through_class = match site.used {
                Use::Mutate => true,
                Use::Bind => {
                    (mutable_list || self.runs_later(site.node, statement))
                        && self.is_augmented_target(site.node)
                }
                Use::Global | Use::Read => return false,
            };
            self.owns(site, &sites)
                || (through_class && self.class_body_reaches_module(site, &sites))
        };
        let written = sites.found.iter().filter(writes);
        written.map(|site| site.node).collect()
    }

    /// `_is_top_level_rebind_target`: whether `identifier` is a bare target
    /// of the plain assignment `statement` is, which rebinds the name without
    /// changing the list it held.
    fn is_rebound(&self, identifier: Node<'t>, statement: Node<'t>) -> bool {
        statement.kind() == py::EXPRESSION_STATEMENT
            && self
                .parent(identifier)
                .filter(|parent| {
                    parent.kind() == py::ASSIGNMENT && is_field(*parent, py::FIELD_LEFT, identifier)
                })
                .and_then(|assignment| self.chained_from(assignment))
                .is_some_and(|holder| holder.id() == statement.id())
    }

    /// `_python_class_all_changes`: what literal changes directly in the
    /// class body `statement` defines add: before the first name the class
    /// binds itself, `__all__` there is the module's (#3579).
    fn class_changes(&self, class: Node<'t>, writes: &[Node<'t>]) -> Read<Names> {
        let binds = |name: &Node<'t>| {
            self.name_use(*name) == Use::Bind && self.name_scope(*name, false).id() == class.id()
        };
        let first_binding = self
            .names(class, DUNDER_ALL.as_bytes())
            .iter()
            .filter(|name| binds(name))
            .map(|name| name.start_byte())
            .min()
            .unwrap_or_else(|| class.end_byte());
        let mut names = Names::new();
        for write in writes {
            let change = self
                .changing_call(*write)
                .filter(|_| write.start_byte() < first_binding)
                .filter(|call| {
                    let direct = self.body_statement(*write, class);
                    direct.is_some_and(|direct| {
                        direct.kind() == py::EXPRESSION_STATEMENT
                            && first_named(direct).is_some_and(|only| only.id() == call.id())
                    })
                })
                .ok_or(Unread::Unspelled)?;
            let added = self.called(change, &only_dunder_all())?;
            names.extend(added.ok_or(Unread::Unspelled)?);
        }
        Ok(names)
    }

    /// The call of a method of the list `write` names.
    fn changing_call(&self, write: Node<'t>) -> Option<Node<'t>> {
        let method = self.parent(write)?;
        let call = self.parent(method)?;
        (call.kind() == py::CALL
            && is_field(call, py::FIELD_FUNCTION, method)
            && is_field(method, py::FIELD_OBJECT, write))
        .then_some(call)
    }

    /// `_python_dunder_all_default_part`: what a parameter default that is
    /// exactly an `__all__.append("x")` or `.extend([...])` adds, when its def
    /// or lambda is defined exactly once, as `statement` runs.
    fn default_part(&self, write: Node<'t>, statement: Node<'t>, aliases: &Aliases) -> Read<Names> {
        let call = self
            .parent(write)
            .and_then(|method| self.parent(method))
            .filter(|call| call.kind() == py::CALL)
            .ok_or(Unread::Unspelled)?;
        let runs_once = || {
            let mut value = call;
            while let Some(outer) = self
                .parent(value)
                .filter(|outer| outer.kind() == py::PARENTHESIZED_EXPRESSION)
            {
                value = outer;
            }
            let parameter = self.parent(value)?;
            let parameters = self.parent(parameter)?;
            let defined = self.parent(parameters)?;
            (NAMED_PARAMETERS.contains(&parameter.kind())
                && is_field(parameter, py::FIELD_VALUE, value)
                && PARAMETER_LISTS.contains(&parameters.kind())
                && self.default_runs(defined, statement))
            .then_some(())
        };
        runs_once().ok_or(Unread::Unspelled)?;
        self.called(call, aliases)?.ok_or(Unread::Unspelled)
    }

    /// `_python_dunder_all_default_runs`.
    fn default_runs(&self, defined: Node<'t>, statement: Node<'t>) -> bool {
        match defined.kind() {
            py::FUNCTION_DEFINITION => {
                defined.id() == statement.id()
                    || self.parent(defined).is_some_and(|parent| {
                        parent.kind() == py::DECORATED_DEFINITION && parent.id() == statement.id()
                    })
            }
            // `name = lambda x=__all__.append("A"): ...`.
            py::LAMBDA => assignment_of(statement)
                .is_some_and(|assignment| is_field(assignment, py::FIELD_RIGHT, defined)),
            _ => false,
        }
    }

    /// `_python_name_has_deferred_hazard_after`: where the first statement
    /// starts that defines a callable that changes or hands on the module's
    /// `name` whenever it is called.
    fn first_late_change(&self, name: &str) -> Option<usize> {
        let alone = Aliases::from([name.to_owned()]);
        let changes = |statement: &Node<'t>| {
            let sites = self.sites(*statement, name.as_bytes());
            sites.found.iter().any(|site| {
                self.reaches_module(site, &sites)
                    && self.runs_later(site.node, *statement)
                    && match site.used {
                        Use::Mutate | Use::Bind => true,
                        Use::Read => !self.read_is_harmless(site.node, *statement, &alone),
                        Use::Global => false,
                    }
            })
        };
        let statements = self.statements_with(name.as_bytes());
        let first = statements
            .iter()
            .filter(|node| node.is_named())
            .find(|node| changes(node));
        first.map(Node::start_byte)
    }
}

fn only_dunder_all() -> Aliases {
    Aliases::from([DUNDER_ALL.to_owned()])
}

/// `_DunderAllReader`: reads the list one top-level statement after the
/// other, with the other names that hold it.
struct Reader<'m, 't> {
    module: &'m Module<'t>,
    /// None once the source no longer spells what `__all__` holds.
    names: Option<Names>,
    defined: bool,
    is_tuple: bool,
    aliases: Aliases,
    /// The names a def or lambda body may hand on whenever it is called.
    late_reads: HashSet<String>,
    /// Each name asked about, with where a statement first lets a later call
    /// change it.
    late_changes: HashMap<String, Option<usize>>,
}

impl<'m, 't> Reader<'m, 't> {
    fn new(module: &'m Module<'t>) -> Self {
        Reader {
            module,
            names: Some(Names::new()),
            defined: false,
            is_tuple: false,
            aliases: only_dunder_all(),
            late_reads: HashSet::new(),
            late_changes: HashMap::new(),
        }
    }

    fn read(mut self) -> Option<BTreeSet<String>> {
        for statement in named_children(self.module.root) {
            match self.take(statement) {
                Ok(()) => {}
                Err(Unread::Late) => return None,
                Err(Unread::Unspelled) => self.set(None, false),
            }
        }
        let names = self.names.filter(|_| self.defined)?;
        Some(names.into_iter().collect())
    }

    fn set(&mut self, names: Option<Names>, is_tuple: bool) {
        self.defined = true;
        self.names = names;
        self.is_tuple = is_tuple;
    }

    fn take(&mut self, statement: Node<'t>) -> Read<()> {
        if self.drops_aliases(statement) {
            return Ok(());
        }
        let assignment = assignment_of(statement);
        let chain = assignment.and_then(|assignment| self.module.chain(assignment));
        if let Some(chain) = &chain {
            if self.binds_aliases(statement, chain)? {
                return Ok(());
            }
        }
        let part = self.change(statement)?;
        // A plain assignment that rebinds another name of the list and leaves
        // `__all__` alone takes that name from the list (#3580).
        if let Some(chain) = chain.filter(|chain| !sets_dunder_all(chain)) {
            self.forget(&chain.targets);
        }
        match part {
            Some(part) => self.add(part, assignment),
            None => Ok(()),
        }
    }

    fn forget(&mut self, names: &[String]) {
        for name in names {
            self.aliases.remove(name);
        }
    }

    fn add(&mut self, part: Names, assignment: Option<Node<'t>>) -> Read<()> {
        // A plain assignment replaces what earlier statements listed.
        if let Some(assignment) = assignment.filter(|at| self.module.sets_all(*at)) {
            let value = in_parens(assignment.child_by_field_name(py::FIELD_RIGHT));
            let is_tuple = value.is_some_and(|value| value.kind() == py::TUPLE);
            self.set(Some(part), is_tuple);
            self.aliases = only_dunder_all();
        } else {
            self.defined = true;
            if let Some(names) = &mut self.names {
                names.extend(part);
            }
        }
        if !self.is_tuple && self.names.is_some() && !self.aliases.is_disjoint(&self.late_reads) {
            return Err(Unread::Late);
        }
        Ok(())
    }

    /// Take a `del x` of names other than `__all__`.
    fn drops_aliases(&mut self, statement: Node<'t>) -> bool {
        if statement.kind() != py::DELETE_STATEMENT {
            return false;
        }
        let spelled = |target: Node<'t>| {
            let name = self.module.spelled(target);
            (target.kind() == py::IDENTIFIER && name != DUNDER_ALL).then(|| name.to_owned())
        };
        let dropped: Option<Names> = named_children(statement).into_iter().map(spelled).collect();
        if let Some(dropped) = &dropped {
            self.forget(dropped);
        }
        dropped.is_some()
    }

    /// Take a plain `a = b = value` that sets `__all__` or names its list;
    /// false for any other, which the general reading takes.
    fn binds_aliases(&mut self, statement: Node<'t>, chain: &Chain<'t>) -> Read<bool> {
        let value = in_parens(chain.value);
        let shares = value.is_some_and(|value| self.module.is_alias(value, &self.aliases));
        let sets_all = sets_dunder_all(chain);
        if shares && (self.defined || !sets_all) {
            self.share(&chain.targets, statement)?;
        } else if shares {
            self.set(None, false);
        } else if sets_all {
            self.replace(statement, chain, value)?;
        }
        Ok(shares || sets_all)
    }

    /// `targets` name what `__all__` holds: one list with it, or a tuple,
    /// which nothing changes.
    fn share(&mut self, targets: &[String], statement: Node<'t>) -> Read<()> {
        if self.defined && !self.is_tuple {
            let new = targets.iter().filter(|name| !self.aliases.contains(*name));
            let new: Vec<String> = new.cloned().collect();
            self.refuse_late_changes(&new, statement)?;
            self.aliases.extend(targets.iter().cloned());
        } else if !targets.iter().any(|name| name == DUNDER_ALL) {
            self.forget(targets);
        }
        Ok(())
    }

    /// `__all__` holds a new value, and every other target with it.
    fn replace(
        &mut self,
        statement: Node<'t>,
        chain: &Chain<'t>,
        value: Option<Node<'t>>,
    ) -> Read<()> {
        let targets: Aliases = chain.targets.iter().cloned().collect();
        let Ok(names) = literal_names(chain.value, self.module.source) else {
            self.written(statement, false)?;
            self.aliases = targets;
            self.set(None, false);
            return Ok(());
        };
        let is_tuple = value.is_some_and(|value| value.kind() == py::TUPLE);
        if is_tuple {
            self.aliases = only_dunder_all();
        } else {
            if !self.late_reads.is_disjoint(&targets) {
                return Err(Unread::Late);
            }
            self.refuse_late_changes(&chain.targets, statement)?;
            self.aliases = targets;
        }
        self.set(Some(names), is_tuple);
        Ok(())
    }

    fn refuse_late_changes(&mut self, names: &[String], statement: Node<'t>) -> Read<()> {
        for name in names {
            let first = *self
                .late_changes
                .entry(name.clone())
                .or_insert_with(|| self.module.first_late_change(name));
            if first.is_some_and(|first| first < statement.end_byte()) {
                return Err(Unread::Late);
            }
        }
        Ok(())
    }

    /// Whether changing the list through any of its names changes `__all__`.
    fn is_mutable(&self) -> bool {
        self.defined && !self.is_tuple && self.names.is_some()
    }

    /// `_python_dunder_all_part`: what an expression statement adds to
    /// `__all__` or another name of its list: an assignment, a `+=`, an
    /// `.extend([...])` or an `.append("x")`; None when it touches none.
    fn part(&self, statement: Node<'t>) -> Read<Option<Names>> {
        let Some(expression) = first_named(statement) else {
            return Ok(None);
        };
        let alone = only_dunder_all();
        let allowed = if self.is_mutable() {
            &self.aliases
        } else {
            &alone
        };
        match expression.kind() {
            py::ASSIGNMENT if self.module.sets_all(expression) => {
                let right = expression.child_by_field_name(py::FIELD_RIGHT);
                literal_names(right, self.module.source).map(Some)
            }
            py::AUGMENTED_ASSIGNMENT => self.module.added(expression, allowed),
            py::CALL => self.module.called(expression, allowed),
            _ => Ok(None),
        }
    }

    /// `_python_dunder_all_change`: what one top-level statement adds to
    /// `__all__`; None when it leaves it alone.
    fn change(&mut self, statement: Node<'t>) -> Read<Option<Names>> {
        let mutable_list = self.is_mutable();
        if statement.kind() == py::EXPRESSION_STATEMENT {
            match self.part(statement) {
                Ok(None) => {}
                Ok(part) => return Ok(part),
                Err(unread) => {
                    self.written(statement, mutable_list)?;
                    return Err(unread);
                }
            }
        }
        let writes = self.written(statement, mutable_list)?;
        if writes.is_empty() {
            return Ok(None);
        }
        let definition = statement.child_by_field_name(py::FIELD_DEFINITION);
        let definition = definition.unwrap_or(statement);
        if definition.kind() == py::CLASS_DEFINITION {
            return self.module.class_changes(definition, &writes).map(Some);
        }
        // `def f(x=__all__.append("A"))` changes the list as the def runs; any
        // other change here is one the literals do not spell.
        let mut names = Names::new();
        for write in writes {
            let part = self.module.default_part(write, statement, &self.aliases)?;
            names.extend(part);
        }
        Ok(Some(names))
    }

    /// `_python_alias_escapes_or_writes`: the statement's writes to the list,
    /// by any of its names; Unspelled when it hands the list on.
    fn written(&mut self, statement: Node<'t>, mutable_list: bool) -> Read<Vec<Node<'t>>> {
        let module = self.module;
        let mut writes = module.writes(statement, mutable_list);
        let mut escapes = false;
        let spelled = module.spellings(statement);
        let spelled = spelled
            .into_iter()
            .filter_map(|name| std::str::from_utf8(name).ok());
        for alias in spelled.filter(|name| self.aliases.contains(*name)) {
            let sites = module.sites(statement, alias.as_bytes());
            for site in &sites.found {
                if !module.reaches_module(site, &sites) {
                    continue;
                }
                if site.used == Use::Read {
                    if module.read_is_harmless(site.node, statement, &self.aliases) {
                        continue;
                    }
                    if module.runs_later(site.node, statement) {
                        self.late_reads.insert(alias.to_owned());
                        if mutable_list {
                            return Err(Unread::Late);
                        }
                    }
                    escapes = mutable_list;
                } else if alias != DUNDER_ALL
                    && (site.used == Use::Mutate
                        || (site.used == Use::Bind && !module.is_rebound(site.node, statement)))
                {
                    if module.runs_later(site.node, statement) {
                        return Err(Unread::Late);
                    }
                    if mutable_list {
                        writes.push(site.node);
                    }
                }
            }
        }
        if writes
            .iter()
            .any(|write| module.runs_later(*write, statement))
        {
            return Err(Unread::Late);
        }
        if escapes {
            return Err(Unread::Unspelled);
        }
        Ok(writes)
    }
}

fn sets_dunder_all(chain: &Chain<'_>) -> bool {
    chain.targets.iter().any(|name| name == DUNDER_ALL)
}

#[cfg(test)]
mod tests;
