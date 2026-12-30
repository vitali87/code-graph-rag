//! What a call's name resolves to: `CallResolver.resolve_function_call` for
//! JS/TS (`call_resolver.py`), its stages in its order:
//!
//! 1. What the place of the call decides (`by_place`): the declaration a
//!    bare name is bound to there, a member read off `this`, a definition of
//!    a function around the caller, an object literal's member; or that the
//!    name is a parameter or a local value, which names nothing.
//! 2. What the call's own shape decides (`by_shape`): an invoked function
//!    expression, `super`, a chain of calls (`chains`).
//! 3. The file's imports and its own definitions (`by_file`), then that the
//!    name is another package's (`is_external`), then the name alone
//!    (`only_member`, `best_named`), a guess the verdict says is one.
//!
//! From 2 on, the answer to a call whose receiver has no known type is the
//! same all over the file, and is kept for it.

use std::cell::{OnceCell, RefCell};
use std::collections::{HashMap, HashSet, VecDeque};

use tree_sitter::Node;

use super::bare::{unwrapped, BareBinding, BareBindings, Collector};
use super::call_names::INVOKED;
use super::classes::{project_of, without_none};
use super::elements::FieldTypes;
use super::intros::{Introduction, Introductions};
use super::nodes::{field_text, name_of, DOT};
use super::scopes::bound_by_scope;
use super::sides::THIS_PREFIX;
use super::types::{member_of, Typer, Types};
use super::view::{ASSIGNMENT_SUFFIX, DEFAULT_SUFFIX};
use crate::engine::go::calls::view::is_identifier;
use crate::engine::go::extract::named_children;
use crate::engine::js_ts::extras::natural_qn;
use crate::engine::js_ts::imports::has_aliased_scheme;
use crate::engine::js_ts::syntax as sx;
use crate::engine::merge::registry::{container_of, last_part};
use crate::engine::merge::Label;

const COLON: char = ':';
const PATH: &str = "::";
const OPEN: char = '(';
const CLOSE: char = ')';
const SLASH: char = '/';
const SUPER: &str = "super";
const CONSTRUCTOR: &str = "constructor";
const SELF: &str = "self";
/// `cs.EdgeResolution`.
const EXACT: &str = "exact";
const OVERLOAD: &str = "overload";
pub(super) const GUESSED: &str = "heuristic";
/// The receivers that are the caller's own object
/// (`cs.SELF_RECEIVER_KEYWORDS`).
const OWN_RECEIVERS: [&str; 3] = [SELF, "cls", sx::THIS];
/// The receivers that stand for the module (`cs.JS_MODULE_RECEIVERS`).
const MODULE_RECEIVERS: [&str; 3] = ["exports", "module", sx::THIS];
/// `cs.JS_CONST_KEYWORD`.
const CONST: &str = "const";
/// `cs.JS_BUILTIN_TYPES`, whose members are the language's.
pub(super) const BUILTIN_TYPES: [&str; 12] = [
    "Array", "Object", "String", "Number", "Date", "RegExp", "Function", "Map", "Set", "Promise",
    "Error", "Boolean",
];

/// What a call is made on, where Python's call names do not say
/// (`cs.CallReceiver`).
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Hash)]
pub enum Receiver {
    #[default]
    Other,
    None,
    Own,
}

impl Receiver {
    /// The receiver a `cs.CallReceiver` says.
    pub fn of(written: &str) -> Receiver {
        match written {
            "none" => Receiver::None,
            SELF => Receiver::Own,
            _ => Receiver::Other,
        }
    }
}

/// How sure an answer is (`CallResolver.last_verdict`): bound exactly, or a
/// guess, told by what it was made on.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub enum Verdict {
    #[default]
    Exact,
    Guess,
    ModuleMember,
    WildcardImport,
    /// The receiver is read by the name of a class it is not known to be.
    ReceiverName,
    /// One of the several definitions the call may reach.
    Overload,
    /// The winner among so many definitions of the name (`NameMatch`).
    Name {
        target: String,
        candidates: usize,
    },
}

impl Verdict {
    /// As Python holds it: a `cs.EdgeResolution` or a `cs.HeuristicKind`,
    /// and the winner of several with how many they were.
    pub fn named(self) -> (&'static str, Option<(String, usize)>) {
        match self {
            Verdict::Exact => (EXACT, None),
            Verdict::Overload => (OVERLOAD, None),
            Verdict::Guess => (GUESSED, None),
            Verdict::ModuleMember => ("module_member", None),
            Verdict::WildcardImport => ("wildcard_import", None),
            Verdict::ReceiverName => ("receiver_name", None),
            Verdict::Name { target, candidates } => (GUESSED, Some((target, candidates))),
        }
    }

    /// `resolution_label`: the `cs.EdgeResolution` an edge says.
    pub fn resolution(&self) -> &'static str {
        match self {
            Verdict::Exact => EXACT,
            Verdict::Overload => OVERLOAD,
            _ => GUESSED,
        }
    }
}

/// A call as its caller asks for it: the name it is written by, and what is
/// known where it stands.
#[derive(Clone, Copy)]
pub struct Site<'q, 't> {
    pub name: &'q str,
    /// The types of the variables the caller sees.
    pub types: &'q Types,
    pub class_context: Option<&'q str>,
    pub caller: Option<&'q str>,
    /// The caller's node, for what it and the functions around it bind.
    pub node: Option<Node<'t>>,
    /// The byte the call starts at.
    pub point: Option<usize>,
    pub receiver: Receiver,
    /// Whether the declarations bare names are bound to count.
    pub binds_bare: bool,
    /// Whether the name is a JSX tag's, `<Menu.Item />`, which Python looks
    /// up as no language's: the rules that tell a JS/TS receiver are left
    /// out, and the name alone finds more.
    pub is_tag: bool,
}

impl<'q, 't> Site<'q, 't> {
    /// A name read with no call, caller or place of its own.
    pub(super) fn of_name(name: &'q str, types: &'q Types) -> Site<'q, 't> {
        Site {
            name,
            types,
            class_context: None,
            caller: None,
            node: None,
            point: None,
            receiver: Receiver::Other,
            binds_bare: true,
            is_tag: false,
        }
    }
}

/// What a call resolves to.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct Resolved {
    /// The definition, with its label.
    pub target: Option<(Label, String)>,
    pub verdict: Verdict,
    /// The definition a binding named, which no later step may spread over
    /// its namesakes (`last_bound_member`).
    pub bound: Option<String>,
}

/// What one stage says of a call: None passes it on; an answer of None is
/// that the call reaches no definition.
type Decided = Option<Option<String>>;

/// An answer that holds for the whole file: the definition, and how sure.
type Answer = (Option<String>, Verdict);

/// What an answer is kept for: the name, what it is read off, and whether a
/// tag asked.
type Key = (String, Receiver, bool);

/// Resolves the calls of one file, in the order they are asked for: an
/// answer kept for the file is the first caller's.
pub struct Resolver<'c, 't> {
    pub typer: Typer<'c, 't>,
    pub(super) introductions: Introductions<'c, 't>,
    pub(super) verdict: RefCell<Verdict>,
    pub(super) bound: RefCell<Option<String>>,
    kept: RefCell<HashMap<Key, Answer>>,
    /// The file's bare bindings, and what it imports; None where a lookup
    /// gave up.
    bare: OnceCell<Option<BareBindings>>,
    introduced: OnceCell<Option<Collector<'t>>>,
    imported: OnceCell<Option<HashSet<String>>>,
    pub(super) field_types: OnceCell<FieldTypes>,
}

/// The name a search by name looks for (`_trie_search_name`).
fn searched_name(name: &str) -> &str {
    name.rsplit([DOT, COLON]).next().unwrap_or(name)
}

/// `name.partition(".")`: the head, and the rest of a dotted name.
pub(super) fn head_and_rest(name: &str) -> (&str, Option<&str>) {
    match name.split_once(DOT) {
        Some((head, rest)) => (head, Some(rest)),
        None => (name, None),
    }
}

/// `_is_method_chain`: a dotted name some part of which holds a call.
fn is_chain(name: &str) -> bool {
    name.contains(DOT)
        && name
            .split(DOT)
            .any(|part| part.contains(OPEN) && part.contains(CLOSE))
}

/// `qualified_name.rpartition(".")[0]`, empty without a dot.
pub(super) fn holder_of(qualified_name: &str) -> &str {
    qualified_name
        .rfind(DOT)
        .map_or("", |at| &qualified_name[..at])
}

fn is_default_import(target: &str) -> bool {
    target.ends_with(DEFAULT_SUFFIX) || target.ends_with(ASSIGNMENT_SUFFIX)
}

impl<'c, 't> Resolver<'c, 't> {
    pub fn new(typer: Typer<'c, 't>) -> Resolver<'c, 't> {
        Resolver {
            typer,
            introductions: Introductions::new(typer.file),
            verdict: RefCell::default(),
            bound: RefCell::default(),
            kept: RefCell::default(),
            bare: OnceCell::new(),
            introduced: OnceCell::new(),
            imported: OnceCell::new(),
            field_types: OnceCell::new(),
        }
    }

    /// `resolve_function_call`; None when a re-export lookup gave up on the
    /// way, which costs the call its answer.
    pub fn resolve(&self, site: Site<'_, 't>) -> Option<Resolved> {
        self.typer.gave_up();
        let found = self.target(site);
        self.answer(found)
    }

    /// What was found, with how sure it is; None when a re-export lookup
    /// gave up on the way.
    pub(super) fn answer(&self, found: Option<String>) -> Option<Resolved> {
        if self.typer.gave_up() {
            return None;
        }
        Some(Resolved {
            target: found.map(|name| {
                // A builtin's member is no definition of the graph.
                (self.view().label(&name).unwrap_or(Label::Function), name)
            }),
            verdict: self.verdict.take(),
            bound: self.bound.take(),
        })
    }

    pub(super) fn view(&self) -> &'c super::view::View<'c> {
        self.typer.view
    }

    pub(super) fn module_qn(&self) -> &'c str {
        self.typer.module_qn()
    }

    /// The definition a call reaches; `verdict` and `bound` say how.
    pub(super) fn target(&self, site: Site<'_, 't>) -> Option<String> {
        self.verdict.take();
        self.bound.take();
        let found = self.implemented(self.looked_up(site)?);
        self.constructed(found, site)
    }

    pub(super) fn guess(&self, verdict: Verdict) {
        self.verdict.replace(verdict);
    }

    pub(super) fn registered(&self, qualified_name: String) -> Option<String> {
        Some(qualified_name).filter(|name| self.view().is_registered(name))
    }

    pub(super) fn imported(&self, name: &str) -> Option<&'c String> {
        self.view().imported(self.module_qn(), name)
    }

    /// `_redirect_protocol_method`: a protocol's method never runs; the one
    /// class it is named after does.
    fn implemented(&self, found: String) -> String {
        let Some((class, method)) = found.rsplit_once(DOT) else {
            return found;
        };
        self.view()
            .implementer(class)
            .and_then(|running| self.registered(member_of(running, method)))
            .unwrap_or(found)
    }

    /// `_reject_class_via_value_receiver`: `value.Name()` constructs no
    /// class: a receiver must name one the class is nested in, or a module.
    fn constructed(&self, found: String, site: Site<'_, 't>) -> Option<String> {
        let is_class = self.view().label(&found) == Some(Label::Class);
        let Some((receiver, member)) = site.name.rsplit_once(DOT).filter(|_| is_class) else {
            return Some(found);
        };
        if receiver.contains(PATH) || self.constructs_through(receiver, &found, site) {
            return Some(found);
        }
        self.nested_class(receiver, member)
    }

    /// `_receiver_names_a_type_or_module`.
    fn constructs_through(&self, receiver: &str, found: &str, site: Site<'_, 't>) -> bool {
        let (head, rest) = head_and_rest(receiver);
        if !is_identifier(head) {
            return false;
        }
        if rest.is_none() && self.owns_nested(head, found, site) {
            return true;
        }
        let Some(full) = self.receiver_qn(head, rest) else {
            return false;
        };
        if self.view().label(&full) == Some(Label::Class) {
            self.is_nested_in(found, &full)
        } else {
            self.view().is_namespace(&full)
        }
    }

    /// `_receiver_owns_nested_class`: whether the class is nested in the
    /// caller's own, or in the one a variable is typed as.
    fn owns_nested(&self, head: &str, found: &str, site: Site<'_, 't>) -> bool {
        let own = site.class_context.filter(|_| OWN_RECEIVERS.contains(&head));
        if own.is_some_and(|class| self.is_nested_in(found, class)) {
            return true;
        }
        site.types
            .get(head)
            .filter(|written| !written.is_empty())
            .and_then(|written| {
                self.view()
                    .definition_named(without_none(written), self.module_qn())
            })
            .is_some_and(|class| {
                self.view().label(&class) == Some(Label::Class) && self.is_nested_in(found, &class)
            })
    }

    /// `_class_is_nested_in`: in the class or one above it.
    fn is_nested_in(&self, found: &str, class: &str) -> bool {
        let lineage = self.view().lineage(class);
        lineage
            .into_iter()
            .any(|ancestor| found.starts_with(&member_of(ancestor, "")))
    }

    /// `_receiver_base_qn` with the rest of the receiver: the class or the
    /// module its first name is.
    fn receiver_qn(&self, head: &str, rest: Option<&str>) -> Option<String> {
        let view = self.view();
        let is_class = |name: &String| view.label(name) == Some(Label::Class);
        let base = view
            .definition_named(head, self.module_qn())
            .filter(is_class)
            .or_else(|| {
                self.imported(head)
                    .filter(|target| is_class(target) || view.is_namespace(target))
                    .cloned()
            })?;
        Some(match rest {
            Some(rest) => member_of(&base, rest),
            None => base,
        })
    }

    /// `_nested_class_under_receiver`: the class of the name the receiver's
    /// own class holds or inherits.
    fn nested_class(&self, receiver: &str, member: &str) -> Option<String> {
        let (head, rest) = head_and_rest(receiver);
        let owner = Some(head)
            .filter(|head| is_identifier(head))
            .and_then(|head| self.receiver_qn(head, rest))?;
        if self.view().label(&owner) != Some(Label::Class) {
            return None;
        }
        self.view()
            .lineage(&owner)
            .into_iter()
            .map(|ancestor| member_of(ancestor, member))
            .find(|nested| self.view().label(nested) == Some(Label::Class))
    }

    /// `_resolve_function_call`.
    fn looked_up(&self, site: Site<'_, 't>) -> Option<String> {
        let typed = self.with_module_receiver(site);
        let site = Site {
            types: typed.as_ref().unwrap_or(site.types),
            ..site
        };
        if let Some(answer) = self.by_place(site) {
            return answer;
        }
        let key = site
            .types
            .is_empty()
            .then(|| (site.name.to_owned(), site.receiver, site.is_tag));
        if let Some((found, verdict)) = key.as_ref().and_then(|key| self.recall(key)) {
            self.guess(verdict);
            return found;
        }
        if let Some(answer) = self.by_shape(site) {
            return answer;
        }
        let (answer, is_shared) = self.by_file(site);
        if let Some(key) = key.filter(|_| is_shared && !self.typer.is_giving_up()) {
            let verdict = self.verdict.borrow().clone();
            self.kept
                .borrow_mut()
                .insert(key, (answer.clone(), verdict));
        }
        answer
    }

    fn recall(&self, key: &Key) -> Option<Answer> {
        self.kept.borrow().get(key).cloned()
    }

    /// The stages whose answers hold for the whole file, and whether this
    /// one does: a member of a sibling mixin is its caller's class's.
    fn by_file(&self, site: Site<'_, 't>) -> (Option<String>, bool) {
        let found = self.via_imports(site).or_else(|| self.in_module(site.name));
        if found.is_some() {
            return (found, true);
        }
        let sibling = site
            .class_context
            .and_then(|class| self.sibling_member(site.name, class));
        if sibling.is_some() {
            return (sibling, false);
        }
        if self.is_external(site) {
            return (None, true);
        }
        let found = if site.name.contains(DOT) && !site.is_tag {
            self.guess(Verdict::Guess);
            let only = self.only_member(site.name, None);
            if let Some(target) = &only {
                self.guess(Verdict::Name {
                    target: target.clone(),
                    candidates: 1,
                });
            }
            only
        } else {
            self.best_named(site)
        };
        (found, true)
    }

    /// `_with_module_receiver_type`: the caller's types with that of a
    /// module-level variable, this file's or an imported one, the call is
    /// made on; None when it adds none.
    fn with_module_receiver(&self, site: Site<'_, 't>) -> Option<Types> {
        let (head, rest) = head_and_rest(site.name);
        let point = site
            .point
            .filter(|_| !site.is_tag && rest.is_some() && !site.types.contains_key(head))?;
        let class = self
            .module_receiver(head, point)
            .filter(|class| !class.is_empty())?;
        let mut types = site.types.clone();
        types.insert(head.to_owned(), class);
        Some(types)
    }

    /// `_js_module_receiver_type`.
    fn module_receiver(&self, name: &str, point: usize) -> Option<String> {
        let (view, typer) = (self.view(), self.typer);
        let mut owner = self.module_qn().to_owned();
        let mut written = typer.module_types(&owner).get(name).cloned();
        if written.is_none() {
            let target = self.imported(name).filter(|target| {
                !target.is_empty() && !view.is_package_import(self.module_qn(), name)
            })?;
            let followed = typer.followed(target, false, false)?;
            let holder = holder_of(&followed);
            let binding = last_part(&followed);
            owner = view
                .js_ts_module(holder)
                .unwrap_or_else(|| holder.to_owned());
            if followed == *target && !view.exports(&owner, binding) {
                return None;
            }
            written = typer.module_types(&owner).get(binding).cloned();
        }
        let mut written = written?;
        let root = typer.file.root;
        let is_shadowed = root
            .named_descendant_for_byte_range(point, point + 1)
            .is_some_and(|here| bound_by_scope(typer.file, here, name, None));
        if is_shadowed {
            return None;
        }
        if !written.contains(DOT) {
            written = view
                .imported(&owner, &written)
                .cloned()
                .unwrap_or_else(|| member_of(&owner, &written));
        }
        let class = typer.reexported(&written, false)?;
        self.is_type(&class).then_some(class)
    }

    /// Whether the name is one a value is typed by
    /// (`_CONSTRUCTIBLE_NODE_TYPES`).
    pub(super) fn is_type(&self, qualified_name: &str) -> bool {
        matches!(
            self.view().label(qualified_name),
            Some(Label::Class | Label::Enum | Label::Type | Label::Interface)
        )
    }

    /// `_resolve_caller_scoped_stages`: what is so for this call alone.
    fn by_place(&self, site: Site<'_, 't>) -> Decided {
        self.bare_binding(site)
            .or_else(|| self.this_member(site))
            .or_else(|| self.enclosing_definition(site).map(Some))
            .or_else(|| self.prototype_sibling(site).map(Some))
            .or_else(|| self.object_member(site).map(Some))
            .or_else(|| self.hidden_by_local(site).then_some(None))
    }

    /// `_resolve_js_bare_binding`: what the innermost declaration around the
    /// call binds the name to. Two callbacks of one caller can each hold a
    /// helper of the name.
    fn bare_binding(&self, site: Site<'_, 't>) -> Decided {
        let point = site.point.filter(|_| site.binds_bare)?;
        let entries = self.bare_bindings()?.get(site.name)?;
        let own = site
            .caller
            .and_then(|caller| self.own_body_name(caller, site.name));
        if own.is_some() {
            return None;
        }
        let visible = entries
            .iter()
            .filter(|entry| entry.covers(point))
            .min_by_key(|entry| entry.end - entry.start);
        match visible {
            Some(entry) if !entry.is_imported => {
                self.bound.replace(entry.target.clone());
                Some(entry.target.clone())
            }
            _ => Some(
                self.via_imports(Site {
                    point: None,
                    ..site
                })
                .or_else(|| self.module_definition(site.name, entries))
                .or_else(|| self.cut_off_binding(entries, point)),
            ),
        }
    }

    /// Every introduction of every name in the file; None for one whose
    /// names a `with` makes dynamic.
    pub(super) fn introduced(&self) -> Option<&Collector<'t>> {
        let collect = || Collector::collect(self.typer.file.root, self.typer.source());
        self.introduced.get_or_init(collect).as_ref()
    }

    pub(super) fn bare_bindings(&self) -> Option<&BareBindings> {
        let bindings = self.bare.get_or_init(|| {
            // Worked out once, for whichever call asks first: how sure an
            // alias is says nothing of that call.
            let judged = self.verdict.borrow().clone();
            let bindings = self
                .introduced()
                .map(|introduced| self.typer.bare_bindings(introduced, &self.import_aliases()))
                .unwrap_or_default();
            self.verdict.replace(judged);
            (!self.typer.is_giving_up()).then_some(bindings)
        });
        self.typer.noted(bindings.as_ref())
    }

    /// `_js_import_aliases`: what each top-level `const $ = dom.$` that
    /// names an import stands for.
    fn import_aliases(&self) -> HashMap<String, String> {
        let source = self.typer.source();
        let mut aliases = HashMap::new();
        if self.view().import_map(self.module_qn()).is_empty() {
            return aliases;
        }
        let declarators = named_children(self.typer.file.root)
            .into_iter()
            .filter(|declaration| {
                declaration.kind() == sx::LEXICAL_DECLARATION
                    && field_text(*declaration, sx::FIELD_KIND, source).as_deref() == Some(CONST)
            })
            .flat_map(named_children);
        for declarator in declarators {
            let alias = field_text(declarator, sx::FIELD_NAME, source);
            let value = declarator.child_by_field_name(sx::FIELD_VALUE);
            let (Some(alias), Some(value)) = (alias.filter(|alias| !alias.is_empty()), value)
            else {
                continue;
            };
            if let Some(target) = self.imported_value(unwrapped(value)) {
                aliases.insert(alias, target);
            }
        }
        aliases
    }

    /// `_js_imported_value`: the definition an imported name, or a member of
    /// an imported namespace, stands for.
    fn imported_value(&self, value: Node<'t>) -> Option<String> {
        let source = self.typer.source();
        if value.kind() == sx::IDENTIFIER {
            let name = name_of(value, source).filter(|name| self.imported(name).is_some())?;
            return self.via_imports(Site::of_name(&name, &Types::new()));
        }
        if value.kind() != sx::MEMBER_EXPRESSION {
            return None;
        }
        let receiver = field_text(value, sx::FIELD_OBJECT, source)?;
        let member = field_text(value, sx::FIELD_PROPERTY, source)?;
        let target = self
            .imported(&receiver)
            .filter(|_| self.view().binds_whole_module(self.module_qn(), &receiver))?;
        self.namespace_member(target, &member, false)
    }

    /// `_js_module_definition`: the one definition the module itself gives
    /// the name, of those whose qualified name does not tell them from a
    /// callback's local.
    fn module_definition(&self, name: &str, entries: &[BareBinding]) -> Option<String> {
        let natural = self.registered(member_of(self.module_qn(), name))?;
        let variants = self.view().variants(&natural);
        let mut own = variants.into_iter().filter(|(variant, _)| {
            let is_local = entries
                .iter()
                .any(|entry| entry.target.as_deref() == Some(variant));
            !is_local && !self.is_only_member(variant)
        });
        let (only, _) = own.next()?;
        own.next().is_none().then(|| only.to_owned())
    }

    /// `_js_binding_cut_off`: the one function the file binds the name to,
    /// when a syntax error may have closed its scope too early or opened it
    /// too late. A guess.
    fn cut_off_binding(&self, entries: &[BareBinding], point: usize) -> Option<String> {
        let targets: HashSet<&String> = entries
            .iter()
            .filter(|entry| entry.may_be_cut_off && !entry.covers(point))
            .filter_map(|entry| entry.target.as_ref())
            .collect();
        let mut targets = targets.into_iter();
        let only = targets.next().filter(|_| targets.next().is_none())?;
        self.guess(Verdict::Guess);
        Some(only.clone())
    }

    /// `_resolve_js_this_member`: `this` in a class member follows either
    /// the prototype or the constructor chain.
    fn this_member(&self, site: Site<'_, 't>) -> Decided {
        let class = site.class_context?;
        let member = site
            .name
            .strip_prefix(THIS_PREFIX)
            .filter(|member| !member.contains(DOT))?;
        let is_static = self.typer.this_names_class(site.point?)?;
        self.typer.member(class, member)?;
        if !is_static {
            if let Some(own) = self.typer.instance_member(class, member) {
                return Some(Some(own));
            }
        }
        if is_static || self.typer.keeps_static(class, member) {
            return Some(self.typer.static_member_target(class, member));
        }
        Some(None)
    }

    /// `_resolve_enclosing_scope`: what the caller, or a function around it,
    /// defines under a bare name. The class of a method lends its members to
    /// no bare name.
    fn enclosing_definition(&self, site: Site<'_, 't>) -> Option<String> {
        let caller = site.caller.filter(|_| !site.name.contains(DOT))?;
        let view = self.view();
        let mut scope = caller;
        loop {
            let is_function = matches!(view.label(scope), Some(Label::Function | Label::Method));
            if scope == caller || is_function || site.is_tag {
                let found = self
                    .scope_definition(scope, site.name)
                    .or_else(|| self.own_body_name(scope, site.name));
                if found.is_some() {
                    return found;
                }
            }
            scope = holder_of(scope);
            if scope == self.module_qn() || !view.is_registered(scope) {
                return None;
            }
        }
    }

    /// `_scope_candidate` of a scope, then of the name it shares with its
    /// duplicates.
    fn scope_definition(&self, scope: &str, name: &str) -> Option<String> {
        let candidate = |scope: &str| {
            self.registered(member_of(scope, name))
                .filter(|found| !self.is_only_member(found) && !self.is_hidden_in_body(found))
        };
        candidate(scope).or_else(|| {
            let natural = natural_qn(scope);
            (natural != scope).then(|| candidate(natural)).flatten()
        })
    }

    /// `_own_body_scoped_name`: a function expression's own name, which its
    /// body alone knows.
    fn own_body_name(&self, scope: &str, name: &str) -> Option<String> {
        if !self.view().marks_of(scope).is_body_scoped {
            return None;
        }
        let natural = natural_qn(scope);
        (last_part(natural) == name).then(|| {
            let known = self.view().is_registered(natural);
            if known { natural } else { scope }.to_owned()
        })
    }

    /// `_name_hidden_in_body`: whether every definition of the name is a
    /// function expression only its own body knows.
    fn is_hidden_in_body(&self, qualified_name: &str) -> bool {
        self.view().marks_of(qualified_name).is_body_scoped
            && self
                .view()
                .variants(natural_qn(qualified_name))
                .iter()
                .all(|(_, marks)| marks.is_body_scoped)
    }

    /// `_only_object_members`: whether every definition of the name is an
    /// object literal's value, which no bare name reaches.
    fn is_only_member(&self, qualified_name: &str) -> bool {
        self.view().marks_of(qualified_name).is_object_member
            && self
                .view()
                .variants(natural_qn(qualified_name))
                .iter()
                .all(|(_, marks)| marks.is_object_member)
    }

    /// `_resolve_js_prototype_sibling`: `this.m()` in a function assigned to
    /// a prototype calls another member of it.
    fn prototype_sibling(&self, site: Site<'_, 't>) -> Option<String> {
        let member = site
            .name
            .strip_prefix(THIS_PREFIX)
            .filter(|member| !member.is_empty() && !member.contains(DOT))?;
        let (mut parent, _) = site.caller?.rsplit_once(DOT)?;
        let is_function = |name: &str| self.view().label(name) == Some(Label::Function);
        let in_arrow = site
            .point
            .filter(|_| is_function(parent))
            .is_some_and(|point| self.typer.in_literal_arrow(point));
        if in_arrow {
            // The arrow reads `this` from around the literal.
            parent = holder_of(parent);
        }
        self.registered(member_of(parent, member)).or_else(|| {
            is_function(parent)
                .then(|| self.inherited_prototype_member(parent, member))
                .flatten()
        })
    }

    /// `_js_inherited_prototype_member`.
    fn inherited_prototype_member(&self, constructor: &str, member: &str) -> Option<String> {
        let above = |name: &str| self.view().parents(name).iter().map(String::as_str);
        let mut waiting: VecDeque<&str> = above(constructor).collect();
        let mut seen = HashSet::from([constructor.to_owned()]);
        while let Some(base) = waiting.pop_front() {
            let base = self.typer.reexported(base, false)?;
            if !seen.insert(base.clone()) {
                continue;
            }
            if self.view().label(&base) == Some(Label::Class) {
                return self.typer.instance_member(&base, member);
            }
            let found = self
                .registered(member_of(&base, member))
                .filter(|_| self.typer.is_prototype_member(&base, member));
            if found.is_some() {
                return found;
            }
            waiting.extend(above(&base));
        }
        None
    }

    /// `_resolve_js_object_member`: the member of the object literal the
    /// receiver is bound to: a local's, the module's or an import's.
    fn object_member(&self, site: Site<'_, 't>) -> Option<String> {
        if site.is_tag || self.view().object_bindings().is_empty() {
            return None;
        }
        let (receiver, key) = site
            .name
            .rsplit_once(DOT)
            .filter(|(receiver, _)| !receiver.is_empty())?;
        let (head, rest) = head_and_rest(receiver);
        if site.types.contains_key(head) {
            return None;
        }
        let introduced = match (site.caller, site.node) {
            (Some(_), Some(node)) => self.introductions.of(node, head),
            _ => Vec::new(),
        };
        // The innermost, the first of those that start at one place.
        let visible = introduced
            .iter()
            .filter(|found| site.point.is_none_or(|point| found.covers(point)))
            .rev()
            .max_by_key(|found| found.start);
        let found = match visible {
            None => self.module_object_member(head, rest, key),
            Some(local) if rest.is_none() && decides(local, &introduced) => {
                self.local_object_member(site.caller?, head, key)
            }
            Some(_) => None,
        }?;
        self.bound.replace(Some(found.clone()));
        Some(found)
    }

    /// `_js_local_object_member`: the nearest function around the caller
    /// that binds the name to a literal decides.
    fn local_object_member(&self, caller: &str, head: &str, key: &str) -> Option<String> {
        let mut scope = caller;
        while !scope.is_empty() && scope != self.module_qn() {
            let binding = member_of(scope, head);
            if self.view().object_bindings().has(&binding) {
                return self.bound_member(&binding, key);
            }
            scope = holder_of(scope);
        }
        None
    }

    /// `_js_module_object_member`.
    fn module_object_member(&self, head: &str, rest: Option<&str>, key: &str) -> Option<String> {
        let (view, module_qn) = (self.view(), self.module_qn());
        let imported = self.imported(head);
        let base = imported
            .filter(|target| !target.is_empty())
            .cloned()
            .unwrap_or_else(|| member_of(module_qn, head));
        let binding = match rest {
            Some(rest) => member_of(&base, rest),
            None => base,
        };
        if imported.is_none() {
            return self.bound_member(&binding, key);
        }
        let is_member = view.is_member_import(module_qn, head)
            || (rest.is_some() && view.binds_whole_module(module_qn, head));
        let followed = self.typer.followed(&binding, is_member, false)?;
        self.bound_member(&followed, key)
    }

    /// `_object_member_result`.
    fn bound_member(&self, binding: &str, key: &str) -> Option<String> {
        let member = self.view().object_bindings().member(binding, key)?;
        self.registered(member.to_owned())
    }

    /// `_resolve_local_name_or_self_method`: whether the name, or the import
    /// it is read off, is hidden by a parameter or a local of the caller.
    fn hidden_by_local(&self, site: Site<'_, 't>) -> bool {
        let (head, rest) = head_and_rest(site.name);
        let is_typed = site.types.contains_key(head);
        let is_parameter = match (site.caller, site.node) {
            (Some(_), Some(node)) => self.introductions.is_parameter(node, head),
            _ => false,
        };
        let imported = self.imported(head);
        if rest.is_none() {
            return is_parameter;
        }
        if is_typed {
            return false;
        }
        if is_parameter && imported.is_some() {
            self.guess(Verdict::Guess);
            return true;
        }
        !site.is_tag
            && imported.is_some_and(|target| is_default_import(target))
            && self.is_shadowed(head, site.point)
    }

    /// `_js_receiver_is_shadowed`.
    fn is_shadowed(&self, name: &str, point: Option<usize>) -> bool {
        point.is_some_and(|point| self.introductions.is_shadowed_at(point, name))
    }

    /// `_resolve_structural_call`.
    fn by_shape(&self, site: Site<'_, 't>) -> Decided {
        let name = site.name;
        if INVOKED.iter().any(|prefix| name.starts_with(prefix)) {
            let invoked = self.registered(member_of(self.module_qn(), name));
            if invoked.is_some() {
                return Some(invoked);
            }
        }
        if is_chain(name) {
            return Some(self.chained(site));
        }
        let is_super = name
            .strip_prefix(SUPER)
            .is_some_and(|rest| rest.is_empty() || rest.starts_with(DOT) || rest.starts_with("()"));
        is_super.then(|| self.on_super(site))
    }

    /// `_resolve_super_call`.
    fn on_super(&self, site: Site<'_, 't>) -> Option<String> {
        let member = if site.name == SUPER {
            CONSTRUCTOR
        } else {
            head_and_rest(site.name).1?
        };
        self.typer.inherited_member(site.class_context?, member)
    }

    /// `_try_resolve_via_imports`: what the file's imports make of the name.
    fn via_imports(&self, site: Site<'_, 't>) -> Option<String> {
        let name = site.name;
        if !self.view().imports_any(self.module_qn()) && site.types.is_empty() {
            return None;
        }
        let direct = match self.followed_import(site) {
            Some(followed) => self.imported_definition(&followed),
            None => self
                .imported(name)
                .and_then(|target| self.imported_definition(target)),
        };
        direct
            .or_else(|| {
                let followed = self.followed_member(site)?;
                self.imported_definition(&followed)
            })
            .or_else(|| self.qualified(site))
            .or_else(|| self.via_wildcard(name))
    }

    /// `_followed_js_reexport`: where the module an imported name is taken
    /// from gets it, when it passes it on.
    fn followed_import(&self, site: Site<'_, 't>) -> Option<String> {
        let name = site.name;
        let (view, module_qn) = (self.view(), self.module_qn());
        let target = self
            .imported(name)
            .filter(|_| !site.is_tag && !view.binds_whole_module(module_qn, name))?;
        let is_member = view.is_member_import(module_qn, name);
        self.typer
            .followed(target, is_member, false)
            .filter(|followed| followed != target && !followed.is_empty())
    }

    /// `_followed_js_namespace_member`: the same for `ns.member`.
    fn followed_member(&self, site: Site<'_, 't>) -> Option<String> {
        let (view, module_qn) = (self.view(), self.module_qn());
        let (head, member) = site.name.split_once(DOT)?;
        if site.is_tag || self.imported(site.name).is_some() || site.types.contains_key(head) {
            return None;
        }
        let target = member_of(self.imported(head)?, member);
        let is_member =
            view.is_member_import(module_qn, head) || view.binds_whole_module(module_qn, head);
        self.typer
            .followed(&target, is_member, false)
            .filter(|followed| *followed != target && !followed.is_empty())
    }

    /// `_try_resolve_direct_import`: the definition an import's target is, a
    /// module's whole export and its default included.
    fn imported_definition(&self, target: &str) -> Option<String> {
        let view = self.view();
        if view.is_registered(target) {
            return Some(target.to_owned());
        }
        self.typer.whole_export(target).or_else(|| {
            let module_qn = target.strip_suffix(DEFAULT_SUFFIX)?;
            let declaring = view.js_ts_module(module_qn);
            let exported = view.default_export(declaring.as_deref().unwrap_or(module_qn))?;
            self.registered(exported.clone())
        })
    }

    /// `follow_js_default_import`: the definition a default import names.
    fn default_import(&self, target: &str, is_member: bool) -> Option<String> {
        if !is_default_import(target) || self.view().is_registered(target) {
            return Some(target.to_owned());
        }
        let followed = self.typer.followed(target, is_member, false)?;
        Some(
            self.registered(followed)
                .unwrap_or_else(|| target.to_owned()),
        )
    }

    /// `_try_resolve_wildcard_imports`.
    fn via_wildcard(&self, name: &str) -> Option<String> {
        let found = self
            .view()
            .stars(self.module_qn())
            .iter()
            .find_map(|target| {
                let member = (!target.contains(PATH))
                    .then(|| self.registered(member_of(target, name)))
                    .flatten();
                member.or_else(|| self.registered(format!("{target}{PATH}{name}")))
            })?;
        self.guess(Verdict::WildcardImport);
        Some(found)
    }

    /// `_try_resolve_qualified_call`: a name in parts, by what its first one
    /// is.
    fn qualified(&self, site: Site<'_, 't>) -> Option<String> {
        let name = site.name;
        let separator = [PATH, ":", "."]
            .into_iter()
            .find(|separator| name.contains(separator))?;
        let parts: Vec<&str> = name.split(separator).collect();
        if let [object, member] = parts[..] {
            let found = self.two_parts(object, member, separator, site);
            if found.is_some() {
                return found;
            }
        }
        if parts.len() > 2 && parts[0] == SELF {
            // An attribute of the caller's object, to Python; no variable of
            // JS/TS has a dotted name.
            return None;
        }
        self.many_parts(&parts, site)
    }

    /// `_resolve_multi_part_call`.
    fn many_parts(&self, parts: &[&str], site: Site<'_, 't>) -> Option<String> {
        let (first, rest) = parts.split_first()?;
        let member = rest.join(".");
        if let Some(target) = self.imported(first) {
            let found = self
                .registered(member_of(target, &member))
                .or_else(|| self.by_import_tail(target, parts));
            if found.is_some() {
                return found;
            }
        }
        let class = self.typer.type_named(site.types.get(*first)?)?;
        if parts.len() == 2 && !site.is_tag {
            // The class's registered member may be its static one alone.
            return self.typer.instance_member(&class, &member);
        }
        self.typer.member(&class, &member)
    }

    /// `_import_tail_qualified`: the parts may spell the imported module's
    /// own name again.
    fn by_import_tail(&self, target: &str, parts: &[&str]) -> Option<String> {
        (2..parts.len()).rev().find_map(|cut| {
            let tail = parts[..cut].join(".");
            let is_tail = target == tail || target.ends_with(&member_of("", &tail));
            is_tail
                .then(|| self.registered(member_of(target, &parts[cut..].join("."))))
                .flatten()
        })
    }

    /// `_resolve_two_part_call`.
    fn two_parts(
        &self,
        object: &str,
        member: &str,
        separator: &str,
        site: Site<'_, 't>,
    ) -> Option<String> {
        let found = site
            .types
            .get(object)
            .and_then(|written| self.typed_member(written, member, separator, site.is_tag))
            .or_else(|| self.imported_member(object, member, separator, site))
            .or_else(|| {
                let class = (separator == PATH)
                    .then(|| self.view().definition_named(object, self.module_qn()))
                    .flatten()?;
                self.typer.member(&class, member)
            });
        if found.is_some() {
            return found;
        }
        if separator == "." && !site.is_tag && !MODULE_RECEIVERS.contains(&object) {
            return None;
        }
        let own = self.registered(member_of(self.module_qn(), member))?;
        self.guess(Verdict::ModuleMember);
        Some(own)
    }

    /// `_try_resolve_via_local_type`: the member of the class a variable is
    /// typed as, or the language's own type's.
    fn typed_member(
        &self,
        written: &str,
        member: &str,
        separator: &str,
        is_tag: bool,
    ) -> Option<String> {
        self.typer
            .type_named(written)
            .and_then(|class| self.class_member(&class, member, separator, is_tag))
            .or_else(|| {
                BUILTIN_TYPES
                    .contains(&written)
                    .then(|| format!("builtin.{written}.prototype.{member}"))
            })
    }

    /// `_try_method_on_class`: an instance has no static member.
    fn class_member(
        &self,
        class: &str,
        member: &str,
        separator: &str,
        is_tag: bool,
    ) -> Option<String> {
        let own = self.registered(format!("{class}{separator}{member}"));
        let (found, owner) = match own {
            Some(own) => (own, class.to_owned()),
            None => {
                let inherited = self.typer.inherited_member(class, member)?;
                let owner = holder_of(&inherited).to_owned();
                (inherited, owner)
            }
        };
        if !is_tag && self.typer.needs_instance_lookup(&owner, member) {
            return self.typer.instance_member(class, member);
        }
        Some(found)
    }

    /// `_try_resolve_via_import`: a member of what the object is imported
    /// as.
    fn imported_member(
        &self,
        object: &str,
        member: &str,
        separator: &str,
        site: Site<'_, 't>,
    ) -> Option<String> {
        let target = self.imported(object)?;
        let is_member = self.view().is_member_import(self.module_qn(), object);
        if !site.is_tag && is_default_import(target) && !self.is_shadowed(object, site.point) {
            let exported = self.default_import(target, is_member)?;
            if self.view().label(&exported) == Some(Label::Class) {
                let found = self.typer.static_member_target(&exported, member);
                if found.is_some() {
                    return found;
                }
            }
        }
        let within = member_of(target, object);
        let holds = !target.contains(PATH)
            && self
                .view()
                .is_registered(&format!("{within}{separator}{member}"));
        let owner = if holds { &within } else { target };
        let own = if separator == ":" {
            format!("{owner}{separator}{member}")
        } else {
            member_of(owner, member)
        };
        self.registered(own)
            .or_else(|| {
                (!site.is_tag)
                    .then(|| self.namespace_member(target, member, is_member))
                    .flatten()
            })
            .or_else(|| self.package_member(owner, member))
    }

    /// `_try_resolve_js_namespace_member`: what a module, or a namespace it
    /// passes on, exports as the member.
    pub(super) fn namespace_member(
        &self,
        target: &str,
        member: &str,
        is_member: bool,
    ) -> Option<String> {
        let is_member = is_member || self.view().js_ts_module(target).is_some();
        let followed = self
            .typer
            .followed(&member_of(target, member), is_member, false)?;
        self.registered(followed)
    }

    /// `_try_resolve_package_member`: a definition of a module right under
    /// the package.
    fn package_member(&self, package: &str, member: &str) -> Option<String> {
        let project = self.view().project_name();
        if package != project && !package.starts_with(&member_of(project, "")) {
            return None;
        }
        let within = member_of(package, "");
        let dots = |name: &str| name.matches(DOT).count();
        let depth = dots(package) + 2;
        let candidates: Vec<&String> = self
            .view()
            .index
            .registry
            .named(member)
            .filter(|name| {
                name.starts_with(&within) && dots(name) == depth && last_part(name) == member
            })
            .collect();
        let first = (*candidates.iter().min()?).clone();
        if candidates.len() > 1 {
            self.guess(Verdict::Name {
                target: first.clone(),
                candidates: candidates.len(),
            });
        }
        Some(first)
    }

    /// `_try_resolve_same_module`.
    fn in_module(&self, name: &str) -> Option<String> {
        self.registered(member_of(self.module_qn(), name))
            .filter(|own| !self.is_hidden_in_body(own) && !self.is_only_member(own))
    }

    /// `_resolve_self_sibling_method`: `self.m()` of a mixin may be another
    /// mixin's, which the classes that join them settle.
    fn sibling_member(&self, name: &str, class: &str) -> Option<String> {
        let member = name
            .split_once(DOT)
            .filter(|(head, member)| *head == SELF && !member.contains(DOT))?
            .1;
        let mut candidates: HashSet<String> = HashSet::new();
        for subclass in self.typer.classes_below(class)? {
            self.lineage_members(subclass, member, &mut candidates)?;
        }
        let concrete: Vec<&String> = candidates
            .iter()
            .filter(|name| !self.view().marks_of(name).is_abstract)
            .collect();
        match (concrete.as_slice(), candidates.len()) {
            ([only], _) => Some((*only).clone()),
            ([], 1) => candidates.into_iter().next(),
            _ => None,
        }
    }

    /// `_mro_method_qns`: every member of the name a class or one above it
    /// holds; None when a lookup gave up.
    fn lineage_members(
        &self,
        class: &str,
        member: &str,
        candidates: &mut HashSet<String>,
    ) -> Option<()> {
        let mut seen = HashSet::new();
        let mut waiting: VecDeque<&str> = VecDeque::from([class]);
        while let Some(current) = waiting.pop_front() {
            let current = self.typer.reexported(current, false)?;
            if !seen.insert(current.clone()) {
                continue;
            }
            candidates.extend(self.registered(member_of(&current, member)));
            waiting.extend(self.view().parents(&current).iter().map(String::as_str));
        }
        Some(())
    }

    /// `_resolve_external_target`: whether the name, or what the call is
    /// made on, is another package's, so that no definition of the project
    /// is what it calls.
    fn is_external(&self, site: Site<'_, 't>) -> bool {
        let (head, rest) = head_and_rest(site.name);
        let is_name = rest.is_none()
            && self.typer.names_external(site.name)
            && !(site.is_tag && self.is_undotted_import(site.name));
        is_name
            || self
                .followed_import(site)
                .is_some_and(|followed| !has_aliased_scheme(&followed))
            || (rest.is_some() && self.is_path_import(head))
            || self.is_typed_external(head, rest, site.types)
    }

    /// A package itself, `import Lib from 'lib'`, which only a language that
    /// rewrites its relative imports knows to be another's.
    fn is_undotted_import(&self, name: &str) -> bool {
        self.imported(name)
            .is_some_and(|target| !target.contains(DOT))
    }

    /// `_is_external_path_import`: a path left as it is written names no
    /// file of the project.
    fn is_path_import(&self, head: &str) -> bool {
        self.imported(head)
            .is_some_and(|target| target.contains(SLASH))
            && !self.view().is_bare_import(self.module_qn(), head)
    }

    /// `_receiver_type_is_external`: a variable of a class the project does
    /// not define.
    fn is_typed_external(&self, head: &str, rest: Option<&str>, types: &Types) -> bool {
        let written = types
            .get(head)
            .filter(|_| rest.is_some_and(|member| !member.contains(DOT)));
        let Some(written) = written else {
            return false;
        };
        let Some(class) = self.typer.type_named(written) else {
            return true;
        };
        let project = project_of(self.module_qn());
        project_of(&class) != project
            && !self.view().is_registered(&class)
            && !self.view().is_registered(&member_of(project, &class))
    }

    /// `_resolve_js_member_call_unique`: the one member of the name among
    /// the file's own classes and those it imports, on a receiver of no
    /// known type. `in_view` is a class the receiver is declared as where the
    /// call stands, in view there as an imported one is.
    pub(super) fn only_member(&self, name: &str, in_view: Option<&str>) -> Option<String> {
        let imported = self.imported_names()?;
        let member = last_part(name);
        let view = self.view();
        let own = member_of(self.module_qn(), "");
        let above = in_view.map(|class| view.lineage(class)).unwrap_or_default();
        let visible: Vec<&String> = view
            .index
            .registry
            .named(member)
            .filter(|found| {
                let parent = container_of(found);
                last_part(found) == member
                    && view.is_registered(parent)
                    && (!view.is_signature(found) || above.contains(&parent))
                    && (found.starts_with(&own)
                        || is_within(parent, |name| {
                            imported.contains(name) || in_view == Some(name)
                        }))
            })
            .collect();
        let bodied: Vec<&String> = visible
            .iter()
            .copied()
            .filter(|found| !view.is_bodiless(found))
            .collect();
        let choice = if bodied.is_empty() { &visible } else { &bodied };
        match choice.as_slice() {
            [only] => Some((*only).clone()),
            _ => None,
        }
    }

    /// What the file imports, by the target and by the definition a default
    /// import names.
    fn imported_names(&self) -> Option<&HashSet<String>> {
        let names = self.imported.get_or_init(|| {
            let (view, module_qn) = (self.view(), self.module_qn());
            let mut names = HashSet::new();
            for (local, target) in view.import_map(module_qn) {
                let is_member = view.is_member_import(module_qn, local);
                names.extend(self.default_import(target, is_member));
                names.insert(target.clone());
            }
            (!self.typer.is_giving_up()).then_some(names)
        });
        self.typer.noted(names.as_ref())
    }

    /// `_try_resolve_via_trie`: the nearest definition of an imported bare
    /// name whose target the project does not hold, by the name alone.
    fn best_named(&self, site: Site<'_, 't>) -> Option<String> {
        let searched = searched_name(site.name);
        let is_bare = searched == site.name;
        if is_bare && self.imported(site.name).is_none() {
            return None;
        }
        let view = self.view();
        let registry = &view.index.registry;
        let reachable: Vec<&String> = registry
            .named(searched)
            .filter(|found| registry.label(found).is_some() && !view.is_signature(found))
            .collect();
        let is_scoped = |found: &&String| {
            matches!(
                view.label(holder_of(found)),
                Some(Label::Function | Label::Method)
            )
        };
        let has_unscoped = !reachable.iter().all(is_scoped);
        let no_method = is_bare || (site.receiver == Receiver::None && !site.name.contains(OPEN));
        let matches: Vec<&String> = reachable
            .into_iter()
            .filter(|found| !(has_unscoped && is_scoped(found)))
            .filter(|found| {
                !is_bare || !(self.is_only_member(found) || self.is_hidden_in_body(found))
            })
            .filter(|found| {
                !no_method || (view.label(found) != Some(Label::Method) && !found.contains(COLON))
            })
            .collect();
        let best = matches.iter().min_by_key(|found| {
            let is_abstract = view.marks_of(found).is_abstract;
            (is_abstract, self.distance(found), **found)
        })?;
        self.guess(Verdict::Name {
            target: (*best).clone(),
            candidates: matches.len(),
        });
        Some((*best).clone())
    }

    /// `_import_distance_fast`: how far a definition is from the file's
    /// module, by the packages between.
    fn distance(&self, candidate: &str) -> usize {
        let caller = self.module_qn();
        let segments = |name: &str| name.split(DOT).count();
        let common = caller
            .split(DOT)
            .zip(candidate.split(DOT))
            .take_while(|(own, other)| own == other)
            .count();
        let package = holder_of(caller);
        let is_beside = !package.is_empty() && candidate.starts_with(&member_of(package, ""));
        // One more than Python's, which goes below zero for a neighbour.
        1 + segments(caller).max(segments(candidate)) - common - usize::from(is_beside)
    }
}

/// Whether the literal a local is bound to is the one its name means there:
/// the function binds it no second one, and none nested in it does.
fn decides(local: &Introduction, introduced: &[Introduction]) -> bool {
    let literals = || introduced.iter().filter(|found| found.is_literal);
    local.is_literal
        && literals()
            .filter(|found| found.owner == local.owner)
            .count()
            <= 1
        && !literals().any(|found| found.owner > local.owner)
}

/// Whether the holder is one of the names, or under one.
fn is_within(holder: &str, is_name: impl Fn(&str) -> bool) -> bool {
    let mut current = Some(holder);
    while let Some(here) = current {
        if is_name(here) {
            return true;
        }
        current = here.rfind(DOT).map(|at| &here[..at]);
    }
    false
}
