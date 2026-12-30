//! The files the call pass reads: each parsed once more, its tree kept only
//! as long as something reads it, with what the type inference asks of a
//! whole file worked out once.
//!
//! A call can turn on another file's body: `const w = Shop.make()` takes the
//! type `Shop.make` returns, read in the file that declares `Shop`. `Store`
//! holds the trees the workers of a run read last, up to a bound of source
//! bytes, as Python bounds its AST cache (issue #2926), and `Files` what one
//! file's reading has opened of them.

use std::cell::{OnceCell, RefCell};
use std::collections::{HashMap, HashSet, VecDeque};
use std::path::Path;
use std::rc::Rc;
use std::sync::{Arc, Mutex, PoisonError};

use tree_sitter::{Node, Tree};

use super::closures::{Layers, OwnScopes};
use super::dynamic::{is_import, Rewrites};
use super::intros::OwnNames;
use super::nodes::{self, HOISTED};
use super::scopes::{self, BindingIndex};
use crate::engine::go::extract::named_children;
use crate::engine::js_ts::ancestry::Ancestry;
use crate::engine::js_ts::docs::{definition_docstring, SiblingIndex};
use crate::engine::js_ts::extract::kind_in;
use crate::engine::js_ts::syntax as sx;
use crate::engine::js_ts::{read_source, Grammar, Parsers, Sources};

/// How many bytes of source the trees a run keeps for later may hold. A tree
/// takes some twenty times its source, so that these take 200 MB at most;
/// four times as many made no run faster (React, Superset).
const KEPT_BYTES: usize = 8 << 20;

/// A file's bytes, as its grammar reads them, their md5 and their tree.
pub struct Source {
    pub bytes: Vec<u8>,
    pub digest: String,
    pub tree: Tree,
}

/// The trees read last, newest at the back, and the bytes they hold.
#[derive(Default)]
struct Kept {
    sources: VecDeque<(String, Arc<Source>)>,
    bytes: usize,
}

/// The files of a run read again for its calls, under `root`, or from the
/// bytes the run read itself (`Sources`).
pub struct Store<'a> {
    root: &'a Path,
    sources: &'a Sources,
    kept: Mutex<Kept>,
}

impl<'a> Store<'a> {
    pub fn new(root: &'a Path, sources: &'a Sources) -> Store<'a> {
        Store {
            root,
            sources,
            kept: Mutex::default(),
        }
    }

    /// The file at `path` from the root, read and parsed now or a little
    /// earlier; None when it cannot be read or its parse does not finish.
    pub fn read(&self, path: &str, grammar: Grammar) -> Option<Arc<Source>> {
        if let Some(found) = self.taken(path) {
            return Some(found);
        }
        let (bytes, digest) = read_source(self.root, path, self.sources)?;
        let tree = Parsers::default().of(grammar)?.parse(&bytes, None)?;
        let source = Arc::new(Source {
            bytes,
            digest,
            tree,
        });
        self.keep(path, &source);
        Some(source)
    }

    /// The kept tree of `path`, put back as the newest.
    fn taken(&self, path: &str) -> Option<Arc<Source>> {
        let mut kept = self.kept.lock().unwrap_or_else(PoisonError::into_inner);
        let at = kept.sources.iter().position(|(held, _)| held == path)?;
        let entry = kept.sources.remove(at)?;
        let source = Arc::clone(&entry.1);
        kept.sources.push_back(entry);
        Some(source)
    }

    fn keep(&self, path: &str, source: &Arc<Source>) {
        let mut kept = self.kept.lock().unwrap_or_else(PoisonError::into_inner);
        if kept.sources.iter().any(|(held, _)| held == path) {
            return;
        }
        kept.bytes += source.bytes.len();
        kept.sources
            .push_back((path.to_owned(), Arc::clone(source)));
        while kept.bytes > KEPT_BYTES && kept.sources.len() > 1 {
            if let Some((_, dropped)) = kept.sources.pop_front() {
                kept.bytes -= dropped.bytes.len();
            }
        }
    }
}

/// Values kept at one place each while they are borrowed, as they come.
pub struct Arena<T> {
    first: OnceCell<Box<Link<T>>>,
}

struct Link<T> {
    held: T,
    next: OnceCell<Box<Link<T>>>,
}

impl<T> Default for Arena<T> {
    fn default() -> Self {
        Arena {
            first: OnceCell::new(),
        }
    }
}

impl<T> Arena<T> {
    /// `value`, kept as long as the arena is.
    pub fn keep(&self, value: T) -> &T {
        let mut cell = &self.first;
        while let Some(link) = cell.get() {
            cell = &link.next;
        }
        &cell
            .get_or_init(|| {
                Box::new(Link {
                    held: value,
                    next: OnceCell::new(),
                })
            })
            .held
    }
}

impl<T> Drop for Arena<T> {
    /// One link after another: dropping the first would drop the rest from
    /// inside it, a stack frame each.
    fn drop(&mut self) {
        let mut next = self.first.take();
        while let Some(mut link) = next {
            next = link.next.take();
        }
    }
}

/// The declarations of a type (`cs.TS_TYPE_DECLARATION_NODES`).
const TYPE_DECLARATIONS: [&str; 5] = [
    sx::CLASS_DECLARATION,
    sx::ABSTRACT_CLASS_DECLARATION,
    sx::INTERFACE_DECLARATION,
    sx::TYPE_ALIAS_DECLARATION,
    sx::ENUM_DECLARATION,
];

/// The declarations of a block, by the name each binds.
type BlockMembers<'t> = HashMap<String, Vec<Node<'t>>>;

/// One parsed JS/TS file under its module's name, with the tables Python's
/// `JsTypeInferenceEngine` keeps of the file it reads.
pub struct File<'t> {
    pub source: &'t [u8],
    /// The md5 of the bytes read, before they were decoded.
    pub digest: &'t str,
    pub root: Node<'t>,
    pub path: String,
    pub module_qn: String,
    pub grammar: Grammar,
    ancestry: Ancestry<'t>,
    strict: OnceCell<bool>,
    declared_types: OnceCell<HashSet<String>>,
    types_in: RefCell<HashMap<usize, HashSet<String>>>,
    functions: OnceCell<HashMap<String, Vec<Node<'t>>>>,
    module_blocks: OnceCell<BindingIndex>,
    bindings: RefCell<HashMap<usize, Rc<BindingIndex>>>,
    blocks: RefCell<HashMap<usize, Rc<BlockMembers<'t>>>>,
    pub(super) own_names: RefCell<HashMap<usize, Rc<HashSet<String>>>>,
    pub(super) assigned_names: RefCell<HashMap<usize, Rc<HashSet<String>>>>,
    pub(super) own_scopes: RefCell<HashMap<usize, Rc<OwnScopes>>>,
    pub(super) layers: RefCell<Layers>,
    pub(super) type_parameters: RefCell<HashMap<usize, Rc<HashSet<String>>>>,
    pub(super) introduced: RefCell<HashMap<usize, Rc<OwnNames<'t>>>>,
    named_values: OnceCell<HashMap<String, Node<'t>>>,
    writes: OnceCell<HashMap<String, Vec<Node<'t>>>>,
    imports_dynamically: OnceCell<bool>,
    pub(super) rewrites: RefCell<HashMap<(usize, String), Rc<Rewrites<'t>>>>,
    siblings: SiblingIndex<'t>,
    docs: RefCell<HashMap<usize, Option<Rc<str>>>>,
}

impl<'t> File<'t> {
    /// `source` as the file at `path`, whose steps out are read off a table
    /// when `whole`, for a file read function by function, else found one
    /// by one, for a file asked about one definition.
    pub fn new(
        source: &'t Source,
        path: &str,
        module_qn: &str,
        grammar: Grammar,
        whole: bool,
    ) -> File<'t> {
        let root = source.tree.root_node();
        File {
            source: &source.bytes,
            digest: &source.digest,
            root,
            path: path.to_owned(),
            module_qn: module_qn.to_owned(),
            grammar,
            ancestry: if whole {
                Ancestry::of(root)
            } else {
                Ancestry::unread()
            },
            strict: OnceCell::new(),
            declared_types: OnceCell::new(),
            types_in: RefCell::default(),
            functions: OnceCell::new(),
            module_blocks: OnceCell::new(),
            bindings: RefCell::default(),
            blocks: RefCell::default(),
            own_names: RefCell::default(),
            assigned_names: RefCell::default(),
            own_scopes: RefCell::default(),
            layers: RefCell::default(),
            type_parameters: RefCell::default(),
            introduced: RefCell::default(),
            named_values: OnceCell::new(),
            writes: OnceCell::new(),
            imports_dynamically: OnceCell::new(),
            rewrites: RefCell::default(),
            siblings: SiblingIndex::default(),
            docs: RefCell::default(),
        }
    }

    pub fn parent(&self, node: Node<'t>) -> Option<Node<'t>> {
        self.ancestry.parent(node)
    }

    pub fn ancestry(&self) -> &Ancestry<'t> {
        &self.ancestry
    }

    /// Whether the whole file is strict code (`_js_module_is_strict`, and
    /// TypeScript's grammars).
    pub fn is_strict(&self) -> bool {
        *self.strict.get_or_init(|| {
            self.grammar.is_typescript() || scopes::module_is_strict(self.root, self.source)
        })
    }

    /// `_declared_types`: the types, classes and interfaces the module
    /// declares itself, one of which may be its own `Array<T>`.
    pub fn declares_type(&self, name: &str) -> bool {
        self.declared_types
            .get_or_init(|| {
                named_children(self.root)
                    .into_iter()
                    .map(nodes::exported_declaration)
                    .filter(|statement| {
                        kind_in(
                            *statement,
                            &[
                                sx::TYPE_ALIAS_DECLARATION,
                                sx::CLASS_DECLARATION,
                                sx::INTERFACE_DECLARATION,
                            ],
                        )
                    })
                    .filter_map(|statement| {
                        nodes::field_name(statement, sx::FIELD_NAME, self.source)
                    })
                    .collect()
            })
            .contains(name)
    }

    /// Whether one of the statements right under a node, exported or not,
    /// declares a type of the name.
    pub fn declares_type_in(&self, scope: Node<'t>, name: &str) -> bool {
        if let Some(held) = self.types_in.borrow().get(&scope.id()) {
            return held.contains(name);
        }
        let held: HashSet<String> = named_children(scope)
            .into_iter()
            .map(nodes::exported_declaration)
            .filter(|statement| kind_in(*statement, &TYPE_DECLARATIONS))
            .filter_map(|statement| nodes::field_name(statement, sx::FIELD_NAME, self.source))
            .collect();
        let is_held = held.contains(name);
        self.types_in.borrow_mut().insert(scope.id(), held);
        is_held
    }

    /// `ts_type_alias`: the module's own `type name = ..`.
    pub fn type_alias(&self, name: &str) -> Option<Node<'t>> {
        named_children(self.root)
            .into_iter()
            .map(nodes::exported_declaration)
            .filter(|statement| statement.kind() == sx::TYPE_ALIAS_DECLARATION)
            .find(|alias| {
                nodes::field_text(*alias, sx::FIELD_NAME, self.source).as_deref() == Some(name)
            })
    }

    /// `_function_declarations`: every free function of the file of the
    /// name, in source order.
    pub fn functions_named(&self, name: &str) -> &[Node<'t>] {
        self.functions
            .get_or_init(|| {
                let mut found: HashMap<String, Vec<Node<'t>>> = HashMap::new();
                for node in nodes::preorder(self.root) {
                    if let Some((name, function)) = declared_function(node, self.source) {
                        found.entry(name).or_default().push(function);
                    }
                }
                found
            })
            .get(name)
            .map_or(&[], Vec::as_slice)
    }

    /// `_find_function_declaration`: the file's single free function of the
    /// name.
    pub fn function_named(&self, name: &str) -> Option<Node<'t>> {
        match self.functions_named(name) {
            [only] => Some(*only),
            _ => None,
        }
    }

    /// `_js_function_node_by_qn`: the function the file names so, the one
    /// Python's walk meets first of several: it takes the last child of a
    /// node before the others.
    pub fn first_function_named(&self, name: &str) -> Option<Node<'t>> {
        self.named_values
            .get_or_init(|| {
                let mut first = HashMap::new();
                for node in nodes::from_the_end(self.root) {
                    if let Some((name, function)) = named_function(node, self.source) {
                        first.entry(name).or_insert(function);
                    }
                }
                first
            })
            .get(name)
            .copied()
    }

    /// Whether anything in the file calls `import`.
    pub fn imports_dynamically(&self) -> bool {
        *self
            .imports_dynamically
            .get_or_init(|| nodes::preorder(self.root).any(is_import))
    }

    /// `js_ts_writes`: the targets the file writes the name through after
    /// its declaration.
    pub fn writes_of(&self, name: &str) -> &[Node<'t>] {
        self.writes
            .get_or_init(|| {
                let mut found: HashMap<String, Vec<Node<'t>>> = HashMap::new();
                for target in nodes::preorder(self.root).filter_map(written_target) {
                    for name in nodes::pattern_names(target, self.source) {
                        found.entry(name).or_default().push(target);
                    }
                }
                found
            })
            .get(name)
            .map_or(&[], Vec::as_slice)
    }

    /// `extract_definition_docstring`: the documentation above a
    /// declaration, read once.
    pub fn documentation(&self, declaration: Node<'t>) -> Option<Rc<str>> {
        if let Some(known) = self.docs.borrow().get(&declaration.id()) {
            return known.clone();
        }
        let found = definition_docstring(declaration, self.source, &self.siblings)
            .filter(|doc| !doc.is_empty())
            .map(Rc::from);
        self.docs
            .borrow_mut()
            .insert(declaration.id(), found.clone());
        found
    }

    /// `_js_binding_index`: what a callable's own declarations bind, and
    /// where.
    pub fn bindings_of(&self, callable: Node<'t>) -> Rc<BindingIndex> {
        if let Some(found) = self.bindings.borrow().get(&callable.id()) {
            return Rc::clone(found);
        }
        let strict = self.is_strict() || scopes::callable_is_strict(self, callable);
        let index = Rc::new(scopes::binding_index(self, callable, strict));
        self.bindings
            .borrow_mut()
            .insert(callable.id(), Rc::clone(&index));
        index
    }

    /// `_js_module_block_binding_index`: what the module's own blocks,
    /// loops, switches and catches bind, what holds in all of it left out.
    pub fn module_block_bindings(&self) -> &BindingIndex {
        self.module_blocks.get_or_init(|| {
            let whole = (self.root.start_byte(), self.root.end_byte());
            let mut index = scopes::binding_index(self, self.root, true);
            index.retain(|_, spans| {
                spans.retain(|span| (span.start, span.end) != whole);
                !spans.is_empty()
            });
            index
        })
    }

    /// The block's own declaration of `name`, the first of the wanted kinds
    /// (`_scope_member` with the binding wrappers).
    pub fn block_member(&self, block: Node<'t>, name: &str, wanted: &[&str]) -> Option<Node<'t>> {
        let held = self.blocks.borrow().get(&block.id()).map(Rc::clone);
        let members = held.unwrap_or_else(|| {
            let mut members: BlockMembers<'t> = HashMap::new();
            for (name, node) in nodes::block_bindings(block, self.source) {
                members.entry(name).or_default().push(node);
            }
            let members = Rc::new(members);
            self.blocks
                .borrow_mut()
                .insert(block.id(), Rc::clone(&members));
            members
        });
        members
            .get(name)?
            .iter()
            .find(|node| kind_in(**node, wanted))
            .copied()
    }
}

/// `_declared_function`: the name and callable a node declares as a free
/// function, by its own name or a declarator's.
fn declared_function<'t>(node: Node<'t>, source: &[u8]) -> Option<(String, Node<'t>)> {
    if kind_in(node, &HOISTED) {
        return Some((nodes::field_name(node, sx::FIELD_NAME, source)?, node));
    }
    if node.kind() != sx::VARIABLE_DECLARATOR {
        return None;
    }
    let value = node
        .child_by_field_name(sx::FIELD_VALUE)
        .filter(|value| kind_in(*value, &nodes::FUNCTION_VALUES))?;
    Some((nodes::field_name(node, sx::FIELD_NAME, source)?, value))
}

/// `_js_named_function`: the function a declaration or a declarator names, a
/// generator only as a value.
fn named_function<'t>(node: Node<'t>, source: &[u8]) -> Option<(String, Node<'t>)> {
    let function = match node.kind() {
        sx::FUNCTION_DECLARATION => node,
        sx::VARIABLE_DECLARATOR => node
            .child_by_field_name(sx::FIELD_VALUE)
            .filter(|value| kind_in(*value, &nodes::CALLABLES))?,
        _ => return None,
    };
    Some((nodes::field_name(node, sx::FIELD_NAME, source)?, function))
}

/// `_written_target`: what an assignment, an update or a loop over a
/// variable declared before it writes.
fn written_target(node: Node<'_>) -> Option<Node<'_>> {
    match node.kind() {
        sx::UPDATE_EXPRESSION => node.child_by_field_name(sx::FIELD_ARGUMENT),
        sx::ASSIGNMENT_EXPRESSION | sx::AUGMENTED_ASSIGNMENT_EXPRESSION => {
            node.child_by_field_name(sx::FIELD_LEFT)
        }
        sx::FOR_IN_STATEMENT if node.child_by_field_name(sx::FIELD_KIND).is_none() => {
            node.child_by_field_name(sx::FIELD_LEFT)
        }
        _ => None,
    }
}
