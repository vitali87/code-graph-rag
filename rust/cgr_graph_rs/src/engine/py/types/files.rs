//! The Python files the type inference reads: each parsed once more, its tree
//! kept only as long as something reads it, with what is asked of a whole
//! file worked out once.

use std::cell::{OnceCell, RefCell};
use std::collections::HashMap;
use std::ops::Range;
use std::path::Path;
use std::rc::Rc;
use std::sync::{Arc, OnceLock};

use tree_sitter::{Node, Tree};

use super::arena::Arena;
use super::definitions::{nodes_by_name, Definitions, NodesByName};
use super::scopes::COMPREHENSIONS;
use super::syntax_node::Syn;
use super::walks::single_module_bindings;
use crate::engine::checkout_read::read_checkout_head;
use crate::engine::held_trees::HeldTrees;
use crate::engine::js_ts::ancestry::Ancestry;
use crate::engine::md5_bytes;
use crate::engine::py::linked::Linked;
use crate::engine::py::syntax as py;
use crate::engine::py::{grammar_source, kind_of, python_parser, Claim, Interpreter};
use crate::engine::read::{joined, Sources};
use crate::trees::scopes::ScopeFacts;
use crate::trees::Preorder;

/// What the grammar read of a file, and its tree, with the tables that one
/// walk of the whole tree fills. Each is filled once, for every file whose
/// calls turn on this one: a file of django's is opened for thirteen others.
pub struct Source {
    pub bytes: Vec<u8>,
    tree: Tree,
    ancestry: OnceLock<Ancestry<'static>>,
    classes: OnceLock<NodesByName<'static>>,
    functions: OnceLock<NodesByName<'static>>,
    /// Where each lambda and comprehension starts, in source order.
    inner_scopes: OnceLock<Vec<usize>>,
}

impl Source {
    fn new(bytes: Vec<u8>, tree: Tree) -> Self {
        Source {
            bytes,
            tree,
            ancestry: OnceLock::new(),
            classes: OnceLock::new(),
            functions: OnceLock::new(),
            inner_scopes: OnceLock::new(),
        }
    }

    pub fn root(&self) -> Node<'_> {
        self.tree.root_node()
    }

    /// The root for the tables, which cannot name the borrow of the tree they
    /// are kept beside. What leaves one is borrowed from `self` again.
    fn own_root(&self) -> Node<'static> {
        // SAFETY: a node points into its tree, which `self` holds, unchanged,
        // for as long as it holds the tables, and no table is handed out but
        // as borrowed from `self`.
        unsafe { Node::from_raw(self.root().into_raw()) }
    }

    fn ancestry(&self) -> &Ancestry<'_> {
        self.ancestry.get_or_init(|| Ancestry::of(self.own_root()))
    }

    /// Every class of the file by its name.
    pub(super) fn classes(&self) -> &NodesByName<'_> {
        let root = || self.own_root();
        self.classes
            .get_or_init(|| nodes_by_name(root(), &self.bytes, py::CLASS_DEFINITION))
    }

    /// Every function of the file by its name, the methods among them.
    pub(super) fn functions(&self) -> &NodesByName<'_> {
        let root = || self.own_root();
        self.functions
            .get_or_init(|| nodes_by_name(root(), &self.bytes, py::FUNCTION_DEFINITION))
    }

    /// Whether a lambda or a comprehension starts in `bytes`.
    pub(super) fn has_inner_scope(&self, bytes: Range<usize>) -> bool {
        let starts = self.inner_scopes.get_or_init(|| {
            let nodes = Preorder::new(self.root());
            let scopes = nodes.filter(|node| {
                let kind = kind_of(*node);
                kind == py::LAMBDA || COMPREHENSIONS.contains(&kind)
            });
            scopes.map(|scope| scope.start_byte()).collect()
        });
        let first = starts.partition_point(|start| *start < bytes.start);
        starts.get(first).is_some_and(|start| *start < bytes.end)
    }
}

/// The files of a run read again for its calls, under `root`, or from the
/// bytes the run read itself (`Sources`).
pub struct Store<'a> {
    root: &'a Path,
    sources: &'a Sources,
    /// The md5 of what the index was read from, by each file's path.
    digests: &'a HashMap<String, String>,
    interpreter: &'a dyn Interpreter,
    kept: HeldTrees<Source>,
}

impl<'a> Store<'a> {
    pub fn new(linked: &'a Linked, interpreter: &'a dyn Interpreter) -> Self {
        Store {
            root: &linked.root,
            sources: &linked.sources,
            digests: &linked.digests,
            interpreter,
            kept: HeldTrees::default(),
        }
    }

    /// The file `claim` names, read and parsed now or a little earlier; None
    /// when it cannot be read, its parse does not finish, or it was changed
    /// since the index was made of it.
    pub fn read(&self, claim: &Claim) -> Option<Arc<Source>> {
        self.kept.get(&claim.path, || {
            let read = match self.sources.get(&claim.path) {
                Some(held) => held.as_ref().as_ref().to_vec(),
                None => self.unchanged(&claim.path)?,
            };
            let bytes = grammar_source(claim, &read, self.interpreter)?.into_owned();
            let tree = python_parser()?.parse(&bytes, None)?;
            let size = bytes.len();
            Some((Source::new(bytes, tree), size))
        })
    }

    /// The bytes of the file at `path` on the disk, if the index was made of
    /// the same ones.
    fn unchanged(&self, path: &str) -> Option<Vec<u8>> {
        let read = read_checkout_head(self.root, &joined(self.root, path), true, usize::MAX)?;
        let known = self.digests.get(path)?;
        (*known == md5_bytes(&read)).then_some(read)
    }
}

/// One parsed Python file, with the tables its readers ask of it.
pub struct File<'f> {
    pub source: &'f [u8],
    pub path: String,
    pub(super) held: &'f Source,
    pub(super) definitions: OnceCell<Definitions<'f>>,
    pub(super) scopes: RefCell<HashMap<usize, Rc<ScopeFacts>>>,
    bindings: OnceCell<HashMap<String, Syn<'f>>>,
    /// What `receiver` says of each function asked about.
    pub(super) receivers: RefCell<HashMap<usize, Option<&'static str>>>,
}

impl<'f> File<'f> {
    pub fn new(source: &'f Source, path: &str) -> Self {
        File {
            source: &source.bytes,
            path: path.to_owned(),
            held: source,
            definitions: OnceCell::new(),
            scopes: RefCell::default(),
            bindings: OnceCell::new(),
            receivers: RefCell::default(),
        }
    }

    pub fn root(&'f self) -> Syn<'f> {
        self.at(self.held.root())
    }

    /// `_module_bindings`: what alone binds each name of the module.
    pub fn bindings(&'f self) -> &'f HashMap<String, Syn<'f>> {
        self.bindings
            .get_or_init(|| single_module_bindings(self.root()))
    }

    /// `node` of this file.
    pub fn at(&'f self, node: Node<'f>) -> Syn<'f> {
        Syn { node, file: self }
    }

    pub fn parent(&self, node: Node<'f>) -> Option<Node<'f>> {
        self.held.ancestry().parent(node)
    }
}

/// The files open while one file's calls are read.
pub struct Files<'f> {
    store: &'f Store<'f>,
    sources: &'f Arena<Arc<Source>>,
    files: &'f Arena<File<'f>>,
    opened: RefCell<HashMap<String, Option<&'f File<'f>>>>,
}

impl<'f> Files<'f> {
    pub fn new(
        store: &'f Store<'f>,
        sources: &'f Arena<Arc<Source>>,
        files: &'f Arena<File<'f>>,
    ) -> Self {
        Files {
            store,
            sources,
            files,
            opened: RefCell::default(),
        }
    }

    /// `ast_cache.load`: the file `claim` names, None when it cannot be read.
    pub fn open(&self, claim: &Claim) -> Option<&'f File<'f>> {
        if let Some(known) = self.opened.borrow().get(&claim.path) {
            return *known;
        }
        let file = self.store.read(claim).map(|source| {
            let source = self.sources.keep(source);
            self.files.keep(File::new(source, &claim.path))
        });
        self.opened.borrow_mut().insert(claim.path.clone(), file);
        file
    }

    /// `text` as a file of its own, which has no path; None when its parse
    /// does not finish.
    pub fn parsed(&self, text: &str) -> Option<&'f File<'f>> {
        let bytes = text.as_bytes().to_vec();
        let tree = python_parser()?.parse(&bytes, None)?;
        let source = self.sources.keep(Arc::new(Source::new(bytes, tree)));
        Some(self.files.keep(File::new(source, "")))
    }
}
