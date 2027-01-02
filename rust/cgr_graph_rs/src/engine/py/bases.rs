//! A Python class's bases: what it writes, and what each names
//! (`_extract_python_superclasses_with_sites`, `_resolve_python_base_head` and
//! `resolve_deferred_inherits` in `codebase_rag/parsers/class_ingest/`).
//!
//! Pass 2 names a base while it walks the files, by the registry as the walk
//! left it (`InFile::named`): where the first of its dotted names leads, the
//! rest as written. A name only a star import may bind waits, as the import's
//! source may not be read yet, and is named under the module for now.
//!
//! Stage 6 names each again against every file's definitions (`Stage`): a
//! registered type stays, a name the project declares under another path is
//! matched by its suffix, and one only named under the module is looked up as
//! written, through the module's star imports too. What leads to no type of
//! the project is the base by its written name, outside it.

use std::collections::{HashMap, HashSet};

use tree_sitter::Node;

use super::imports::Site;
use super::reexports::{Rules, Tables};
use super::syntax as py;
use crate::engine::base_search::{exposes, Others, Search};
use crate::engine::go::extract::{children, text};
use crate::engine::merge::registry::container_of;
use crate::engine::merge::Registry;

const DOT: char = '.';
/// What every star import's key starts with (`cs.GLOB_ALL`).
const STAR: char = '*';
/// A C++ or Rust path's separator (`cs.SEPARATOR_DOUBLE_COLON`), which a base
/// in a damaged file can hold.
const DOUBLE_COLON: &str = "::";
/// What a base can be (`_TYPE_KINDS`) of what Python registers.
const KINDS: [&str; 1] = ["Class"];

/// A base as its class writes it: a name or a dotted one, without its type
/// arguments.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Written {
    pub name: String,
    pub site: Site,
}

/// The bases `class` writes that are names, in order (`_python_base_node`).
pub fn written(class: Node<'_>, source: &[u8]) -> Vec<Written> {
    let Some(list) = class.child_by_field_name(py::FIELD_SUPERCLASSES) else {
        return Vec::new();
    };
    let is_name = |node: &Node<'_>| [py::IDENTIFIER, py::ATTRIBUTE].contains(&node.kind());
    let named = |child: Node<'_>| {
        // `class Ids(Base[int])` has the base `Base`.
        let generic = (child.kind() == py::SUBSCRIPT)
            .then(|| child.child_by_field_name(py::FIELD_VALUE))
            .flatten();
        let base = generic.unwrap_or(child);
        let (start, end) = (base.start_position(), base.end_position());
        (is_name(&base) && !base.byte_range().is_empty()).then(|| Written {
            name: text(base, source),
            site: (start.row + 1, start.column, end.row + 1, end.column),
        })
    };
    children(list).into_iter().filter_map(named).collect()
}

/// A class's base as pass 2 names it, and its place among the class's
/// (`DeferredInherit`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Deferred {
    pub child: String,
    pub index: usize,
    pub parent: String,
    pub site: Site,
}

/// What pass 2 names the bases of one file's classes by, besides the
/// registry.
pub struct InFile<'f> {
    module_qn: &'f str,
    imports: HashMap<&'f str, &'f str>,
    /// Whether a star import may bind a name of the module.
    starred: bool,
    others: Others,
}

impl<'f> InFile<'f> {
    /// The file of the module `module_qn`, which binds `mapping`; `is_module`
    /// says that it is one by its suffix, and so has star imports.
    pub fn new(module_qn: &'f str, mapping: &'f [(String, String)], is_module: bool) -> Self {
        InFile {
            module_qn,
            imports: mapping
                .iter()
                .map(|(name, target)| (name.as_str(), target.as_str()))
                .collect(),
            starred: is_module && mapping.iter().any(|(name, _)| name.starts_with(STAR)),
            others: Others::default(),
        }
    }

    /// The bases `written` of the class registered last, `child`, each under
    /// the name it has for now.
    pub fn named(&self, registry: &Registry, child: &str, written: Vec<Written>) -> Vec<Deferred> {
        let search = Search {
            registry,
            others: &self.others,
            walk_index: usize::MAX,
            kinds: Some(&KINDS),
        };
        let deferred = |(index, Written { name, site }): (usize, Written)| {
            let dot = name.find(DOT).unwrap_or(name.len());
            let (head, rest) = name.split_at(dot);
            Deferred {
                child: child.to_owned(),
                index,
                parent: format!("{}{rest}", self.head(&search, container_of(child), head)),
                site,
            }
        };
        written.into_iter().enumerate().map(deferred).collect()
    }

    /// `_resolve_python_base_head`: where the first name of a base leads, for
    /// a class named below `scope`.
    fn head(&self, search: &Search<'_>, scope: &str, name: &str) -> String {
        if scope != self.module_qn {
            // A class in another's body looks there first.
            let nested = format!("{scope}{DOT}{name}");
            if search.is_nameable_base(&nested) {
                return nested;
            }
        }
        if let Some(target) = self.imports.get(name) {
            return (*target).to_owned();
        }
        let found = if self.imports.is_empty() || self.starred {
            None
        } else {
            search.resolve(name, self.module_qn)
        };
        found.unwrap_or_else(|| format!("{}{DOT}{name}", self.module_qn))
    }
}

/// What a base names once every file is read.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Parent {
    pub name: String,
    /// Defined outside the project, and named as it is written.
    pub external: bool,
}

/// Where a class written by its name is looked for once every file is read
/// (`resolve_class_name`): every definition and what each module binds.
pub struct ClassSearch<'a> {
    pub search: Search<'a>,
    pub tables: &'a Tables,
    /// The names of the types another language's definitions hold.
    pub foreign_types: &'a HashSet<String>,
}

impl ClassSearch<'_> {
    /// `resolve_class_name`: the import map, the module and the packages
    /// around it, its star imports, then any definition of that name the
    /// search takes. With star imports only one of the module's own is: a name
    /// they do not bind is not another module's class (issue #4292).
    /// `registered` leaves out an import that leads to no definition.
    pub fn named(&self, name: &str, module_qn: &str, registered: bool) -> Option<String> {
        let target = self.tables.target(module_qn, name);
        let is_wanted = |target: &&str| !registered || self.search.registry.contains(target);
        if let Some(target) = target.filter(is_wanted) {
            return Some(target.to_owned());
        }
        if let Some(found) = self.search.around(name, module_qn) {
            return Some(found);
        }
        let stars = if name.contains(DOT) {
            Vec::new()
        } else {
            self.tables.stars(module_qn)
        };
        let starred = if !stars.is_empty() && self.tables.rebinds(module_qn, name) {
            self.type_at(&format!("{module_qn}{DOT}{name}"))
        } else {
            self.star_imported(name, &stars)
        };
        let same_module_only = !stars.is_empty();
        starred.or_else(|| {
            self.search
                .by_simple_name(name, module_qn, same_module_only)
        })
    }

    /// Where `name` leads once every module has run.
    fn lead(&self, name: &str) -> String {
        self.tables
            .follow(name, self.search.registry, Rules::Runtime)
    }

    /// `_runtime_class`: the type a module's name ends at.
    fn type_at(&self, name: &str) -> Option<String> {
        Some(self.lead(name)).filter(|found| self.is_type(found))
    }

    /// Whether `name` is a type, another language's too: which one a Python
    /// base names is asked after (`Search::base_named`).
    fn is_type(&self, name: &str) -> bool {
        match self.search.registry.label(name) {
            Some(label) => KINDS.contains(&label.name()),
            None => self.foreign_types.contains(name),
        }
    }

    /// `_star_imported_class`: the type the first of `stars` that binds `name`
    /// gives it; None when that one binds something else, or none does.
    fn star_imported(&self, name: &str, stars: &[&str]) -> Option<String> {
        for source in stars {
            let lent = self.tables.lends(source, name);
            if lent == Some(false) {
                continue;
            }
            let written = format!("{source}{DOT}{name}");
            let found = self.lead(&written);
            if self.search.registry.contains(&found) {
                return Some(found).filter(|found| self.is_type(found));
            }
            // One the source binds some other way is this star's too, and no
            // earlier star's.
            if lent.is_some() || found != written || self.tables.may_bind(source, name) {
                return None;
            }
        }
        None
    }
}

/// What stage 6 reads: how a class is looked for, and the project's name.
pub struct Stage<'a> {
    classes: ClassSearch<'a>,
    project_name: &'a str,
}

impl<'a> Stage<'a> {
    /// `foreign_types` are the names another language's types hold
    /// (`_TYPE_KINDS`).
    pub fn new(
        registry: &'a Registry,
        others: &'a Others,
        tables: &'a Tables,
        foreign_types: &'a HashSet<String>,
        project_name: &'a str,
    ) -> Self {
        let search = Search {
            registry,
            others,
            walk_index: usize::MAX,
            kinds: Some(&KINDS),
        };
        Stage {
            classes: ClassSearch {
                search,
                tables,
                foreign_types,
            },
            project_name,
        }
    }

    /// `_resolve_deferred_parent_qn`: what `base` of a class of `module_qn`
    /// names; None for a base with no edge, which keeps the name it has.
    pub fn resolve(&self, module_qn: &str, base: &Deferred) -> Option<Parent> {
        let own = |name| {
            let external = false;
            Parent { name, external }
        };
        let in_module = base
            .parent
            .strip_prefix(module_qn)
            .and_then(|below| below.strip_prefix(DOT));
        if base.parent == base.child {
            // Named after the class itself, a bare name is an outer one that
            // the class hides; a dotted one was never written so.
            return in_module
                .filter(|name| !name.is_empty() && !name.contains(DOT))
                .map(external);
        }
        let ClassSearch { search, tables, .. } = &self.classes;
        let held = search.base_named(&base.parent);
        if let Some(held) = held.filter(|held| *held != base.child) {
            return Some(own(held));
        }
        let Some(tail) = base
            .parent
            .strip_prefix(self.project_name)
            .and_then(|below| below.strip_prefix(DOT))
        else {
            return Some(external(&base.parent));
        };
        let Some(name) = in_module else {
            let exposed = |package: &str, simple: &str, class: &str| {
                exposes(tables.imports(package), simple, class)
            };
            return search
                .unanchored(&base.parent, &base.child, tail, exposed)
                .map(own);
        };
        let found = self
            .classes
            .named(name, module_qn, false)
            .and_then(|found| search.base_named(&found))
            .filter(|found| *found != base.child);
        Some(found.map_or_else(|| external(name), own))
    }
}

/// `_externalize_written_base`.
fn external(name: &str) -> Parent {
    Parent {
        name: name.replace(DOUBLE_COLON, "."),
        external: true,
    }
}

#[cfg(test)]
mod tests;
