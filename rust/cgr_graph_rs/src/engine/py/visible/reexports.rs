//! Which definition an imported name is, through the modules that re-export
//! it (`_resolve_python_direct_target` and `_follow_python_reexports_walk`).
//!
//! Unlike the walk of the import map (`super::super::reexports`), this one
//! reads each module's statements: a name a module binds more than once, or
//! in one branch only, leads nowhere.

use std::collections::HashSet;

use super::{joined, keep, kept, split_last, Imports, STAR};
use crate::engine::py::statements::State;

/// What a name no star import takes starts with (`cs.PY_PRIVATE_PREFIX`).
const PRIVATE: char = '_';
/// How many names one lookup enters, and how many it has open, before it
/// gives up. Python's walk takes each way through modules that star-import
/// one another anew, and ends at its recursion limit.
const MOST_ENTERED: usize = 200_000;
const DEEPEST: usize = 330;

/// Whether `from source import *` brings a name (`_python_star_export_status`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum Export {
    /// The source's `__all__` lists it.
    Listed,
    /// It lists others, or the name is private.
    Kept,
    /// A public name of a source without `__all__`, which brings it if the
    /// source has it.
    Public,
    /// Nothing says what the source lists.
    Unknown,
}

/// What a star import does to a name: where it leads then, and whether it may
/// have taken it.
#[derive(Debug, Default)]
pub(super) struct Star {
    pub found: Option<String>,
    pub shadows: bool,
}

/// How a module that defines a name, or only passes it on, settles it.
enum Hop {
    Settled(Option<String>),
    /// The module's imports say.
    ByImports,
}

/// One lookup. An answer that met a name on its own path is none for the
/// next lookup, as it depends on where this one began.
pub(super) struct Walk<'w> {
    imports: &'w Imports<'w>,
    path: HashSet<String>,
    /// Whether the step under way met a name on the path.
    is_cut: bool,
    entered: usize,
}

impl Imports<'_> {
    /// A lookup that began at `from`, if at a name.
    pub(super) fn walk(&self, from: Option<String>) -> Walk<'_> {
        Walk {
            imports: self,
            path: from.into_iter().collect(),
            is_cut: false,
            entered: 0,
        }
    }

    /// `_follow_python_reexports`.
    pub(super) fn follow(&self, qualified_name: &str) -> Option<String> {
        self.walk(None).follow(qualified_name)
    }

    /// `_resolve_python_direct_target`: the definition an import of
    /// `qualified_name` leads to.
    pub fn definition(&self, qualified_name: &str) -> Option<String> {
        let has_conflict = || {
            let split = split_last(qualified_name);
            split.is_some_and(|(module_qn, name)| self.has_conflict(module_qn, name))
        };
        if self.is_registered(qualified_name) && !has_conflict() {
            return Some(qualified_name.to_owned());
        }
        let found = self.follow(qualified_name);
        found.filter(|found| self.is_registered(found))
    }

    /// `_python_star_export_status`.
    pub(super) fn export(&self, source: &str, name: &str) -> Export {
        match self.view.linked.tables.lists(source, name) {
            Some(true) => return Export::Listed,
            Some(false) => return Export::Kept,
            None => {}
        }
        match self.statements(source) {
            Some(statements) if !statements.may_define_all => {}
            _ => return Export::Unknown,
        }
        if name.starts_with(PRIVATE) {
            Export::Kept
        } else {
            Export::Public
        }
    }
}

impl Walk<'_> {
    /// What `step` answers with `name` on the path, and whether the path cut
    /// it short.
    fn entering<R>(&mut self, name: &str, step: impl FnOnce(&mut Self) -> R) -> (R, bool) {
        self.entered += 1;
        let was_cut = std::mem::take(&mut self.is_cut);
        let is_new = self.path.insert(name.to_owned());
        let answer = step(self);
        if is_new {
            self.path.remove(name);
        }
        let is_cut = self.is_cut;
        self.is_cut |= was_cut;
        (answer, is_cut)
    }

    /// Whether the lookup has gone as far as it may.
    fn gives_up(&self) -> bool {
        self.entered >= MOST_ENTERED || self.path.len() >= DEEPEST
    }

    /// `_follow_python_reexports_walk`.
    pub(super) fn follow(&mut self, qualified_name: &str) -> Option<String> {
        let Some((module_qn, name)) = split_last(qualified_name) else {
            let is_registered = self.imports.is_registered(qualified_name);
            return is_registered.then(|| qualified_name.to_owned());
        };
        if self.path.contains(qualified_name) {
            self.is_cut = true;
            return None;
        }
        let key = qualified_name.to_owned();
        if let Some(known) = kept(&self.imports.followed, &key) {
            return known;
        }
        if self.gives_up() {
            self.is_cut = true;
            return None;
        }
        let (found, is_cut) = self.entering(qualified_name, |this| {
            match this.hop(qualified_name, module_qn, name) {
                Hop::Settled(found) => found,
                Hop::ByImports => this.by_imports(module_qn, name),
            }
        });
        if !is_cut {
            keep(&self.imports.followed, key, found.clone());
        }
        found
    }

    /// `_resolve_python_hop_binding`.
    fn hop(&mut self, qualified_name: &str, module_qn: &str, name: &str) -> Hop {
        let imports = self.imports;
        let is_registered = imports.is_registered(qualified_name);
        let has_imports = !imports.imports_of(module_qn).is_empty();
        let itself = || Hop::Settled(is_registered.then(|| qualified_name.to_owned()));
        if !is_registered && !has_imports {
            return Hop::Settled(None);
        }
        if !imports.view.has_module(module_qn) {
            return if is_registered && !imports.has_conflict(module_qn, name) {
                itself()
            } else if is_registered {
                Hop::Settled(None)
            } else {
                Hop::ByImports
            };
        }
        let Some(query) = imports.query(module_qn, name) else {
            return Hop::Settled(None);
        };
        let bound = query.bound();
        let is_open = bound.count > 1 && imports.is_in_circle(module_qn);
        match bound.state {
            State::Imported if !is_open && has_imports => Hop::ByImports,
            State::Defined if !is_open && is_registered => itself(),
            State::DefinedThenStar if !is_open && is_registered && has_imports => {
                let star = self.star_after(module_qn, name, bound.defined_at);
                if star.shadows {
                    Hop::Settled(star.found)
                } else {
                    itself()
                }
            }
            _ => Hop::Settled(None),
        }
    }

    /// `_python_star_after_def`: what the star imports below a definition do
    /// to its name.
    fn star_after(&mut self, module_qn: &str, name: &str, defined_at: u32) -> Star {
        let imports = self.imports;
        for (key, source) in imports.imports_of(module_qn).iter().rev() {
            if !key.starts_with(STAR) {
                continue;
            }
            let site = imports.view.linked.tables.import_site(module_qn, key);
            let Some((line, _)) = site else {
                return Star {
                    found: None,
                    shadows: true,
                };
            };
            if line <= defined_at as usize {
                continue;
            }
            let star = self.star(source, name);
            if star.shadows {
                return star;
            }
        }
        Star::default()
    }

    /// `_walk_python_reexport_imports`: where the module's imports lead the
    /// name, the last of them first.
    fn by_imports(&mut self, module_qn: &str, name: &str) -> Option<String> {
        let imports = self.imports;
        let Some(query) = imports.query(module_qn, name) else {
            return self.by_import_map(module_qn, name);
        };
        for import in query.top_imports().into_iter().rev() {
            if let Some(target) = imports.target(import, name, module_qn) {
                return self.follow(&target);
            }
            if !import.star {
                continue;
            }
            let Some(source) = imports.source_of(import, module_qn) else {
                continue;
            };
            let star = self.star(&source, name);
            if star.shadows {
                return star.found;
            }
        }
        None
    }

    /// The same of a module whose statements nobody can read.
    fn by_import_map(&mut self, module_qn: &str, name: &str) -> Option<String> {
        let imports = self.imports;
        for (key, target) in imports.imports_of(module_qn).iter().rev() {
            if key == name {
                return self.named(module_qn, name, target);
            }
            if !key.starts_with(STAR) {
                continue;
            }
            let star = self.star(target, name);
            if star.shadows {
                return star.found;
            }
        }
        None
    }

    /// `_follow_python_named_reexport`: where every import of the name leads,
    /// if that is one definition.
    fn named(&mut self, module_qn: &str, name: &str, target: &str) -> Option<String> {
        let rebound = self.imports.view.linked.tables.rebound(module_qn);
        let rebound = rebound.and_then(|rebound| rebound.get(name));
        let mut found = None;
        for candidate in rebound.into_iter().flatten().map(String::as_str) {
            let leads = self.follow(candidate)?;
            if found
                .replace(leads.clone())
                .is_some_and(|other| other != leads)
            {
                return None;
            }
        }
        let leads = self.follow(target)?;
        found.is_none_or(|other| other == leads).then_some(leads)
    }

    /// `_follow_python_star_reexport`: what `from source import *` does to
    /// `name`.
    pub(super) fn star(&mut self, source: &str, name: &str) -> Star {
        let export = self.imports.export(source, name);
        if export == Export::Kept {
            return Star::default();
        }
        if export != Export::Unknown {
            let found = self.follow(&joined(source, name));
            if found.is_some() || export == Export::Listed {
                return Star {
                    found,
                    shadows: true,
                };
            }
        }
        Star {
            found: None,
            shadows: self.may_bind(source, name),
        }
    }

    /// `_python_module_may_bind_walk`: whether `source` may bind `name`,
    /// itself or by a star import, or cannot be read.
    fn may_bind(&mut self, source: &str, name: &str) -> bool {
        let qualified_name = joined(source, name);
        if self.path.contains(&qualified_name) {
            self.is_cut = true;
            return true;
        }
        let key = (source.to_owned(), name.to_owned());
        if let Some(known) = kept(&self.imports.may_bind, &key) {
            return known;
        }
        if self.gives_up() {
            self.is_cut = true;
            return true;
        }
        let (may_bind, is_cut) = self.entering(&qualified_name, |this| {
            this.binds(source, name, &qualified_name)
        });
        if !is_cut {
            keep(&self.imports.may_bind, key, may_bind);
        }
        may_bind
    }

    /// `_compute_python_module_may_bind`.
    fn binds(&mut self, source: &str, name: &str, qualified_name: &str) -> bool {
        let imports = self.imports;
        if imports.is_registered(qualified_name) || imports.target_of(source, name).is_some() {
            return true;
        }
        let Some(query) = imports.query(source, name) else {
            return true;
        };
        if query.binds_directly() {
            return true;
        }
        for star in imports.star_sources(source) {
            let may_bind = match imports.export(star, name) {
                Export::Kept => false,
                Export::Listed => true,
                Export::Public | Export::Unknown => self.may_bind(star, name),
            };
            if may_bind {
                return true;
            }
        }
        false
    }
}
