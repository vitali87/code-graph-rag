//! What pass 2 and stage 6 say of a Python method by more than its file:
//!
//! - whether it overrides a method of a standard library class its own
//!   extends, which that class's code calls (`_method_override_context` in
//!   `codebase_rag/parsers/class_ingest/mixin.py`). Pass 2 asks as it
//!   registers the class, by the names its bases have then;
//! - whether it is read as an attribute, by its decorators
//!   (`resolve_python_properties` in
//!   `codebase_rag/parsers/definition_processor.py`). Stage 6 asks, as the
//!   class of a decorator may stand in a file read later.

use std::collections::{HashMap, HashSet};

use super::bases::Deferred;
use super::fold::Base;
use super::reexports::{Rules, Tables};
use super::stdlib::Library;
use super::PythonFile;
use crate::engine::go::props::{NodeRow, Value, DECORATORS};
use crate::engine::ignore::python_str::strip;
use crate::engine::js_ts::props::IS_PROPERTY;
use crate::engine::merge::registry::last_part;
use crate::engine::merge::{Label, Registry};

/// What a decorator's text starts with (`cs.DECORATOR_AT`).
const AT: char = '@';
/// What ends the name of a decorator that is called.
const CALLED: char = '(';
const DOT: char = '.';
/// What makes an instance of a class one that is called, and one that is read
/// as an attribute (`cs.PY_DUNDER_CALL`, `cs.PY_DUNDER_GET`).
const DUNDER_CALL: &str = "__call__";
const DUNDER_GET: &str = "__get__";

/// What a decorator outside the project that makes a property is named
/// (`cs.PROPERTY_DECORATORS`), which the Python suite holds to the constant.
pub const PROPERTY_DECORATORS: [&str; 12] = [
    "property",
    "cached_property",
    "DynamicClassAttribute",
    "reify",
    "classproperty",
    "hybrid_property",
    "lazy_property",
    "memoized_property",
    "memoized_attribute",
    "non_memoized_property",
    "ro_memoized_property",
    "ro_non_memoized_property",
];

/// The names the standard library's classes among a class's `bases` have,
/// each by the name it has while pass 2 walks the files: none of one the
/// project defines under that name.
pub fn library_names<'t>(
    library: &Library<'t>,
    registry: &Registry,
    bases: &[Deferred],
) -> HashSet<&'t str> {
    bases
        .iter()
        .map(|base| base.parent.as_str())
        // A name without a module is no import, and no builtin either.
        .filter(|parent| parent.contains(DOT) && !registry.contains(parent))
        .flat_map(|parent| library.members(parent))
        .collect()
}

/// What tells a method read as an attribute, once every file is read.
pub struct Descriptors<'a> {
    registry: &'a Registry,
    tables: &'a Tables,
    /// Each class's bases by their last names (`class_inheritance`).
    parents: HashMap<&'a str, Vec<&'a str>>,
}

impl<'a> Descriptors<'a> {
    pub fn new(registry: &'a Registry, tables: &'a Tables, bases: &'a [Base]) -> Self {
        let mut parents: HashMap<&str, Vec<&str>> = HashMap::new();
        for Base { deferred, parent } in bases {
            let last = parent.as_ref().map_or(&deferred.parent, |last| &last.name);
            parents.entry(&deferred.child).or_default().push(last);
        }
        Descriptors {
            registry,
            tables,
            parents,
        }
    }

    /// The rows of `file` that are properties, by their places.
    pub fn of(&self, file: &PythonFile) -> Vec<usize> {
        let is_property = |row: &NodeRow| {
            row.label == Label::Method.name()
                && row.properties.iter().any(|(key, value)| match value {
                    Value::List(decorators) if *key == DECORATORS => decorators
                        .iter()
                        .any(|decorator| self.makes_property(decorator, &file.module_qn)),
                    _ => false,
                })
        };
        let rows = file.rows.iter().enumerate();
        rows.filter(|(_, row)| is_property(row))
            .map(|(place, _)| place)
            .collect()
    }

    /// The bases of a class, in order.
    pub fn parents(&self, class_qn: &str) -> &[&'a str] {
        self.parents.get(class_qn).map_or(&[], Vec::as_slice)
    }

    /// `property_decorator`.
    pub fn makes_property(&self, decorator: &str, module_qn: &str) -> bool {
        let written = decorator.strip_prefix(AT).unwrap_or(decorator);
        let name = strip(written.split(CALLED).next().unwrap_or(written));
        let (head, rest) = name.split_at(name.find(DOT).unwrap_or(name.len()));
        let bound = match self.tables.target(module_qn, head) {
            Some(target) => format!("{target}{rest}"),
            None => format!("{module_qn}{DOT}{head}{rest}"),
        };
        let target = self.tables.follow(&bound, self.registry, Rules::Imports);
        match self.registry.label(&target) {
            Some(Label::Class) => self.is_descriptor(target),
            Some(_) => false,
            None => named_as_property(&target),
        }
    }

    /// Whether an instance of the class `name` is read as an attribute, not
    /// called (`_descriptor_class`): it or a class it extends has a `__get__`,
    /// and none has a `__call__`.
    fn is_descriptor(&self, name: String) -> bool {
        let has = |owner: &str, method: &str| {
            let method = format!("{owner}{DOT}{method}");
            self.registry.label(&method).is_some()
        };
        let mut pending = vec![name];
        let mut seen: HashSet<String> = HashSet::new();
        let mut gets = false;
        while let Some(mut owner) = pending.pop() {
            if self.registry.label(&owner).is_none() {
                owner = self.tables.follow(&owner, self.registry, Rules::Imports);
            }
            if seen.contains(&owner) {
                continue;
            }
            if has(&owner, DUNDER_CALL) {
                return false;
            }
            let outside = self.registry.label(&owner).is_none();
            gets |= has(&owner, DUNDER_GET) || (outside && named_as_property(&owner));
            let parents = self.parents(&owner).iter();
            pending.extend(parents.map(|parent| (*parent).to_owned()));
            seen.insert(owner);
        }
        gets
    }
}

/// Whether what `name` names, of which the project has no definition, makes a
/// property by its name.
fn named_as_property(name: &str) -> bool {
    PROPERTY_DECORATORS.contains(&last_part(name))
}

/// Mark the properties among the rows of `files`, each file's by the places
/// in `found`.
pub fn mark(files: &mut [PythonFile], found: Vec<Vec<usize>>) {
    for (file, places) in files.iter_mut().zip(found) {
        for place in places {
            file.rows[place]
                .properties
                .push((IS_PROPERTY, Value::Bool(true)));
        }
    }
}

#[cfg(test)]
mod tests;
