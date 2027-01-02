//! The edges of the `with` statements a caller runs: each calls its manager's
//! `__enter__` and `__exit__` (`_ingest_python_with_protocol` in
//! `codebase_rag/parsers/call_processor.py`).

use super::body::Body;
use super::edges::{Edge, Writing};
use super::flow::Kind;
use super::reached::Callee;
use super::text::joined;
use crate::engine::py::syntax as py;
use crate::engine::py::types::scopes::NESTED_SCOPES;
use crate::engine::py::types::syntax_node::Syn;
use crate::engine::py::types::Types;

/// The name a manager has while its methods are looked up
/// (`_WITH_MANAGER_PROBE`), which none in a source can be.
const MANAGER: &str = "with-manager";
const ENTERED: [&str; 2] = ["__enter__", "__exit__"];
const ENTERED_ASYNC: [&str; 2] = ["__aenter__", "__aexit__"];

/// A manager that a body enters.
struct Entered<'f> {
    /// The item of the statement, where the edges stand.
    item: Syn<'f>,
    manager: Syn<'f>,
    is_async: bool,
}

/// `_with_item_manager`.
fn manager_of(item: Syn<'_>) -> Option<Syn<'_>> {
    let value = item.field(py::FIELD_VALUE)?;
    if value.is(py::AS_PATTERN) {
        value.named().into_iter().next()
    } else {
        Some(value)
    }
}

/// `_python_with_managers`: what the body of `caller` enters itself, not what
/// a definition in it does.
fn entered(caller: Syn<'_>) -> Vec<Entered<'_>> {
    let mut found = Vec::new();
    let mut pending = caller.children();
    while let Some(node) = pending.pop() {
        if node.one_of(&NESTED_SCOPES) {
            continue;
        }
        let children = node.children();
        if node.is(py::WITH_STATEMENT) {
            let is_async = children.iter().any(|child| child.is(py::ASYNC));
            let mut items = node.named();
            items.retain(|item| !item.is(py::BLOCK));
            while let Some(item) = items.pop() {
                if !item.is(py::WITH_ITEM) {
                    items.extend(item.named());
                } else if let Some(manager) = manager_of(item) {
                    found.push(Entered {
                        item,
                        manager,
                        is_async,
                    });
                }
            }
        }
        pending.extend(children);
    }
    found
}

impl<'f> Body<'f, '_> {
    /// `_python_name_views`: each type that the variable `read` may have where
    /// it is read, where its values say more than its type in the whole
    /// caller does.
    pub fn read_types(&self, read: Syn<'f>, types: &Types) -> Option<Vec<String>> {
        let name = read.is(py::IDENTIFIER).then(|| read.text())?;
        let held = types.get(&*name)?;
        if self.writes(&name) < 2 || !self.flow().rebinds(&name) {
            return None;
        }
        let bindings = self.flow().name_at(read)?;
        let mut others = types.clone();
        others.remove(&*name);
        let mut found: Vec<String> = Vec::new();
        for binding in &bindings {
            let value = binding.value.filter(|_| binding.kind == Kind::Assign)?;
            let infer = self.resolver.infer;
            let bound = infer.expression_type(value, self.module_qn, &others);
            let bound = bound.ok().flatten().filter(|bound| !bound.is_empty())?;
            if !found.contains(&bound) {
                found.push(bound);
            }
        }
        let is_known = found.len() == 1 && found.first() == Some(held);
        (!is_known && !found.is_empty()).then_some(found)
    }

    /// `_python_manager_types`.
    fn manager_types(&self, manager: Syn<'f>) -> Vec<String> {
        let held = if manager.is(py::IDENTIFIER) {
            if let Some(found) = self.read_types(manager, self.types) {
                return found;
            }
            self.types.get(&*manager.text()).cloned()
        } else {
            let infer = self.resolver.infer;
            let found = infer.expression_type(manager, self.module_qn, self.types);
            found.ok().flatten()
        };
        held.filter(|held| !held.is_empty()).into_iter().collect()
    }

    /// The edges of every manager that the caller enters.
    pub fn managers(&self) -> Vec<Edge> {
        if !self.node.text().contains("with") {
            return Vec::new();
        }
        let mut edges = Vec::new();
        for Entered {
            item,
            manager,
            is_async,
        } in entered(self.node)
        {
            let mut writing = Writing::new(self, item);
            for held in self.manager_types(manager) {
                let mut types = self.types.clone();
                types.insert(MANAGER.to_owned(), held);
                for method in if is_async { ENTERED_ASYNC } else { ENTERED } {
                    self.enter(&mut writing, manager, &joined(MANAGER, method), &types);
                }
            }
            edges.extend(writing.edges());
        }
        edges
    }

    /// `_ingest_python_manager`, for one of its methods.
    fn enter(
        &self,
        writing: &mut Writing<'_, 'f, '_>,
        manager: Syn<'f>,
        name: &str,
        types: &Types,
    ) {
        let found = self.resolved(name, types, Some(manager.start()));
        let classes = self.resolver.classes();
        let found = found.filter(|found| classes.label(&found.qualified_name).is_some());
        if let Some(found) = found {
            let callee = Callee {
                label: found.label.to_owned(),
                qualified_name: found.qualified_name,
                verdict: self.resolver.verdict(),
            };
            // Python writes those of `with shop.open(run):` once more here.
            writing.extend(self.argument_references(manager));
            writing.call(manager, name, &callee);
        }
    }
}
