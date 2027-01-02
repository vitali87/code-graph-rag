//! Where the definition of a name is (`_find_class_node` and its like in
//! `codebase_rag/parsers/py/ast_analyzer.py`), and what a name stands for
//! where it is read.

use std::collections::HashSet;

use super::infer::Infer;
use super::syntax_node::Syn;
use super::walks::{is_name_shadowed_at, locally_bound_names};
use crate::engine::merge::Label;
use crate::engine::py::syntax as py;

const DOT: char = '.';
const TYPE_CHECKING: &str = "TYPE_CHECKING";

/// `owner` and the last part of a qualified name (`rpartition(".")`): no
/// owner for a name without a dot.
pub fn parted(qualified_name: &str) -> (&str, &str) {
    qualified_name
        .rsplit_once(DOT)
        .unwrap_or(("", qualified_name))
}

/// The first part of a dotted name.
pub fn head_of(name: &str) -> &str {
    name.split(DOT).next().unwrap_or(name)
}

/// A method's class by its qualified name, None for a name of less than three
/// parts, which is a function's.
pub fn class_of(method_qn: &str) -> Option<&str> {
    let (class, _) = method_qn.rsplit_once(DOT)?;
    class.contains(DOT).then_some(class)
}

/// `_is_type_checking_guard`.
fn is_type_checking_guard(condition: Syn<'_>) -> bool {
    let name = if condition.is(py::ATTRIBUTE) {
        condition.field(py::FIELD_ATTRIBUTE)
    } else {
        Some(condition)
    };
    name.is_some_and(|name| name.is(py::IDENTIFIER) && name.spells(TYPE_CHECKING))
}

/// `under_type_checking`: whether `node` sits in the body of an `if
/// TYPE_CHECKING:`.
fn is_under_type_checking(node: Syn<'_>) -> bool {
    node.around()
        .filter(|outer| outer.is(py::IF_STATEMENT))
        .filter(|outer| {
            outer
                .field(py::FIELD_CONDITION)
                .is_some_and(is_type_checking_guard)
        })
        .filter_map(|outer| outer.field(py::FIELD_CONSEQUENCE))
        .any(|body| body.start() <= node.start() && node.start() < body.end())
}

/// `_function_binds`: whether `scope`, or a def around it, binds `name`.
fn is_bound_in_function(scope: Syn<'_>, name: &str) -> bool {
    std::iter::once(scope)
        .chain(scope.around())
        .filter(|outer| outer.is(py::FUNCTION_DEFINITION))
        .any(|function| {
            let facts = function.facts();
            facts.takes(name) || facts.binds(name)
        })
}

/// `_target_binds_name`: whether an identifier of a target, but for an
/// attribute's and a subscript's, is `name`.
pub fn target_binds(target: Syn<'_>, name: &str) -> bool {
    let mut pending = vec![target];
    while let Some(node) = pending.pop() {
        if node.one_of(&[py::ATTRIBUTE, py::SUBSCRIPT]) {
            continue;
        }
        if node.is(py::IDENTIFIER) && node.spells(name) {
            return true;
        }
        pending.extend(node.named());
    }
    false
}

/// `module_assigns_name`: whether an assignment or a type alias of the
/// module's own statements binds `name`.
fn module_assigns(root: Syn<'_>, name: &str) -> bool {
    let mut pending = root.named();
    while let Some(node) = pending.pop() {
        if node.one_of(&[py::CLASS_DEFINITION, py::FUNCTION_DEFINITION, py::LAMBDA]) {
            continue;
        }
        if !node.one_of(&[py::ASSIGNMENT, py::TYPE_ALIAS_STATEMENT]) {
            pending.extend(node.named());
            continue;
        }
        let left = node.field(py::FIELD_LEFT);
        if left.is_some_and(|left| target_binds(left, name)) {
            return true;
        }
        if node.is(py::ASSIGNMENT) {
            pending.extend(node.field(py::FIELD_RIGHT));
        }
    }
    false
}

impl<'f> Infer<'f> {
    /// `_find_method_ast_node`, for a method of a Python module.
    pub fn method_node(&self, method_qn: &str) -> Option<Syn<'f>> {
        let (class_qn, method) = method_qn.rsplit_once(DOT)?;
        let (module_qn, class) = class_qn.rsplit_once(DOT)?;
        self.file(module_qn)?.method(class, method)
    }

    /// `_find_function_ast_node`.
    pub fn function_node(&self, function_qn: &str) -> Option<Syn<'f>> {
        let (module_qn, function) = function_qn.rsplit_once(DOT)?;
        self.file(module_qn)?.top_level_function(function)
    }

    /// `_find_callable_ast_node`.
    pub fn callable_node(&self, qualified_name: &str) -> Option<Syn<'f>> {
        if self.view.is(qualified_name, Label::Function) {
            return self.function_node(qualified_name);
        }
        self.method_node(qualified_name)
    }

    /// `_find_class_node`: a class by its qualified name, one in another class
    /// by the path through it.
    pub fn class_node(&self, class_qn: &str) -> Option<Syn<'f>> {
        let (module_qn, class) = class_qn.rsplit_once(DOT)?;
        if self.view.has_module(module_qn) {
            return self.file(module_qn)?.class_named(class);
        }
        let origin = self.view.module_of(class_qn)?;
        let path: Vec<&str> = class_qn[origin.len() + 1..].split(DOT).collect();
        self.file(origin)?.class_at(&path)
    }

    /// `_is_defined_in_module`.
    pub fn is_defined_in(&self, name: &str, module_qn: &str) -> bool {
        self.view.contains(&format!("{module_qn}{DOT}{name}"))
            || self
                .file(module_qn)
                .is_some_and(|file| module_assigns(file.root(), name))
    }

    /// `_find_class_in_scope`: whether `name` is a class's in the module, by
    /// an import of it, or anywhere.
    pub fn is_class_in_scope(&self, name: &str, module_qn: &str) -> bool {
        self.view.is_class(&format!("{module_qn}{DOT}{name}"))
            || self
                .view
                .imported(module_qn, name)
                .is_some_and(|imported| self.view.is_class(imported))
            || !self.view.classes_by_name(name).is_empty()
    }

    /// `_locally_bound_names` under the module's imports.
    pub fn bound_names(&self, caller: Syn<'f>, module_qn: &str) -> HashSet<String> {
        locally_bound_names(caller, |name| self.view.target(module_qn, name))
    }

    /// `locally_bound_names`: every name a function's body reads as its own,
    /// what only its comprehensions and lambdas bind among them.
    pub fn local_names(&self, caller: Syn<'f>, module_qn: &str) -> HashSet<String> {
        let mut names = self.bound_names(caller, module_qn);
        names.extend(caller.inner_scope_only_names());
        names
    }

    /// Whether `name` is one of `shadowed_import_names`: an import the
    /// caller's body binds as a local.
    pub fn shadows_import(&self, caller: Syn<'f>, name: &str, module_qn: &str) -> bool {
        self.view.target(module_qn, name).is_some()
            && self.bound_names(caller, module_qn).contains(name)
    }

    /// Whether `name` is one of `shadowed_local_names`: bound in the function
    /// `scope` is in, or in one around that.
    pub fn is_local_at(&self, scope: Syn<'f>, name: &str, module_qn: &str) -> bool {
        let mut functions = std::iter::once(scope).chain(scope.around());
        let function = functions.find(|outer| outer.is(py::FUNCTION_DEFINITION));
        function.is_some_and(|function| self.bound_names(function, module_qn).contains(name))
    }

    /// `is_name_shadowed_at` under the module's imports.
    pub fn is_shadowed_at(&self, node: Syn<'f>, name: &str, module_qn: &str) -> bool {
        is_name_shadowed_at(node, name, |name| self.view.target(module_qn, name))
    }

    /// `own_class_rebinds_import`: whether the module's own class `name` is
    /// what an imported `name` is read as: the binding written last is, unless
    /// a function around `scope` binds the name itself.
    pub fn rebinds_import(&self, module_qn: &str, name: &str, scope: Option<Syn<'f>>) -> bool {
        if self.view.target(module_qn, name).is_none()
            || !self.view.is_class(&format!("{module_qn}{DOT}{name}"))
        {
            return false;
        }
        let Some(file) = self.file(module_qn) else {
            return false;
        };
        if scope.is_some_and(|scope| is_bound_in_function(scope, name)) {
            return false;
        }
        let bindings = super::scopes::bindings_in(file.root()).into_iter();
        let run = bindings
            .filter(|(_, identifier)| identifier.spells(name))
            .filter(|(binder, _)| !is_under_type_checking(*binder));
        // Of two at one place the first counts.
        let last = run.rev().max_by_key(|(_, identifier)| identifier.start());
        last.is_some_and(|(binder, _)| binder.is(py::CLASS_DEFINITION))
    }

    /// `resolve_dotted_class`: the indexed class a dotted path names from the
    /// module, by what its first name refers to, through re-exports.
    pub fn dotted_class(&self, path: &str, module_qn: &str, is_own_class: bool) -> Option<String> {
        let (head, rest) = path.split_once(DOT)?;
        if rest.is_empty() {
            return None;
        }
        let own = format!("{module_qn}{DOT}{head}");
        let imported = self.view.imported(module_qn, head);
        let imported = imported.filter(|_| !is_own_class);
        let mut bases = imported.into_iter().chain([own.as_str()]);
        bases.find_map(|base| {
            let found = self.view.follow(&format!("{base}{DOT}{rest}"));
            self.view.is_class(&found).then_some(found)
        })
    }
}
