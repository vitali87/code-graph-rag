//! The types of a function's parameters: as they are annotated, by the bound
//! of a type variable, and for one without an annotation by its name
//! (`codebase_rag/parsers/py/type_bounds.py`, and the parameter methods of
//! `type_inference.py` and `variable_analyzer.py`).

use std::collections::{HashMap, HashSet};
use std::rc::Rc;

use super::annotations::{
    annotation_text, factory_result, is_identifier, is_word, reduce_optional, unquote_forward_refs,
    unquoted, UNION,
};
use super::infer::Infer;
use super::lookups::{head_of, parted};
use super::receivers::rebinds;
use super::returns::{CLS, SELF};
use super::scopes::NESTED_SCOPES;
use super::syntax_node::Syn;
use super::walks::{bound_argument, pattern_rebinds, TYPEVARS};
use super::Types;
use crate::engine::py::syntax as py;
use crate::engine::py::{Interpreter, Test};

const DOT: char = '.';
const OPEN: char = '[';
const UNDERSCORE: char = '_';
/// How long a class's name is at least, without underscores, that a parameter
/// of its name is taken for one of (`cs.PY_PARAM_NAME_MIN_CLASS_LEN`).
const MIN_CLASS_NAME: usize = 3;

/// The classes a module can name, each by its spelling: None where two are
/// spelled alike.
pub type Spelled = HashMap<String, Option<String>>;

/// `_name_spelling`: `user_repo` and `UserRepo` are spelled alike.
fn spelling(name: &str) -> String {
    name.replace(UNDERSCORE, "").to_lowercase()
}

/// `_DOTTED_NAME`: whether `text` is two words or more with dots between.
fn is_dotted(text: &str, interpreter: &dyn Interpreter) -> bool {
    let is_written =
        |part: &str| !part.is_empty() && part.chars().all(|held| is_word(held, interpreter));
    text.contains(DOT) && text.split(DOT).all(is_written)
}

/// `_declared_bound`: a type parameter's name and the bound it is written
/// with.
fn declared_bound(declared: Syn<'_>) -> (String, Option<String>) {
    let constrained = declared.first();
    let Some(inner) = constrained.filter(|inner| inner.is(py::CONSTRAINED_TYPE)) else {
        return (declared.text().into_owned(), None);
    };
    let mut parts = inner
        .named()
        .into_iter()
        .map(|part| part.text().into_owned());
    (parts.next().unwrap_or_default(), parts.next())
}

/// `inline_bounds`: the type parameters the function and what is around it
/// declare, each with its bound, the innermost of a name.
fn inline_bounds(caller: Syn<'_>) -> HashMap<String, Option<String>> {
    let mut bounds = HashMap::new();
    let around = std::iter::once(caller).chain(caller.around());
    for parameters in around.filter_map(|node| node.field(py::FIELD_TYPE_PARAMETERS)) {
        for (name, bound) in parameters.named().into_iter().map(declared_bound) {
            if !name.is_empty() {
                bounds.entry(name).or_insert(bound);
            }
        }
    }
    bounds
}

/// `_shadows_module_name`: whether a definition around `caller` binds `name`.
fn is_bound_around(caller: Syn<'_>, name: &str) -> bool {
    let definitions = caller
        .around()
        .filter(|scope| scope.one_of(&[py::FUNCTION_DEFINITION, py::CLASS_DEFINITION]));
    definitions.into_iter().any(|scope| {
        let facts = scope.facts();
        facts.binds(name) || facts.takes(name)
    })
}

impl<'f> Infer<'f> {
    /// `annotated_parameter_types`: the parameters of `caller` that are
    /// annotated, each with its type as it is written.
    pub fn annotated_parameters(&self, caller: Syn<'f>) -> Types {
        let interpreter = self.view.interpreter;
        let parameters = caller.field(py::FIELD_PARAMETERS);
        let mut types = Types::new();
        for parameter in parameters.into_iter().flat_map(Syn::named) {
            let name = match parameter.kind() {
                py::TYPED_PARAMETER => {
                    let children = parameter.named().into_iter();
                    children.into_iter().find(|child| child.is(py::IDENTIFIER))
                }
                py::TYPED_DEFAULT_PARAMETER => parameter.field(py::FIELD_NAME),
                _ => None,
            };
            let name = name.map(Syn::text).unwrap_or_default();
            let annotation = parameter.field(py::FIELD_TYPE).and_then(annotation_text);
            let annotation = annotation.filter(|annotation| !annotation.is_empty());
            if let Some(annotation) = annotation.filter(|_| !name.is_empty()) {
                let annotation = unquote_forward_refs(annotation, interpreter);
                types.insert(name.into_owned(), reduce_optional(&annotation).to_owned());
            }
        }
        types
    }

    /// `_infer_parameter_types`, but for the parameters typed by their names.
    pub(super) fn parameter_types(&self, caller: Syn<'f>, module_qn: &str) -> Types {
        let mut types = self.annotated_parameters(caller);
        self.read_bounds(caller, module_qn, &mut types);
        self.qualify_rebound(caller, module_qn, &mut types);
        self.qualify_dotted(caller, module_qn, &mut types);
        types
    }

    /// `_apply_parameter_bounds`: a parameter annotated by a type variable
    /// holds its bound, or nothing that is known.
    fn read_bounds(&self, caller: Syn<'f>, module_qn: &str, types: &mut Types) {
        if types.is_empty() {
            return;
        }
        let inline = inline_bounds(caller);
        types.retain(|_, annotation| {
            if !is_identifier(annotation, self.view.interpreter) {
                return true;
            }
            let (bound, owner) = match inline.get(annotation) {
                Some(bound) => (bound.clone(), module_qn.to_owned()),
                None => match self.typevar_bound(caller, annotation, module_qn) {
                    Some((bound, owner)) => (Some(bound), owner),
                    None => return true,
                },
            };
            let class = bound.and_then(|bound| self.bound_class(&bound, &owner));
            let is_known = class.is_some();
            *annotation = class.unwrap_or_default();
            is_known
        });
    }

    /// `_typevar_bound`: the bound of the type variable an annotation names,
    /// and the module that declares it.
    fn typevar_bound(
        &self,
        caller: Syn<'f>,
        annotation: &str,
        module_qn: &str,
    ) -> Option<(String, String)> {
        if is_bound_around(caller, annotation) {
            return None;
        }
        let (owner, name, file) = match self.view.imported(module_qn, annotation) {
            Some(mapped) if self.view.contains(mapped) => return None,
            Some(mapped) => {
                let (owner, name) = parted(mapped);
                (owner, name, self.file(owner)?)
            }
            None => (module_qn, annotation, caller.file),
        };
        let call = file
            .assigned_value(name)
            .filter(|value| value.is(py::CALL))?;
        let function = call.field_text(py::FIELD_FUNCTION)?;
        let head = head_of(&function);
        if file.redefines_import(head) {
            return None;
        }
        let maker = self.view.target(owner, head).unwrap_or(head);
        if !TYPEVARS.contains(&format!("{maker}{}", &function[head.len()..]).as_str()) {
            return None;
        }
        let bound = bound_argument(call)?;
        Some((unquoted(&bound).to_owned(), owner.to_owned()))
    }

    /// `_bound_class_qn`: the class a bound names where it is declared; None
    /// for a union.
    fn bound_class(&self, bound: &str, owner: &str) -> Option<String> {
        if bound.is_empty() || bound.contains(UNION) {
            return None;
        }
        let bound = unquoted(bound).split(OPEN).next().unwrap_or_default();
        let named = if is_identifier(bound, self.view.interpreter) {
            self.named_from(bound, owner)
        } else {
            bound.to_owned()
        };
        (!named.is_empty())
            .then(|| self.indexed_class(&named, owner, None))
            .flatten()
    }

    /// What `name` stands for in the module: what it imports, or else its own.
    fn named_from(&self, name: &str, module_qn: &str) -> String {
        let imported = self.view.target(module_qn, name).map(str::to_owned);
        imported.unwrap_or_else(|| format!("{module_qn}{DOT}{name}"))
    }

    /// `_qualify_rebound_annotations`: the module's class in an annotation
    /// whose name the body binds again, by its qualified name.
    fn qualify_rebound(&self, caller: Syn<'f>, module_qn: &str, types: &mut Types) {
        if types.is_empty() || !caller.facts().binds_any() {
            return;
        }
        let own = caller.facts();
        let qualified = |name: &str| {
            let is_rebound = own.binds(name) && !is_bound_around(caller, name);
            is_rebound
                .then(|| self.bound_class(name, module_qn))
                .flatten()
        };
        for annotation in types.values_mut() {
            *annotation = self.with_names(annotation, qualified);
        }
    }

    /// `text` with each name that is no attribute of another (`_BARE_NAME`) as
    /// `read` gives it.
    fn with_names(&self, text: &str, read: impl Fn(&str) -> Option<String>) -> String {
        let interpreter = self.view.interpreter;
        let is_digit = |character: char| {
            character.is_ascii_digit()
                || !character.is_ascii()
                    && interpreter.holds(Test::Decimal, character.encode_utf8(&mut [0; 4]))
        };
        let mut read_text = String::with_capacity(text.len());
        let (mut rest, mut is_attribute) = (text, false);
        while let Some(first) = rest.chars().next() {
            let end = rest.find(|held| !is_word(held, interpreter));
            let end = end.unwrap_or(rest.len());
            if end == 0 {
                is_attribute = first == DOT;
                read_text.push(first);
                rest = &rest[first.len_utf8()..];
                continue;
            }
            let (word, after) = rest.split_at(end);
            let is_name = !is_attribute && !is_digit(first);
            match is_name.then(|| read(word)).flatten() {
                Some(read) => read_text.push_str(&read),
                None => read_text.push_str(word),
            }
            (rest, is_attribute) = (after, false);
        }
        read_text
    }

    /// `_qualify_dotted_annotations`: a class of the project an annotation
    /// names through a module, by its qualified name.
    fn qualify_dotted(&self, caller: Syn<'f>, module_qn: &str, types: &mut Types) {
        let mut found = Types::new();
        for (name, annotation) in types.iter() {
            let head = head_of(annotation);
            if !is_dotted(annotation, self.view.interpreter) || types.contains_key(head) {
                continue;
            }
            let is_own = self.rebinds_import(module_qn, head, Some(caller));
            let class = self.dotted_class(annotation, module_qn, is_own);
            if let Some(class) = class.filter(|_| !self.shadows_import(caller, head, module_qn)) {
                found.insert(name.clone(), class);
            }
        }
        types.extend(found);
    }

    /// `name_typed_parameters` without what pytest passes: the parameters
    /// without an annotation that are spelled as one class of the module.
    pub(super) fn parameters_by_name(&self, caller: Syn<'f>, module_qn: &str) -> Types {
        let parameters = caller.field(py::FIELD_PARAMETERS);
        let plain = parameters
            .into_iter()
            .flat_map(Syn::named)
            .filter(|parameter| parameter.is(py::IDENTIFIER));
        let mut types = Types::new();
        for name in plain.map(Syn::text) {
            if name.is_empty() || name == SELF || name == CLS {
                continue;
            }
            let classes = self.classes_by_spelling(module_qn);
            let class = classes.get(&spelling(&name)).cloned().flatten();
            if let Some(class) = class.filter(|_| !rebinds(caller, &name)) {
                types.insert(name.into_owned(), class);
            }
        }
        types
    }

    /// `name_typed_parameters`: the parameters only their name gives a type.
    pub fn guessed_parameters(&self, caller: Syn<'f>, module_qn: &str) -> HashSet<String> {
        let found = self.parameters_by_name(caller, module_qn);
        if found.is_empty() {
            return HashSet::new();
        }
        let fixtures = self.fixtures_of(caller, module_qn);
        let names = found.into_keys();
        names.filter(|name| !fixtures.takes(name)).collect()
    }

    /// `_collect_available_classes`: the classes a module defines or imports,
    /// by their spelling.
    fn classes_by_spelling(&self, module_qn: &str) -> Rc<Spelled> {
        if let Some(known) = self.spelled.borrow().get(module_qn) {
            return Rc::clone(known);
        }
        let imports = self.view.linked.tables.imports(module_qn).iter();
        let imported = imports
            .filter(|(_, target)| self.view.is_class(target))
            .map(|(name, _)| name.as_str());
        let own = self.view.own_classes(module_qn);
        let mut classes: Spelled = HashMap::new();
        for name in own.into_iter().chain(imported) {
            let spelled = spelling(name);
            if spelled.chars().count() < MIN_CLASS_NAME {
                continue;
            }
            let held = classes
                .entry(spelled)
                .or_insert_with(|| Some(name.to_owned()));
            if held.as_deref() != Some(name) {
                *held = None;
            }
        }
        let classes = Rc::new(classes);
        let mut spelled = self.spelled.borrow_mut();
        spelled.insert(module_qn.to_owned(), Rc::clone(&classes));
        classes
    }

    /// `_parameter_annotation`: the function whose parameter `callee` is, and
    /// its annotation.
    fn parameter_annotation(&self, call: Syn<'f>, callee: &str) -> Option<(Syn<'f>, String)> {
        let scope = call.around().find(|node| node.one_of(&NESTED_SCOPES))?;
        if !scope.is(py::FUNCTION_DEFINITION) {
            return None;
        }
        let facts = scope.facts();
        if !facts.takes(callee) || facts.binds(callee) {
            return None;
        }
        let annotation = self.annotated_parameters(scope).remove(callee)?;
        (!annotation.is_empty() && !pattern_rebinds(scope, callee)).then_some((scope, annotation))
    }

    /// `_aliased_annotation`: what the alias `name` stands for, and the module
    /// that defines it.
    fn aliased_annotation(
        &self,
        scope: Syn<'f>,
        name: &str,
        module_qn: &str,
    ) -> Option<(String, String)> {
        if is_bound_around(scope, name) {
            return None;
        }
        let (owner, name) = match self.view.imported(module_qn, name) {
            Some(mapped) => parted(mapped),
            None => (module_qn, name),
        };
        let alias = self.file(owner)?.annotation_alias(name)?;
        (!alias.is_empty()).then(|| (alias, owner.to_owned()))
    }

    /// `_parameter_call_type`: what calling the parameter `callee` gives, by
    /// its annotation: `make: type[Widget]`.
    pub fn parameter_call_type(
        &self,
        call: Syn<'f>,
        callee: &str,
        module_qn: &str,
    ) -> Option<String> {
        let (scope, mut annotation) = self.parameter_annotation(call, callee)?;
        let mut owner = module_qn.to_owned();
        if is_identifier(&annotation, self.view.interpreter) {
            (annotation, owner) = self.aliased_annotation(scope, &annotation, module_qn)?;
        }
        let result = self.factory_result(&annotation, &owner, false)?;
        // A result nothing defines there is no sign of a class of its name
        // somewhere else.
        let result = if is_identifier(&result, self.view.interpreter) {
            self.named_from(&result, &owner)
        } else {
            result
        };
        self.indexed_class(&result, &owner, None)
    }

    /// `factory_result` by what the module imports and defines.
    pub fn factory_result(
        &self,
        annotation: &str,
        module_qn: &str,
        class_only: bool,
    ) -> Option<String> {
        let imports = self.view.linked.tables.imports(module_qn);
        let interpreter = self.view.interpreter;
        let is_defined = |name: &str| self.is_defined_in(name, module_qn);
        factory_result(annotation, imports, class_only, interpreter, is_defined)
            .filter(|result| !result.is_empty())
    }
}
