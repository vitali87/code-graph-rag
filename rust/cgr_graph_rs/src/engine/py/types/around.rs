//! What the comprehensions and the lambdas around a call bind there
//! (`comprehension_clauses` in `codebase_rag/parsers/py/utils.py`,
//! `comprehension_receiver` in `variable_analyzer.py`): a name they bind is
//! not the caller's variable of that name.

use std::collections::HashMap;
use std::rc::Rc;

use super::answers::Answered;
use super::infer::Infer;
use super::scopes::{pattern_names, COMPREHENSIONS};
use super::syntax_node::Syn;
use super::Types;
use crate::engine::py::syntax as py;

const DOT: &str = ".";
/// How long a path of attributes may be (`cs.MAX_RECEIVER_CHAIN_HOPS`).
const MOST_HOPS: usize = 64;

/// The `for` clauses and the lambdas around a call, outermost first.
pub type Binders<'f> = Rc<[Syn<'f>]>;

fn with_one_more<'f>(binders: &Binders<'f>, binder: Syn<'f>) -> Binders<'f> {
    binders.iter().copied().chain([binder]).collect()
}

/// `comprehension_clauses`: what binds names around each call of `caller`, by
/// the call; none for a call with nothing around it.
pub fn binders_in<'f>(caller: Syn<'f>) -> HashMap<usize, Binders<'f>> {
    let mut found = HashMap::new();
    let mut pending: Vec<(Syn<'f>, Binders<'f>)> = vec![(caller, [].into())];
    while let Some((node, mut binders)) = pending.pop() {
        if node.is(py::FUNCTION_DEFINITION) {
            binders = [].into();
        }
        if node.is(py::CALL) && !binders.is_empty() {
            found.insert(node.id(), Rc::clone(&binders));
        }
        let body = node.field(py::FIELD_BODY);
        if COMPREHENSIONS.contains(&node.kind()) {
            // The body stands first and runs after every clause. An iterable
            // or a filter sees only the targets before it.
            for child in node.named() {
                if Some(child) == body {
                    continue;
                }
                pending.push((child, Rc::clone(&binders)));
                if child.is(py::FOR_IN_CLAUSE) {
                    binders = with_one_more(&binders, child);
                }
            }
            pending.extend(body.map(|body| (body, binders)));
        } else if node.is(py::LAMBDA) {
            // A lambda's defaults run around it.
            for child in node.named() {
                let inside = Some(child) == body;
                let seen = if inside {
                    with_one_more(&binders, node)
                } else {
                    Rc::clone(&binders)
                };
                pending.push((child, seen));
            }
        } else {
            let children = node.named().into_iter();
            pending.extend(children.map(|child| (child, Rc::clone(&binders))));
        }
    }
    found
}

fn binds_one(target: Syn<'_>, name: &str) -> bool {
    pattern_names(target).iter().any(|held| held.spells(name))
}

/// `lambda_parameter`: the parameter by which a lambda binds `name`.
fn lambda_parameter<'f>(lambda: Syn<'f>, name: &str) -> Option<Syn<'f>> {
    let parameters = lambda.field(py::FIELD_PARAMETERS)?.named().into_iter();
    parameters
        .into_iter()
        .find(|held| binds_one(held.field(py::FIELD_NAME).unwrap_or(*held), name))
}

/// `binds_around_call`: whether a `for` clause or a lambda binds `name`.
pub fn binds_around(binder: Syn<'_>, name: &str) -> bool {
    if binder.is(py::LAMBDA) {
        return lambda_parameter(binder, name).is_some();
    }
    let target = binder.field(py::FIELD_LEFT);
    target.is_some_and(|target| binds_one(target, name))
}

impl<'f> Infer<'f> {
    /// `comprehension_receiver`: the types as a call to `call_name` sees them
    /// with `binders` around it; None where those do not bind what its
    /// receiver starts with.
    pub fn types_inside(
        &self,
        binders: &[Syn<'f>],
        call_name: &str,
        types: &Types,
        module_qn: &str,
    ) -> Answered<Option<Types>> {
        let (name, member) = call_name.split_once(DOT).unwrap_or((call_name, ""));
        if !binders.iter().any(|binder| binds_around(*binder, name)) {
            return Ok(None);
        }
        let mut seen = types.clone();
        for binder in binders {
            if binds_around(*binder, name) {
                let bound = self.bound_around(*binder, name, &seen, module_qn)?;
                // The types of its members are another variable's.
                let prefix = format!("{name}{DOT}");
                seen.retain(|held, _| held != name && !held.starts_with(&prefix));
                let bound = bound.filter(|bound| !bound.is_empty());
                seen.extend(bound.map(|bound| (name.to_owned(), bound)));
            } else if !binder.is(py::LAMBDA) {
                self.type_loop(*binder, &mut seen, module_qn)?;
            }
        }
        if let Some(held) = seen.get(name).filter(|_| member.contains(DOT)) {
            let mut members = Types::from([(name.to_owned(), held.clone())]);
            self.expand_chains(&mut members, &[], module_qn)?;
            seen.extend(members);
        }
        Ok(Some(seen))
    }

    /// `_type_bound_around_call`.
    fn bound_around(
        &self,
        binder: Syn<'f>,
        name: &str,
        types: &Types,
        module_qn: &str,
    ) -> Answered<Option<String>> {
        if binder.is(py::LAMBDA) {
            // `lambda w=w: w.render()` keeps what the name had.
            let parameter = lambda_parameter(binder, name);
            let default = parameter.and_then(|held| held.field(py::FIELD_VALUE));
            return Ok(default.and_then(|held| types.get(held.text().as_ref()).cloned()));
        }
        let target = binder.field(py::FIELD_LEFT);
        let source = binder.field(py::FIELD_RIGHT);
        match target.zip(source) {
            Some((target, source)) if target.is(py::IDENTIFIER) => {
                self.iterated_type(source, types, module_qn)
            }
            _ => Ok(None),
        }
    }

    /// `expression_type`: the type one value gives the name it is bound to.
    pub fn expression_type(
        &self,
        value: Syn<'f>,
        module_qn: &str,
        types: &Types,
    ) -> Answered<Option<String>> {
        match self.simple_type(value, module_qn) {
            Some(found) if !found.is_empty() => Ok(Some(found)),
            _ => self.complex_type(value, module_qn, types),
        }
    }

    /// `imported_call_type`: the class that `receiver`, a call by a path whose
    /// first name an import binds, makes or returns. `import_at` says what the
    /// import binds it to there.
    pub fn imported_call_type(
        &self,
        receiver: Syn<'f>,
        module_qn: &str,
        types: &Types,
        import_at: impl FnOnce(&str) -> Option<String>,
    ) -> Answered<Option<String>> {
        let path = receiver.field(py::FIELD_FUNCTION).and_then(dotted_path);
        let Some(path) = path else { return Ok(None) };
        let name = path[0].as_str();
        if types.contains_key(name)
            || self.shadows_import(receiver, name, module_qn)
            || self.rebinds_import(module_qn, name, Some(receiver))
        {
            return Ok(None);
        }
        let Some(imported) = import_at(name) else {
            return Ok(None);
        };
        let view = self.view;
        let members = path[1..].join(DOT);
        let owner = view.follow(&format!("{imported}{DOT}{members}"));
        if view.is_class(&owner) {
            return Ok(Some(owner));
        }
        if view.imported(module_qn, name) != Some(&imported) {
            return Ok(None);
        }
        let path = format!("{name}{DOT}{members}");
        let found = self.method_call_type(&path, module_qn, Some(types), Some(receiver))?;
        Ok(found.filter(|found| view.is_class(found)))
    }
}

/// The names of a path of attributes, `a`, `b` and `c` for `a.b.c`; None for
/// one that does not start with a name, and for a name alone.
fn dotted_path(node: Syn<'_>) -> Option<Vec<String>> {
    let mut names = Vec::new();
    let mut head = node;
    while head.is(py::ATTRIBUTE) {
        if names.len() == MOST_HOPS {
            return None;
        }
        names.push(head.field_text(py::FIELD_ATTRIBUTE)?.into_owned());
        head = head.field(py::FIELD_OBJECT)?;
    }
    if names.is_empty() || !head.is(py::IDENTIFIER) || head.text().is_empty() {
        return None;
    }
    names.push(head.text().into_owned());
    names.reverse();
    Some(names)
}
