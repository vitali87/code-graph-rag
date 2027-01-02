//! What `left <op> right` evaluates to, by Python's order of dispatch
//! (`_get_operator_result_type` and the methods it asks in
//! `codebase_rag/parsers/py/variable_analyzer.py`).

use super::aliases::union_of;
use super::answers::Answered;
use super::containers::BUILTINS;
use super::infer::Infer;
use super::unions::union_members;

const DOT: char = '.';
const OPEN: char = '[';
/// Operators that put two containers together (`cs.PY_JOINING_DUNDERS`).
const JOINING: [&str; 3] = ["__add__", "__or__", "__xor__"];
/// A builtin's operators that take a right operand of any type
/// (`cs.PY_BUILTIN_TOTAL_OPERATORS`).
const TOTAL: [(&str, &str); 2] = [("str", "__mod__"), ("bytes", "__mod__")];

/// Where the method of an operator was found up a class's bases, and what it
/// returns (`_DunderLookup`).
#[derive(Default)]
struct Found {
    owner: Option<String>,
    returned: Option<String>,
}

/// `_reflected_dunder`: the method the right operand answers by.
fn reflected(dunder: &str) -> String {
    format!("__r{}", dunder.strip_prefix("__").unwrap_or(dunder))
}

/// Keep `found` where it is no empty type and not there yet.
fn add(results: &mut Vec<String>, found: Option<String>) {
    let found = found.filter(|found| !found.is_empty() && !results.contains(found));
    results.extend(found);
}

impl<'f> Infer<'f> {
    /// `_get_operator_result_type`.
    pub(super) fn operator_type(
        &self,
        left: Option<&str>,
        dunder: &str,
        right: Option<&str>,
        module_qn: &str,
    ) -> Answered<Option<String>> {
        let members = |spelled: Option<&str>| {
            spelled.map_or_else(Vec::new, |spelled| {
                union_members(spelled, self.view.interpreter)
            })
        };
        let (left, right) = (members(left), members(right));
        let methods = self.reflected_methods(&right, dunder, module_qn)?;
        let mut results: Vec<String> = Vec::new();
        if left.is_empty() {
            for (_, method) in &methods {
                add(&mut results, method.returned.clone());
            }
        }
        for member in &left {
            let joined = self.joined_container(member, dunder, &right, module_qn);
            if joined.is_some() {
                add(&mut results, joined);
                continue;
            }
            let class = self.project_class(member, module_qn);
            for (right_class, method) in &methods {
                let found = match &class {
                    Some(class) => {
                        self.dispatched(class, dunder, right_class.as_deref(), method)?
                    }
                    None => self.builtin_result(member, dunder, right_class.as_deref(), method),
                };
                add(&mut results, found);
            }
        }
        Ok(union_of(results))
    }

    /// `_joined_container`: what joining a container of known elements with
    /// `right` gives: itself when both hold the same, else its plain builtin.
    /// None where `left` is no such container or the operator joins nothing.
    fn joined_container(
        &self,
        left: &str,
        dunder: &str,
        right: &[String],
        module_qn: &str,
    ) -> Option<String> {
        if !JOINING.contains(&dunder) {
            return None;
        }
        let element = self.element_type(left, module_qn)?;
        let holds_the_same =
            |other: &String| self.element_type(other, module_qn).as_ref() == Some(&element);
        if !right.is_empty() && right.iter().all(holds_the_same) {
            return Some(left.to_owned());
        }
        let builtin = left.split(OPEN).next().unwrap_or(left);
        BUILTINS.contains(&builtin).then(|| builtin.to_owned())
    }

    /// `_reflected_operator_methods`: what each class among the right
    /// operand's types answers by, every type outside the project as one.
    fn reflected_methods(
        &self,
        right: &[String],
        dunder: &str,
        module_qn: &str,
    ) -> Answered<Vec<(Option<String>, Found)>> {
        let mut classes: Vec<Option<String>> = Vec::new();
        for member in right {
            let class = self.project_class(member, module_qn);
            if !classes.contains(&class) {
                classes.push(class);
            }
        }
        if classes.is_empty() {
            classes.push(None);
        }
        let dunder = reflected(dunder);
        let method = |class: Option<String>| {
            let found = match &class {
                Some(class) => self.operator_method(class, &dunder)?,
                None => Found::default(),
            };
            Ok((class, found))
        };
        classes.into_iter().map(method).collect()
    }

    /// `_operator_pair_result` for a left operand outside the project, which
    /// keeps its type but where a class of the project answers for it.
    fn builtin_result(
        &self,
        left: &str,
        dunder: &str,
        right: Option<&str>,
        method: &Found,
    ) -> Option<String> {
        let Some(right) = right.filter(|_| BUILTINS.contains(&left)) else {
            return Some(left.to_owned());
        };
        // One that takes any operand, as `str.__mod__`, only yields to a
        // subclass that has the method itself.
        let yields = || method.owner.is_some() && self.is_above(left, right);
        if TOTAL.contains(&(left, dunder)) && !yields() {
            return Some(left.to_owned());
        }
        method.returned.clone()
    }

    /// `_operator_pair_result` for a class of the project on the left: a right
    /// operand of a subclass with a reflected method of its own goes first.
    fn dispatched(
        &self,
        left: &str,
        dunder: &str,
        right: Option<&str>,
        method: &Found,
    ) -> Answered<Option<String>> {
        if let Some(right) = right.filter(|right| *right != left && method.owner.is_some()) {
            if self.is_above(left, right)
                && method.owner != self.operator_method(left, &reflected(dunder))?.owner
            {
                return Ok(method.returned.clone());
            }
        }
        let forward = self.operator_method(left, dunder)?;
        Ok(match forward.owner {
            Some(_) => forward.returned,
            None => method.returned.clone(),
        })
    }

    /// Whether `class` is `below` or one of the classes it extends.
    fn is_above(&self, class: &str, below: &str) -> bool {
        self.view.order(below).iter().any(|above| above == class)
    }

    /// `_get_project_class_qn`: the class of this project a type names.
    pub fn project_class(&self, type_name: &str, module_qn: &str) -> Option<String> {
        let class = self.class_of_type(type_name, module_qn)?;
        (!class.is_empty() && self.view.is_class(&class)).then_some(class)
    }

    /// `_class_qn_of_type`: a dotted name stands for itself.
    pub fn class_of_type(&self, type_name: &str, module_qn: &str) -> Option<String> {
        if type_name.contains(DOT) {
            return Some(type_name.to_owned());
        }
        self.view.class_named(type_name, module_qn)
    }

    /// `_get_dunder_return_type`: the first class up the bases that defines
    /// the method, and what it returns.
    fn operator_method(&self, class_qn: &str, dunder: &str) -> Answered<Found> {
        for class in self.view.order(class_qn) {
            let method = format!("{class}{DOT}{dunder}");
            if self.method_node(&method).is_some() {
                let returned = self.method_return(&method)?;
                return Ok(Found {
                    owner: Some(class),
                    returned,
                });
            }
        }
        Ok(Found::default())
    }
}
