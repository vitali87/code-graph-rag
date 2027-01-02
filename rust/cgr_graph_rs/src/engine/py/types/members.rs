//! The attributes a class gives its instances, its bases' too, and what they
//! say of `a.b.c` (the property, annotation and chained attribute methods of
//! `codebase_rag/parsers/py/variable_analyzer.py`).

use std::collections::HashSet;

use super::aliases::Alias;
use super::annotations::{annotation_text, is_identifier};
use super::answers::Answered;
use super::attributes::declared_type;
use super::infer::{Infer, Work};
use super::lookups::parted;
use super::receivers::receiver;
use super::returns::{SELF, SELF_PREFIX};
use super::syntax_node::Syn;
use super::walks::of_kind;
use super::Types;
use crate::engine::py::syntax as py;

const DOT: char = '.';
/// How many attributes deep a chain is followed (`max_depth`).
const MAX_CHAIN: usize = 4;

/// Give `self.<name>` the type `found`, unless it has one.
fn seed(types: &mut Types, name: &str, found: String) {
    let name = format!("{SELF_PREFIX}{name}");
    types.entry(name).or_insert(found);
}

impl<'f> Infer<'f> {
    /// `_infer_instance_attributes`, `_infer_property_return_types` and
    /// `_infer_class_annotation_types`: what the class around `caller` says of
    /// its instance's attributes.
    pub(super) fn type_instance(
        &self,
        caller: Syn<'f>,
        types: &mut Types,
        module_qn: &str,
    ) -> Answered<()> {
        let class = caller.around().find(|node| node.is(py::CLASS_DEFINITION));
        let Some(class) = class else {
            return Ok(());
        };
        if receiver(caller) == Some(SELF) {
            for (attribute, found) in self.assigned_types(class, module_qn)?.iter() {
                if !found.is_empty() && !types.contains_key(attribute) {
                    types.insert(attribute.clone(), found.clone());
                }
            }
        }
        self.type_properties(class, types, module_qn);
        self.type_declared(class, types);
        Ok(())
    }

    /// `_collect_property_return_types`: a property holds what its getter says
    /// it returns.
    fn type_properties(&self, class: Syn<'f>, types: &mut Types, module_qn: &str) {
        let body = class.field(py::FIELD_BODY);
        let decorated = body.into_iter().flat_map(Syn::named);
        for decorated in decorated.filter(|child| child.is(py::DECORATED_DEFINITION)) {
            let children = decorated.named();
            let mut decorators = children.iter().filter(|child| child.is(py::DECORATOR));
            if !decorators.any(|decorator| self.view.makes_property(&decorator.text(), module_qn)) {
                continue;
            }
            let getter = children
                .iter()
                .find(|child| child.is(py::FUNCTION_DEFINITION));
            let Some(getter) = getter else {
                continue;
            };
            let returned = getter
                .field(py::FIELD_RETURN_TYPE)
                .and_then(annotation_text);
            let returned = returned.filter(|name| is_identifier(name, self.view.interpreter));
            if let Some((name, returned)) = getter.name().zip(returned) {
                seed(types, &name, returned);
            }
        }
    }

    /// `_collect_class_annotation_types`: an attribute declared in the class's
    /// body holds what its annotation says.
    fn type_declared(&self, class: Syn<'f>, types: &mut Types) {
        let body = class.field(py::FIELD_BODY);
        let statements = body.into_iter().flat_map(Syn::named);
        let statements = statements.filter(|child| child.is(py::EXPRESSION_STATEMENT));
        for assignment in statements.filter_map(|statement| statement.children().first().copied()) {
            let name = assignment
                .is(py::ASSIGNMENT)
                .then(|| assignment.field(py::FIELD_LEFT));
            let name = name.flatten().filter(|left| left.is(py::IDENTIFIER));
            let annotation = assignment.field(py::FIELD_TYPE).and_then(annotation_text);
            let declared = annotation.and_then(|text| declared_type(&text, self.view.interpreter));
            if let Some((name, declared)) = name.zip(declared) {
                if !name.text().is_empty() {
                    seed(types, &name.text(), declared);
                }
            }
        }
    }

    /// `_read_class_member_types`: each attribute of a class, of the nearest
    /// class in the order its instances look them up in that says what it
    /// holds.
    pub(super) fn read_members(&self, class_qn: &str) -> Answered<Types> {
        let mut members = Types::new();
        // Attributes a nearer class assigns what is not known.
        let mut blocked: HashSet<String> = HashSet::new();
        for owner in self.view.order(class_qn) {
            self.add_members(&owner, &mut members, &mut blocked)?;
        }
        Ok(members)
    }

    /// `_merge_owner_member_types`.
    fn add_members(
        &self,
        class_qn: &str,
        members: &mut Types,
        blocked: &mut HashSet<String>,
    ) -> Answered<()> {
        let Some(class) = self.class_node(class_qn) else {
            return Ok(());
        };
        // A nested class's function has part in its name, but imports nothing.
        let module_qn = self.view.module_of(class_qn);
        let module_qn = module_qn.unwrap_or_else(|| parted(class_qn).0);
        let mut own = Types::new();
        self.type_properties(class, &mut own, module_qn);
        self.type_declared(class, &mut own);
        // `_merge_assigned_member_types`.
        for (attribute, found) in self.assigned_types(class, module_qn)?.iter() {
            let Some(member) = attribute.strip_prefix(SELF_PREFIX) else {
                continue;
            };
            if !found.is_empty() {
                own.entry(attribute.clone())
                    .or_insert_with(|| found.clone());
            } else if !own.contains_key(attribute) {
                blocked.insert(member.to_owned());
            }
        }
        for (attribute, found) in own {
            let member = attribute.strip_prefix(SELF_PREFIX);
            let Some(member) = member.filter(|member| !blocked.contains(*member)) else {
                continue;
            };
            if !members.contains_key(member) {
                let class = self.class_of_type(&found, module_qn);
                let class = class.filter(|class| !class.is_empty());
                members.insert(member.to_owned(), class.unwrap_or(found));
            }
        }
        Ok(())
    }

    /// `_analyze_self_assignments` of a whole module.
    pub(super) fn read_self_assignments(&self, scope: Syn<'f>, module_qn: &str) -> Answered<Types> {
        let mut types = Types::new();
        let assignments = of_kind(scope, py::ASSIGNMENT);
        self.type_self_attributes(&assignments, &mut types, module_qn)?;
        Ok(types)
    }

    /// `_expand_chained_attribute_types`: give each alias the type of what it
    /// was assigned, and each `a.b` of a typed `a` the type of `b` in its
    /// class, until nothing is added.
    pub(super) fn expand_chains(
        &self,
        types: &mut Types,
        aliases: &[Alias<'f>],
        module_qn: &str,
    ) -> Answered<()> {
        for _ in 0..MAX_CHAIN {
            let has_aliased = self.type_aliases(aliases, types, module_qn)?;
            if !(self.type_members(types, module_qn)? || has_aliased) {
                break;
            }
        }
        Ok(())
    }

    /// `_seed_member_types`.
    fn type_members(&self, types: &mut Types, module_qn: &str) -> Answered<bool> {
        let mut found = Types::new();
        for (name, held) in types.iter() {
            let class = self.class_of_type(held, module_qn);
            let Some(class) = class.filter(|class| !class.is_empty()) else {
                continue;
            };
            for (member, held) in self.types_of(Work::Members(class))?.iter() {
                let name = format!("{name}{DOT}{member}");
                if !types.contains_key(&name) && !found.contains_key(&name) {
                    found.insert(name, held.clone());
                }
            }
        }
        let has_found = !found.is_empty();
        types.extend(found);
        Ok(has_found)
    }
}
