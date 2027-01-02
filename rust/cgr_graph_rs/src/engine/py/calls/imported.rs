//! What a call leads to by the imports of its module, by the types of the
//! variables it is made through and by what a module's own names hold.

use super::classes::Hit;
use super::module_names::Holds;
use super::resolver::{Resolver, Site};
use super::text::{head_and_rest, joined, DOT};
use super::Verdict;
use crate::engine::merge::Label;
use crate::engine::py::reexports::Rules;
use crate::engine::py::types::returns::SELF;
use crate::engine::py::visible::Meaning;

/// What a call of an instance runs (`cs.PY_DUNDER_CALL`).
pub const CALL_METHOD: &str = "__call__";
/// The names whose members JavaScript gives: a variable typed as one is taken
/// for it, whatever language it is written in (`cs.JS_BUILTIN_TYPES`).
const JS_BUILTINS: [&str; 12] = [
    "Array", "Object", "String", "Number", "Date", "RegExp", "Function", "Map", "Set", "Promise",
    "Error", "Boolean",
];
/// Between the parts of another language's names.
const COLON: char = ':';

impl<'f> Resolver<'f> {
    /// `_try_resolve_via_imports`.
    pub fn imported(&self, site: &Site<'_>) -> Option<Hit<'f>> {
        if !site.name.contains(DOT) {
            return self.imported_name(site);
        }
        // `_try_resolve_qualified_call`: no member has a colon in its name.
        let found = (!site.name.contains(COLON)).then(|| self.qualified(site));
        found.flatten().or_else(|| self.by_star(site))
    }

    /// `_try_resolve_python_scoped_direct_import`, and a star import's bare
    /// name (`_try_python_wildcard_import`).
    fn imported_name(&self, site: &Site<'_>) -> Option<Hit<'f>> {
        match self.meaning(site) {
            Meaning::Local(target) | Meaning::Module(target) => {
                let found = self.callees.imports.definition(&target)?;
                self.classes().hit(found)
            }
            Meaning::Star(Some(target)) => {
                let tables = &self.view().linked.tables;
                let has_stars = !tables.stars_as_mapped(site.module_qn).is_empty();
                let hit = has_stars.then(|| self.classes().hit(target)).flatten()?;
                self.is(Verdict::StarImport);
                Some(hit)
            }
            Meaning::Star(None) | Meaning::Unknown | Meaning::Foreign => None,
        }
    }

    /// `_try_resolve_wildcard_imports` of a dotted name.
    fn by_star(&self, site: &Site<'_>) -> Option<Hit<'f>> {
        let tables = &self.view().linked.tables;
        let mut stars = tables.stars_as_mapped(site.module_qn).iter();
        let found = stars.find_map(|source| self.classes().hit(joined(source, site.name)))?;
        self.is(Verdict::StarImport);
        Some(found)
    }

    /// `_try_resolve_qualified_call`.
    fn qualified(&self, site: &Site<'_>) -> Option<Hit<'f>> {
        let parts: Vec<&str> = site.name.split(DOT).collect();
        if let [object, method] = parts[..] {
            if let Some(found) = self.member_of_name(object, method, site) {
                return Some(found);
            }
        }
        let (receiver, method) = site.name.rsplit_once(DOT)?;
        let is_typed = site.types.contains_key(receiver);
        if parts.len() > 2 && (parts[0] == SELF || is_typed) {
            // `_resolve_self_attribute_call`.
            let class = self.class_of_type(site.types.get(receiver)?, site.module_qn)?;
            return self.named_member(&class, method);
        }
        self.member_of_parts(&parts, site)
    }

    /// A definition right in a class, or one it inherits.
    fn named_member(&self, class_qn: &str, name: &str) -> Option<Hit<'f>> {
        let classes = self.classes();
        let own = classes.hit(joined(class_qn, name));
        own.or_else(|| classes.inherited(class_qn, name))
    }

    /// `_resolve_two_part_call`.
    fn member_of_name(&self, object: &str, method: &str, site: &Site<'_>) -> Option<Hit<'f>> {
        if let Some(found) = site.types.get(object) {
            // `_try_resolve_via_local_type`.
            let class = self.class_of_type(found, site.module_qn);
            let member = class.and_then(|class| self.named_member(&class, method));
            if member.is_some() {
                return member;
            }
            if JS_BUILTINS.contains(&found.as_str()) {
                return Some(Hit {
                    label: Label::Function.name(),
                    qualified_name: format!("builtin.{found}.prototype.{method}"),
                });
            }
        } else if let Some(found) = self.inherited_by_name(object, method, site.module_qn) {
            return Some(found);
        }
        let target = self.view().target(site.module_qn, object)?;
        self.member_of_import(target, method)
    }

    /// `_python_inherited_class_member`: what a class called by its name has
    /// from one it extends.
    fn inherited_by_name(&self, class: &str, member: &str, module_qn: &str) -> Option<Hit<'f>> {
        let classes = self.classes();
        let imported = self.view().target(module_qn, class);
        let owner = imported.map_or_else(|| joined(module_qn, class), str::to_owned);
        if !self.view().is_class(&owner)
            || self.view().contains(&joined(&owner, member))
            || classes.may_come_from_outside(&owner, member)
        {
            return None;
        }
        classes.method(&owner, member)
    }

    /// `_follow_python_runtime_export`: where a name leads once every module
    /// has run.
    fn lead(&self, name: &str) -> String {
        let linked = self.view().linked;
        let registry = &linked.index.registry;
        linked.tables.follow(name, registry, Rules::Runtime)
    }

    /// `_python_imported_call`: the definition `member` of what an import
    /// names.
    fn member_of_import(&self, target: &str, member: &str) -> Option<Hit<'f>> {
        let tables = &self.view().linked.tables;
        let led = (!tables.has_run(target)).then(|| self.lead(target));
        let led = led.filter(|led| tables.has_run(led));
        let owner = led.as_deref().unwrap_or(target);
        self.classes().hit(self.lead(&joined(owner, member)))
    }

    /// `_resolve_multi_part_call`.
    fn member_of_parts(&self, parts: &[&str], site: &Site<'_>) -> Option<Hit<'f>> {
        let (head, rest) = site.name.split_once(DOT)?;
        let imported = self.view().target(site.module_qn, head);
        let found = imported.and_then(|target| self.import_qualified(target, rest, parts));
        if found.is_some() {
            return found;
        }
        // `_typed_local_method`. A field's own type is not known here.
        let class = self.class_of_type(site.types.get(head)?, site.module_qn)?;
        self.named_member(&class, rest)
    }

    /// `_import_qualified_method`: what the rest of a name leads to from what
    /// its first part imports; `import a.b` binds `a` to `a.b`, so of
    /// `a.b.run` the parts it ends in do not count twice.
    fn import_qualified(&self, target: &str, rest: &str, parts: &[&str]) -> Option<Hit<'f>> {
        let classes = self.classes();
        if let Some(found) = classes.hit(self.lead(&joined(target, rest))) {
            return Some(found);
        }
        let dot = DOT.to_string();
        let mut cuts = (2..parts.len()).rev();
        cuts.find_map(|cut| {
            let tail = parts[..cut].join(&dot);
            let before = target.strip_suffix(tail.as_str())?;
            let is_whole = before.is_empty() || before.ends_with(DOT);
            let rest = parts[cut..].join(&dot);
            is_whole
                .then(|| classes.hit(self.lead(&joined(target, &rest))))
                .flatten()
        })
    }

    // By what a name of a module holds.

    /// `_python_module_var_call`: what a call of a module's variable, or of
    /// one a module that is imported has, runs.
    pub fn held_by_variable(&self, site: &Site<'_>) -> Option<Hit<'f>> {
        let (head, rest) = head_and_rest(site.name);
        if site.types.contains_key(head) || rest.is_some_and(|rest| rest.contains(DOT)) {
            return None;
        }
        let imported = self.view().target(site.module_qn, head);
        let (owner, name) = match (imported, rest) {
            (None, None) => (site.module_qn, head),
            (None, Some(_)) => return None,
            (Some(target), Some(member)) => (target, member),
            (Some(target), None) => target.rsplit_once(DOT).unwrap_or(("", target)),
        };
        let found = self.held_callable(name, owner, &mut Vec::new())?;
        match found {
            Called::Definition(hit) => Some(hit),
            Called::Instance(class) => {
                let found = self.classes().member(&class, CALL_METHOD);
                if found.is_none() {
                    self.awaits_call.set(true);
                }
                found
            }
        }
    }

    /// `_python_held_callable`; `seen`: the names it was asked through.
    fn held_callable(
        &self,
        name: &str,
        module_qn: &str,
        seen: &mut Vec<(String, String)>,
    ) -> Option<Called<'f>> {
        let names = self.names_in(module_qn);
        let held = names.get(name)?;
        let key = (module_qn.to_owned(), name.to_owned());
        if seen.contains(&key) {
            return None;
        }
        seen.push(key);
        match held {
            // What a package's own name holds may be a module of it.
            Holds::Alias(_) if self.callees.imports.project().is_package(module_qn) => None,
            Holds::Alias(source) => self.named_callable(source, module_qn, seen),
            Holds::Instance(source) => match self.named_callable(source, module_qn, seen)? {
                Called::Definition(made_by) if made_by.is(Label::Class) => {
                    Some(Called::Instance(made_by.qualified_name))
                }
                _ => None,
            },
            Holds::Definition | Holds::Import | Holds::Package | Holds::Unknown => None,
        }
    }

    /// `_python_named_callable`: the function or the class that `written`
    /// names in the module.
    fn named_callable(
        &self,
        written: &str,
        module_qn: &str,
        seen: &mut Vec<(String, String)>,
    ) -> Option<Called<'f>> {
        let (head, rest) = head_and_rest(written);
        let rest = rest.filter(|rest| !rest.is_empty());
        let names = self.names_in(module_qn);
        let target = match names.get(head)? {
            Holds::Unknown => return None,
            Holds::Import | Holds::Package => {
                let imported = self.view().target(module_qn, head)?;
                rest.map_or_else(|| imported.to_owned(), |rest| joined(imported, rest))
            }
            _ if rest.is_some() => return None,
            Holds::Definition => joined(module_qn, head),
            Holds::Alias(_) | Holds::Instance(_) => {
                return self.held_callable(head, module_qn, seen);
            }
        };
        let (owner, name) = target.rsplit_once(DOT).unwrap_or(("", &target));
        let hit = self.classes().hit(target.clone());
        let kept = self.names_in(owner);
        let is_rebound = kept
            .get(name)
            .is_some_and(|kept| *kept != Holds::Definition);
        match hit {
            Some(hit) if !is_rebound => {
                let is_callable = hit.is(Label::Function) || hit.is(Label::Class);
                is_callable.then_some(Called::Definition(hit))
            }
            _ => self.held_callable(name, owner, seen),
        }
    }
}

/// What a module's variable holds that can be called.
enum Called<'f> {
    Definition(Hit<'f>),
    /// An instance of the class.
    Instance(String),
}
