//! The types of a function's variables (`build_local_variable_type_map` in
//! `codebase_rag/parsers/py/type_inference.py`).

use super::aliases::local_aliases;
use super::answers::Answered;
use super::infer::Infer;
use super::receivers::{rebinds, receiver};
use super::returns::CLS;
use super::syntax_node::Syn;
use super::Types;

const CLS_PREFIX: &str = "cls.";

impl<'f> Infer<'f> {
    /// The type of each variable of `caller` that is known, and of the
    /// attributes of those that are a class of the project, by their names as
    /// they are written. `class` is the class whose method it is.
    pub fn variable_types(
        &self,
        caller: Syn<'f>,
        module_qn: &str,
        class: Option<&str>,
    ) -> Answered<Types> {
        let mut types = self.parameter_types(caller, module_qn);
        let fixtures = self.fixtures_of(caller, module_qn);
        for (name, class) in self.parameters_by_name(caller, module_qn) {
            if !fixtures.takes(&name) {
                types.insert(name, class);
            }
        }
        // `_seed_fixture_types`.
        for (name, found) in self.injected_types(&fixtures)? {
            if !types.contains_key(&name) && !rebinds(caller, &name) {
                types.insert(name, found);
            }
        }
        // The receiver is the class around it while the body is read, so that
        // `w = self.parse()` types `w`; what is called on it directly is
        // resolved by itself, which an entry for it here would get ahead of.
        let class = class.filter(|class| !class.is_empty());
        let seeded = class.and_then(|class| Some((receiver(caller)?, class)));
        let seeded = seeded.filter(|(name, _)| !types.contains_key(*name));
        if let Some((name, class)) = seeded {
            types.insert(name.to_owned(), class.to_owned());
        }

        let found = self.traverse(caller, &mut types, module_qn)?;
        self.type_instance(caller, &mut types, module_qn)?;
        // A loop over an attribute types its variable only now.
        self.type_comprehensions(caller, &found.comprehensions, &mut types, module_qn)?;
        for statement in &found.loops {
            self.type_loop(*statement, &mut types, module_qn)?;
        }
        // Those write the map without the rule of the last binding.
        found.decisions.apply(&mut types);
        // An earlier `t = other` must not type a name again that a decision
        // left without a type.
        let mut aliases = local_aliases(caller);
        aliases.retain(|alias| !found.decisions.types.contains_key(&alias.local));
        self.expand_chains(&mut types, &aliases, module_qn)?;

        if let Some((name, class)) = seeded {
            if types.get(name).is_some_and(|held| held == class) {
                types.remove(name);
            }
            if name == CLS {
                types.retain(|held, _| !held.starts_with(CLS_PREFIX));
            }
        }
        Ok(types)
    }
}
