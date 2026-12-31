//! What a call calls, once what its name resolves to is checked against
//! what the call site says (`_resolve_call_callee` and `_judge_js_callee` in
//! `call_processor.py`): a name binds `recv.run()` to the one visible class
//! with a `run`, or to the class `recv` is named after, and both are
//! guesses. The receiver's declaration can prove one, name another class's
//! member instead, or show that the project defines none of them.

use std::borrow::Cow;

use tree_sitter::Node;

use super::nodes::{field_name, field_text, name_of, receiver_operand, DOT};
use super::receivers::{awaited_receiver, is_global_value, Scene, GLOBAL_THIS};
use super::resolver::{holder_of, Resolved, Resolver, Verdict};
use super::scopes::bound_by_callable;
use super::types::{member_of, Types};
use crate::engine::js_ts::syntax as sx;
use crate::engine::merge::registry::last_part;
use crate::engine::merge::Label;

/// A call as its caller writes it: the name it calls, None for one that has
/// none, and what that resolves to.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct Callee {
    pub name: Option<String>,
    pub resolved: Resolved,
}

impl<'t> Resolver<'_, 't> {
    /// What a call of the caller calls; None when a re-export lookup gave up
    /// on the way.
    pub fn callee(&self, scene: &Scene<'_, 't>, call: Node<'t>) -> Option<Callee> {
        self.typer.gave_up();
        let Some(name) = self.typer.call_name(call) else {
            return (!self.typer.gave_up()).then(Callee::default);
        };
        let types = self.types_at(scene, call, &name);
        let found = self.target(scene.site(&name, &types, call.start_byte()));
        let judged = self.judged(scene, call, &name, found);
        Some(Callee {
            resolved: self.answer(judged)?,
            name: Some(name),
        })
    }

    /// `_call_var_types_for_node`: the types a call's name is resolved with:
    /// the caller's, its receiver's as it is where the call stands.
    pub(super) fn types_at<'q>(
        &self,
        scene: &Scene<'q, 't>,
        call: Node<'t>,
        name: &str,
    ) -> Cow<'q, Types> {
        let mut types = Cow::Borrowed(scene.types);
        if let Some((head, _)) = name.split_once(DOT) {
            // `nodes[0].render()` reads `nodes`.
            let base = head.split('[').next().unwrap_or(head);
            match scene.type_at(base, call.start_byte()) {
                None => {}
                // Nothing can type it here, whatever types it elsewhere.
                Some("") => set(&mut types, base, None),
                Some(held) => set(&mut types, base, Some(held)),
            }
        }
        let is_cast = call
            .child_by_field_name(sx::FIELD_FUNCTION)
            .filter(|callee| callee.kind() == sx::MEMBER_EXPRESSION)
            .is_some_and(|callee| self.typer.cast_call_name(callee).is_some());
        if let Some((class, _)) = name.rsplit_once(DOT).filter(|_| is_cast) {
            // `(s as Real).run()` is on an instance of the type `Real`, never
            // on a variable of that name.
            match class.split_once(DOT) {
                None => set(&mut types, class, Some(class)),
                Some((root, _)) => set(&mut types, root, None),
            }
        }
        types
    }

    /// `_judge_js_callee`.
    pub(super) fn judged(
        &self,
        scene: &Scene<'_, 't>,
        call: Node<'t>,
        name: &str,
        found: Option<String>,
    ) -> Option<String> {
        let dots = name.matches(DOT).count();
        let callee = call.child_by_field_name(sx::FIELD_FUNCTION);
        if let Some(callee) = callee {
            let is_cast = dots >= 2 && self.typer.cast_call_name(callee).is_some();
            // A cast to `ns.Child` names the instance's type; a plain
            // `ns.Child.run()` still names the class.
            let owner = is_cast
                .then(|| self.namespaced_class(holder_of(name)))
                .flatten();
            if let Some(owner) = owner {
                self.guess(Verdict::Exact);
                return self.typer.instance_member(&owner, last_part(name));
            }
            if let Some(awaited) = awaited_receiver(callee) {
                let owner = self.awaited_class(scene, awaited)?;
                return self.declared_member(&owner, callee);
            }
        }
        if dots == 1 && self.reads_hidden_class(scene, call, name, found.as_deref()) {
            // The class of the name is a guess until the declaration of the
            // nearer value says what it holds.
            self.guess(Verdict::ReceiverName);
        }
        if *self.verdict.borrow() == Verdict::Exact {
            return found;
        }
        self.judged_guess(scene, call, name, found)
    }

    /// `_js_qualified_class`: the class `ns.Child` names by an import.
    pub(super) fn namespaced_class(&self, name: &str) -> Option<String> {
        let (root, path) = name.split_once(DOT)?;
        let named = member_of(self.imported(root)?, path);
        self.typer
            .reexported(&named, false)
            .filter(|owner| self.view().label(owner) == Some(Label::Class))
    }

    /// `_js_hidden_class_receiver`: whether `Api.load()` reads a parameter or
    /// a local of the name the found class has.
    fn reads_hidden_class(
        &self,
        scene: &Scene<'_, 't>,
        call: Node<'t>,
        name: &str,
        found: Option<&str>,
    ) -> bool {
        let head = holder_of(name);
        let imported = self.imported(head);
        let owner = imported.map_or_else(
            || Cow::Owned(member_of(self.module_qn(), head)),
            Cow::Borrowed,
        );
        let is_of_owner = match found {
            Some(found) => holder_of(found) == owner.as_str(),
            // A parameter can already have hidden the import. What it is
            // declared as still gets a chance to answer.
            None => imported.is_some() && self.introductions.is_parameter(scene.node, head),
        };
        if !is_of_owner || self.view().label(&owner) != Some(Label::Class) {
            return false;
        }
        call.child_by_field_name(sx::FIELD_FUNCTION)
            .filter(|callee| callee.kind() == sx::MEMBER_EXPRESSION)
            .and_then(|callee| receiver_operand(callee.child_by_field_name(sx::FIELD_OBJECT)))
            .filter(|receiver| receiver.kind() == sx::IDENTIFIER)
            .is_some_and(|receiver| {
                let own = self.own_class_expression(receiver, head);
                bound_by_callable(self.typer.file, receiver, head, own)
            })
    }

    /// `_js_own_named_class`: the class expression around a receiver that
    /// binds the name to the class the module knows by it:
    /// `const Api = class Api { .. }` at top level.
    fn own_class_expression(&self, receiver: Node<'t>, name: &str) -> Option<Node<'t>> {
        let (file, source) = (self.typer.file, self.typer.source());
        let is_named =
            |node: Node<'t>| field_text(node, sx::FIELD_NAME, source).as_deref() == Some(name);
        let mut current = file.parent(receiver);
        while let Some(here) = current.filter(|here| here.kind() != sx::CLASS || !is_named(*here)) {
            current = file.parent(here);
        }
        let class = current?;
        let declarator = file.parent(class).filter(|declarator| {
            declarator.kind() == sx::VARIABLE_DECLARATOR && is_named(*declarator)
        })?;
        let mut holder = file.parent(file.parent(declarator)?)?;
        if holder.kind() == sx::EXPORT_STATEMENT {
            holder = file.parent(holder)?;
        }
        file.parent(holder).is_none().then_some(class)
    }

    /// `_judge_js_member_pick`: a guess, judged by what the receiver is
    /// declared as.
    fn judged_guess(
        &self,
        scene: &Scene<'_, 't>,
        call: Node<'t>,
        name: &str,
        found: Option<String>,
    ) -> Option<String> {
        let Some(callee) = self.typer.member_callee(call) else {
            return found;
        };
        let receiver = callee.child_by_field_name(sx::FIELD_OBJECT);
        if self.is_of_global_value(scene, name, receiver) {
            return None;
        }
        let Some(declared) = self.declaration(scene, receiver) else {
            let member = receiver.and_then(|receiver| self.imported_static(receiver, callee));
            if member.is_some() {
                self.guess(Verdict::Exact);
                return member;
            }
            return found;
        };
        if declared.is_foreign {
            return None;
        }
        let class = self.typer.reexported(&declared.name, false)?;
        if declared.from_chain {
            let member = field_name(callee, sx::FIELD_PROPERTY, self.typer.source())
                .and_then(|member| self.typer.member(&class, &member))
                .filter(|member| self.runs(&class, member));
            if member.is_some() {
                self.guess(Verdict::Exact);
                return member;
            }
        }
        if found.as_ref().is_some_and(|found| self.runs(&class, found)) {
            self.guess(Verdict::Exact);
            return found;
        }
        let member = self.declared_member(&class, callee);
        if member.is_some() {
            return member;
        }
        // The declaration brings its class into view for this receiver, as
        // an import of it would.
        let only = self.only_member(name, Some(&class))?;
        if self.runs(&class, &only) {
            self.guess(Verdict::Exact);
        }
        Some(only)
    }

    /// `_is_js_global_member`: whether the receiver is a builtin value read
    /// off the global object, `globalThis.console`.
    fn is_of_global_value(
        &self,
        scene: &Scene<'_, 't>,
        name: &str,
        receiver: Option<Node<'t>>,
    ) -> bool {
        if name.split_once(DOT).map(|(head, _)| head) != Some(GLOBAL_THIS) {
            return false;
        }
        receiver
            .filter(|receiver| {
                receiver.kind() == sx::MEMBER_EXPRESSION
                    && field_text(*receiver, sx::FIELD_PROPERTY, self.typer.source())
                        .is_some_and(|member| is_global_value(&member))
            })
            .and_then(|receiver| receiver.child_by_field_name(sx::FIELD_OBJECT))
            .filter(|root| root.kind() == sx::IDENTIFIER)
            .and_then(|root| self.name_declaration(scene, root))
            .is_some_and(|declared| declared.is_foreign)
    }

    /// `_js_imported_static_target`: the static method a class read by its
    /// import has: a barrel re-exports the class, not each method.
    fn imported_static(&self, receiver: Node<'t>, callee: Node<'t>) -> Option<String> {
        let typer = self.typer;
        if receiver.kind() != sx::IDENTIFIER {
            return None;
        }
        let name = name_of(receiver, typer.source())?;
        self.imported(&name)?;
        let is_nearer = self.view().binds_whole_module(self.module_qn(), &name)
            || typer.is_hidden(receiver, &name)
            || super::intros::introduction_at(typer.file, receiver, &name).is_some();
        if is_nearer {
            return None;
        }
        let owner = self.class_written(&name, Some(receiver.start_byte()))?;
        let method = field_name(callee, sx::FIELD_PROPERTY, typer.source())?;
        typer.static_member_target(&owner, &method)
    }

    /// `_js_class_owns`: whether the definition is what the class's instances
    /// run: an instance member of the class, or of a base that no nearer
    /// class hides.
    fn runs(&self, class: &str, found: &str) -> bool {
        let (owner, method) = (holder_of(found), last_part(found));
        for ancestor in self.view().lineage(class) {
            if ancestor == owner {
                return !self.is_static_alone(owner, method);
            }
            if self.hides(ancestor, method) {
                return false;
            }
        }
        false
    }

    /// `_js_hides_instance_member`: whether the class declares the member
    /// for its instances, a base's hidden: as anything TypeScript reads as
    /// the class's own, or outside its body, as a merged interface does.
    fn hides(&self, class: &str, method: &str) -> bool {
        let is_registered = self.view().is_registered(&member_of(class, method));
        match self.typer.declared_sides(class, method) {
            Some(sides) => sides.instance || (is_registered && !sides.is_static),
            None => is_registered,
        }
    }

    /// `_js_declares_static_member`: whether the class's member of the name
    /// may be its static one, which no instance reaches.
    fn is_static_alone(&self, class: &str, method: &str) -> bool {
        self.typer
            .declared_sides(class, method)
            .is_some_and(|sides| {
                sides.is_static
                    && (!sides.instance || self.typer.static_member_target(class, method).is_some())
            })
    }

    /// `_js_declared_instance_member`: what an instance of the class runs of
    /// the member the callee names.
    pub(super) fn declared_member(&self, class: &str, callee: Node<'t>) -> Option<String> {
        if !matches!(
            self.view().label(class),
            Some(Label::Class | Label::Function)
        ) {
            return None;
        }
        let method = field_name(callee, sx::FIELD_PROPERTY, self.typer.source())?;
        let found = self
            .typer
            .instance_member(class, &method)
            .filter(|found| self.is_exposed(holder_of(found), &method))?;
        self.guess(Verdict::Exact);
        Some(found)
    }

    /// `_js_member_is_exposed`: whether a definition under the name is a
    /// member: what a constructor function holds without its prototype is a
    /// helper of its own.
    pub(super) fn is_exposed(&self, owner: &str, method: &str) -> bool {
        self.view().label(owner) == Some(Label::Class)
            || self.typer.is_prototype_member(owner, method)
    }
}

/// The types with a name typed otherwise, or no longer.
fn set(types: &mut Cow<'_, Types>, name: &str, held: Option<&str>) {
    if types.get(name).map(String::as_str) == held {
        return;
    }
    let types = types.to_mut();
    match held {
        Some(held) => {
            types.insert(name.to_owned(), held.to_owned());
        }
        None => {
            types.remove(name);
        }
    }
}
