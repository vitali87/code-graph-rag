//! A def, a class or a module whose calls are read, with what is read of it
//! once for all of them (`_CallScanContext`).

use std::cell::{OnceCell, RefCell};
use std::collections::{HashMap, HashSet};
use std::rc::Rc;

use super::aliases::Factory;
use super::callbacks::Recorder;
use super::callers::RECEIVERS;
use super::elements::Scope;
use super::flow::{Binding, Flow, Kind, ISINSTANCE};
use super::resolver::Resolver;
use super::typed::{is_cast, CAST, CAST_MODULES, ENUMERATE, ITEMS, NEXT, VALUES, ZIP};
use crate::engine::generics::Generics;
use crate::engine::py::syntax as py;
use crate::engine::py::types::around::{binders_in, Binders};
use crate::engine::py::types::syntax_node::Syn;
use crate::engine::py::types::Types;

/// What only a place can give a type is written with one of these
/// (`needs_flow`).
const MARKERS: [&str; 7] = ["[", ISINSTANCE, ENUMERATE, ZIP, NEXT, ITEMS, VALUES];

/// `_python_parameter_name`.
fn named(parameter: Syn<'_>) -> Option<Syn<'_>> {
    match parameter.kind() {
        py::IDENTIFIER => Some(parameter),
        py::DEFAULT_PARAMETER | py::TYPED_DEFAULT_PARAMETER => {
            let name = parameter.field(py::FIELD_NAME);
            name.filter(|name| name.is(py::IDENTIFIER))
        }
        py::TYPED_PARAMETER => {
            let mut children = parameter.children().into_iter();
            children.find(|child| child.is(py::IDENTIFIER))
        }
        _ => None,
    }
}

/// `python_parameter_names`: the parameters that an argument is given to, so
/// without a method's receiver.
pub fn parameters(caller: Syn<'_>) -> Vec<String> {
    let list = caller.field(py::FIELD_PARAMETERS);
    let list = list.into_iter().flat_map(Syn::named).filter_map(named);
    let mut names = list.map(|name| name.text().into_owned()).peekable();
    names.next_if(|first| RECEIVERS.contains(&first.as_str()));
    names.collect()
}

pub struct Body<'f, 'r> {
    pub resolver: &'r Resolver<'f>,
    pub node: Syn<'f>,
    pub module_qn: &'r str,
    /// Its qualified name and its class's.
    pub name: Option<&'r str>,
    pub class: Option<&'r str>,
    /// The types of its variables.
    pub types: &'r Types,
    pub parameters: HashSet<String>,
    flow: OnceCell<Flow<'f>>,
    binders: OnceCell<HashMap<usize, Binders<'f>>>,
    annotated: OnceCell<Types>,
    needs_flow: OnceCell<bool>,
    /// The names of the caller that hold an instance of a generic.
    pub generics: OnceCell<Generics>,
    /// What the types of its containers are read from.
    pub scope: OnceCell<Scope<'f>>,
    pub(super) aliases: OnceCell<HashMap<String, String>>,
    pub(super) factories: OnceCell<HashMap<String, Factory>>,
    /// How often each name is written before a `=` in the caller's text.
    pub(super) assigned: RefCell<HashMap<String, usize>>,
    /// What each class body binds, by the body.
    pub(super) bound: RefCell<HashMap<usize, Rc<ClassBindings<'f>>>>,
    /// Where what it hands on is noted, for a caller that the whole run's
    /// callbacks are followed through.
    pub recorder: Option<Recorder<'r>>,
}

/// The nodes that bind each name of a class's body, or unbind it.
pub type ClassBindings<'f> = HashMap<String, Vec<Syn<'f>>>;

impl<'f, 'r> Body<'f, 'r> {
    pub fn new(
        resolver: &'r Resolver<'f>,
        node: Syn<'f>,
        module_qn: &'r str,
        name: Option<&'r str>,
        class: Option<&'r str>,
        types: &'r Types,
    ) -> Self {
        Body {
            resolver,
            node,
            module_qn,
            name,
            class,
            types,
            parameters: parameters(node).into_iter().collect(),
            flow: OnceCell::new(),
            binders: OnceCell::new(),
            annotated: OnceCell::new(),
            needs_flow: OnceCell::new(),
            generics: OnceCell::new(),
            scope: OnceCell::new(),
            aliases: OnceCell::new(),
            factories: OnceCell::new(),
            assigned: RefCell::default(),
            bound: RefCell::default(),
            recorder: None,
        }
    }

    pub fn flow(&self) -> &Flow<'f> {
        self.flow.get_or_init(|| Flow::new(self.node))
    }

    /// The comprehensions and the lambdas around `call`.
    pub fn binders(&self, call: Syn<'f>) -> Binders<'f> {
        let binders = self.binders.get_or_init(|| binders_in(self.node));
        binders
            .get(&call.id())
            .cloned()
            .unwrap_or_else(|| [].into())
    }

    /// Whether the caller binds `name`.
    pub fn binds(&self, name: &str) -> bool {
        self.resolver.binds(self.name, name)
    }

    /// `_binding_type`: the type that one binding of `name` gives it, where
    /// the other variables have `types`.
    pub fn binding_type(&self, binding: &Binding<'f>, name: &str, types: &Types) -> Option<String> {
        let infer = self.resolver.infer;
        let found = match binding.kind {
            Kind::Entry => {
                let annotated = || infer.annotated_parameters(self.node);
                self.annotated.get_or_init(annotated).get(name).cloned()
            }
            Kind::Assign => {
                let found = infer.expression_type(binding.value?, self.module_qn, types);
                found.ok().flatten()
            }
            Kind::Definition | Kind::Opaque => None,
        };
        found.filter(|found| !found.is_empty())
    }

    /// `needs_flow`: whether anything in the caller's text can type a name at
    /// one place. An alias hides how `cast` is spelled, but it is imported.
    pub fn can_type_by_place(&self) -> bool {
        *self.needs_flow.get_or_init(|| {
            let source = self.node.text();
            let tables = &self.resolver.view().linked.tables;
            let imports = tables.imports(self.module_qn);
            MARKERS.iter().any(|marker| source.contains(marker))
                || imports.iter().any(|(_, target)| {
                    is_cast(target) || CAST_MODULES.contains(&&**target) && source.contains(CAST)
                })
        })
    }
}
