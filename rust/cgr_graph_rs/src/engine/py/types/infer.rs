//! The inference as one file's calls are read by it: the project, the files
//! it has open, and the questions it is answering.

use std::cell::RefCell;
use std::collections::{HashMap, HashSet};
use std::rc::Rc;
use std::sync::Arc;

use super::answers::{Answer, Answered, Key, Questions};
use super::arena::Arena;
use super::files::{File, Files, Source};
use super::fixtures::{Fixture, Requester, Sight};
use super::parameters::Spelled;
use super::syntax_node::Syn;
use super::view::View;
use crate::engine::py::syntax as py;

/// How a question is answered.
#[derive(Clone)]
pub enum Work<'f> {
    /// What a class's methods, or a whole module, assign to `self`.
    Assigned {
        scope: Syn<'f>,
        module_qn: String,
    },
    /// What a fixture hands a function that looks its fixtures up in `sight`.
    Fixture {
        fixture: Arc<Fixture>,
        sight: Rc<Sight>,
    },
    /// What a function returns; its definition where its name does not say
    /// which one that is.
    Function {
        qualified_name: String,
        definition: Option<Syn<'f>>,
    },
    Members(String),
    Method(String),
}

impl Work<'_> {
    pub fn key(&self) -> Key {
        match self {
            Work::Assigned { scope, module_qn } => Key::Assigned {
                module_qn: module_qn.clone(),
                kind: if scope.is(py::MODULE) {
                    py::MODULE
                } else {
                    py::CLASS_DEFINITION
                },
                start: scope.start(),
                end: scope.end(),
            },
            Work::Fixture { fixture, sight } => Key::Fixture {
                qualified_name: fixture.qualified_name.clone(),
                span: fixture.span,
                seen: fixture.seen_from(sight),
            },
            Work::Function { qualified_name, .. } => Key::Function(qualified_name.clone()),
            Work::Members(class) => Key::Members(class.clone()),
            Work::Method(method) => Key::Method(method.clone()),
        }
    }
}

/// Keeps what the inference reads while one file's calls are read: declared
/// before it, so that it outlives what borrows from it.
#[derive(Default)]
pub struct Opened<'f> {
    sources: Arena<Arc<Source>>,
    files: Arena<File<'f>>,
}

/// `PythonTypeInferenceEngine`.
pub struct Infer<'f> {
    pub view: &'f View<'f>,
    pub(super) questions: Questions<'f>,
    files: Files<'f>,
    /// Each enum's members (`_enum_members`).
    pub(super) enum_members: RefCell<HashMap<String, Rc<HashSet<String>>>>,
    /// Each module's classes by their spelling (`_available_classes_cache`).
    pub(super) spelled: RefCell<HashMap<String, Rc<Spelled>>>,
    /// The fixture whose value is being read, and for whom.
    pub(super) requester: RefCell<Option<Requester>>,
}

impl<'f> Infer<'f> {
    pub fn new(view: &'f View<'f>, opened: &'f Opened<'f>) -> Self {
        Infer {
            view,
            questions: Questions::default(),
            files: Files::new(&view.store, &opened.sources, &opened.files),
            enum_members: RefCell::default(),
            spelled: RefCell::default(),
            requester: RefCell::default(),
        }
    }

    /// The Python file of the module `module_qn`; None for a module of
    /// another language, and for one that cannot be read.
    pub fn file(&self, module_qn: &str) -> Option<&'f File<'f>> {
        self.files.open(self.view.claim(module_qn)?)
    }

    /// `text`, which no file holds as it is, as a module of its own.
    pub fn parsed(&self, text: &str) -> Option<&'f File<'f>> {
        self.files.parsed(text)
    }

    /// Answer a question, which is no part of reading the fixture that led to
    /// it: one that is asked from several places has one answer.
    pub(super) fn work(&self, work: &Work<'f>) -> Answered<Answer> {
        let before = self.requester.take();
        let answer = self.answer_to(work);
        self.requester.replace(before);
        answer
    }

    fn answer_to(&self, work: &Work<'f>) -> Answered<Answer> {
        Ok(match work {
            Work::Assigned { scope, module_qn } if scope.is(py::MODULE) => {
                Answer::of_types(self.read_self_assignments(*scope, module_qn)?)
            }
            Work::Assigned { scope, module_qn } => {
                Answer::of_types(self.read_assigned_members(*scope, module_qn)?)
            }
            Work::Fixture { fixture, sight } => Answer::of(self.read_fixture(fixture, sight)?),
            Work::Function {
                qualified_name,
                definition,
            } => Answer::of(self.read_function_return(qualified_name, *definition)?),
            Work::Members(class) => Answer::of_types(self.read_members(class)?),
            Work::Method(method) => Answer::of(self.read_method_return(method)?),
        })
    }
}
