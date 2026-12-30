//! Names as numbers: a file's variables and the classes they hold are asked
//! for many times over, and a scope takes a copy of the types around it, so
//! the walks that follow them keep each text once and copy its number.

use std::cell::RefCell;
use std::collections::{HashMap, HashSet};
use std::rc::Rc;

/// A text `Names` keeps.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct Name(usize);

/// The empty text, first in every table: as a variable's class, that of one
/// known to hold no class the walk can name.
pub const UNKNOWN: Name = Name(0);

pub type NameSet = HashSet<Name>;
/// The class each variable of a scope holds, `UNKNOWN` for one that hides
/// what is around it; one absent is no variable the walk has seen.
pub type Env = HashMap<Name, Name>;

/// The texts met so far, each under its number.
pub struct Names {
    numbers: RefCell<HashMap<Rc<str>, Name>>,
    texts: RefCell<Vec<Rc<str>>>,
}

impl Names {
    pub fn new() -> Names {
        let empty: Rc<str> = Rc::from("");
        Names {
            numbers: RefCell::new(HashMap::from([(Rc::clone(&empty), UNKNOWN)])),
            texts: RefCell::new(vec![empty]),
        }
    }

    /// The number of `text`, a new one for a text not met before.
    pub fn of(&self, text: &str) -> Name {
        if let Some(known) = self.numbers.borrow().get(text) {
            return *known;
        }
        let mut texts = self.texts.borrow_mut();
        let made = Name(texts.len());
        let text: Rc<str> = Rc::from(text);
        texts.push(Rc::clone(&text));
        self.numbers.borrow_mut().insert(text, made);
        made
    }

    pub fn text(&self, name: Name) -> Rc<str> {
        Rc::clone(&self.texts.borrow()[name.0])
    }
}
