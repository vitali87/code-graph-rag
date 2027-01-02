//! What functions return and members are, asked while another such question is
//! being answered (`codebase_rag/parsers/py/answers.py`, which explains it).
//!
//! A question may lead back to itself: `f` returns what `g` gives, `g` what
//! `f` does. Those of such a circle are answered together, from the least of
//! them, round after round until no answer changes, so an answer does not
//! depend on who asked first. And each leads to the next through many calls:
//! past `MAX_NESTED` of them the stack is unwound (`PutOff`) and the last one
//! answered first.

use std::cell::{Cell, RefCell};
use std::collections::hash_map::RandomState;
use std::collections::{BTreeMap, BTreeSet, HashMap, HashSet};
use std::hash::BuildHasher;
use std::rc::Rc;
use std::sync::{Arc, Mutex, PoisonError};

use super::infer::{Infer, Work};
use super::Types;

const MAX_NESTED: usize = 12;
const SHARDS: usize = 64;

/// Unwinds the stack to where the first question was asked.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct PutOff;

pub type Answered<T> = Result<T, PutOff>;

/// What a question is about. The kinds stand in the order Python compares
/// their names in, which decides where a circle is asked from.
#[derive(Debug, Clone, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub enum Key {
    /// The `self.x = ...` writes of a class, or of a whole module.
    Assigned {
        module_qn: String,
        kind: &'static str,
        start: usize,
        end: usize,
    },
    Fixture {
        qualified_name: String,
        span: (usize, usize),
        /// Where the one who asks looks its fixtures up, and the names it
        /// gives values to itself.
        seen: Vec<String>,
    },
    Function(String),
    /// A class's attributes, its bases' too.
    Members(String),
    Method(String),
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Answer {
    Unknown,
    Type(String),
    Types(Arc<Types>),
}

impl Answer {
    pub fn of(found: Option<String>) -> Self {
        found.map_or(Answer::Unknown, Answer::Type)
    }

    pub fn of_types(found: Types) -> Self {
        Answer::Types(Arc::new(found))
    }

    /// `_joined`: an answer with what a later round adds to it.
    fn joined(before: &Answer, now: &Answer) -> Answer {
        match (before, now) {
            (Answer::Types(before), Answer::Types(now)) => {
                let mut joined = Types::clone(now);
                for (name, known) in before.iter() {
                    if !known.is_empty() || !joined.contains_key(name) {
                        joined.insert(name.clone(), known.clone());
                    }
                }
                Answer::of_types(joined)
            }
            (Answer::Unknown, now) => now.clone(),
            _ => before.clone(),
        }
    }
}

/// The answers that are final, for every worker of a run.
pub struct Kept {
    hasher: RandomState,
    shards: Vec<Mutex<HashMap<Key, Answer>>>,
}

impl Default for Kept {
    fn default() -> Self {
        Kept {
            hasher: RandomState::new(),
            shards: (0..SHARDS).map(|_| Mutex::default()).collect(),
        }
    }
}

impl Kept {
    fn with<R>(&self, key: &Key, read: impl FnOnce(&mut HashMap<Key, Answer>) -> R) -> R {
        let shard = self.hasher.hash_one(key) % SHARDS as u64;
        let shard = &self.shards[shard as usize];
        read(&mut shard.lock().unwrap_or_else(PoisonError::into_inner))
    }

    fn get(&self, key: &Key) -> Option<Answer> {
        self.with(key, |answers| answers.get(key).cloned())
    }

    fn has(&self, key: &Key) -> bool {
        self.with(key, |answers| answers.contains_key(key))
    }

    fn keep(&self, key: &Key, answer: Answer) {
        self.with(key, |answers| answers.insert(key.clone(), answer));
    }
}

/// A question without a final answer (`_Question`).
struct Question<'f> {
    key: Rc<Key>,
    work: Work<'f>,
    /// Its turn among those without a final answer, and the first turn its
    /// own answer leans on: an earlier one than its own began the circle.
    number: usize,
    lowest: Cell<usize>,
    /// Its place among the open ones, and how many waited before it, which are
    /// none of its circle.
    place: usize,
    waiting_from: usize,
    answer: RefCell<Answer>,
    /// Those without a final answer it asked.
    asked: RefCell<BTreeSet<Rc<Key>>>,
    texts: RefCell<HashSet<String>>,
    circle: Circle,
}

/// Of the first question of a circle (`_Question`): how many the circle had
/// when its rounds began, who is still to be asked in this round and what
/// those asked have answered, and who asked each.
#[derive(Default)]
struct Circle {
    len: Cell<usize>,
    due: RefCell<Vec<Rc<Key>>>,
    heard: RefCell<Vec<(Rc<Key>, Answer)>>,
    askers: RefCell<BTreeMap<Rc<Key>, BTreeSet<Rc<Key>>>>,
}

/// The questions one worker has open and what it knows of them (`Answers`).
#[derive(Default)]
pub struct Questions<'f> {
    /// Asked and being answered, each by the one before it.
    open: RefCell<Vec<Rc<Question<'f>>>>,
    /// Answered as far as an open one's answer allows.
    waiting: RefCell<Vec<Rc<Question<'f>>>>,
    /// The open and the waiting ones.
    asked: RefCell<HashMap<Rc<Key>, Rc<Question<'f>>>>,
    nested: Cell<usize>,
    texts: RefCell<HashSet<String>>,
}

impl<'f> Questions<'f> {
    fn known(&self, key: &Rc<Key>) -> Option<Rc<Question<'f>>> {
        self.asked.borrow().get(key).cloned()
    }

    fn open_with(&self, key: Rc<Key>, work: Work<'f>) -> Rc<Question<'f>> {
        let number = self.asked.borrow().len();
        let question = Rc::new(Question {
            key: Rc::clone(&key),
            work,
            number,
            lowest: Cell::new(number),
            place: self.open.borrow().len(),
            waiting_from: self.waiting.borrow().len(),
            answer: RefCell::new(Answer::Unknown),
            asked: RefCell::default(),
            texts: RefCell::default(),
            circle: Circle::default(),
        });
        self.asked.borrow_mut().insert(key, Rc::clone(&question));
        self.open.borrow_mut().push(Rc::clone(&question));
        question
    }

    fn lean(&self, on: &Question<'f>) {
        if let Some(asker) = self.open.borrow().last() {
            asker.asked.borrow_mut().insert(Rc::clone(&on.key));
            asker.lowest.set(asker.lowest.get().min(on.lowest.get()));
        }
    }

    /// The questions of the circle `first` began, itself last.
    fn members(&self, first: &Rc<Question<'f>>) -> Vec<Rc<Question<'f>>> {
        let waiting = self.waiting.borrow();
        let waiting = waiting[first.waiting_from..].iter();
        waiting.chain([first]).cloned().collect()
    }

    /// `_told`: those to ask in the next round: whoever asked for an answer
    /// that this one changed, and has none that stays.
    fn told(&self, first: &Question<'f>) -> Vec<Rc<Key>> {
        let mut told: BTreeSet<Rc<Key>> = BTreeSet::new();
        let askers = first.circle.askers.borrow();
        for (key, answer) in first.circle.heard.take() {
            let Some(member) = self.known(&key) else {
                continue;
            };
            let joined = Answer::joined(&member.answer.borrow(), &answer);
            if joined != *member.answer.borrow() {
                member.answer.replace(joined);
                told.extend(askers.get(&key).into_iter().flatten().cloned());
            }
        }
        let is_open = |key: &Rc<Key>| {
            let member = self.known(key);
            member.is_some_and(|member| !matches!(*member.answer.borrow(), Answer::Type(_)))
        };
        told.into_iter().filter(is_open).collect()
    }

    /// `_forget`: drop a question whose answer is to be asked from another,
    /// and what leaned on it.
    fn forget(&self, question: &Question<'f>) {
        let open = self.open.borrow_mut().split_off(question.place);
        let waiting = self.waiting.borrow_mut().split_off(question.waiting_from);
        for member in open.into_iter().chain(waiting) {
            self.asked.borrow_mut().remove(&member.key);
        }
    }

    fn close(&self, question: &Rc<Question<'f>>, kept: &Kept) {
        self.open.borrow_mut().truncate(question.place);
        if question.lowest.get() < question.number {
            self.waiting.borrow_mut().push(Rc::clone(question));
            self.lean(question);
            return;
        }
        let waiting = self.waiting.borrow_mut().split_off(question.waiting_from);
        for member in waiting.iter().chain([question]) {
            self.asked.borrow_mut().remove(&member.key);
            kept.keep(&member.key, member.answer.borrow().clone());
        }
    }

    /// What `read` gives with `text` among the texts the question being
    /// answered is reading; None where it is there already: a name typed from
    /// a text that has the name again is no reason to give up elsewhere.
    pub fn reading<T>(
        &self,
        text: String,
        read: impl FnOnce() -> Answered<Option<T>>,
    ) -> Answered<Option<T>> {
        let asker = self.open.borrow().last().cloned();
        let texts = asker.as_ref().map_or(&self.texts, |asker| &asker.texts);
        if !texts.borrow_mut().insert(text.clone()) {
            return Ok(None);
        }
        let found = read();
        texts.borrow_mut().remove(&text);
        found
    }
}

impl<'f> Infer<'f> {
    /// `type_of`.
    pub fn type_of(&self, work: Work<'f>) -> Answered<Option<String>> {
        Ok(match self.ask(work)? {
            Answer::Type(found) => Some(found),
            _ => None,
        })
    }

    /// `types_of`: the types by name; an empty one is of a name known to have
    /// several.
    pub fn types_of(&self, work: Work<'f>) -> Answered<Arc<Types>> {
        Ok(match self.ask(work)? {
            Answer::Types(found) => found,
            _ => Arc::default(),
        })
    }

    fn ask(&self, work: Work<'f>) -> Answered<Answer> {
        let (questions, kept) = (&self.questions, &self.view.kept);
        let key = work.key();
        if let Some(known) = kept.get(&key) {
            return Ok(known);
        }
        let key = Rc::new(key);
        let mut wanted = vec![(Rc::clone(&key), work)];
        while let Some((next, work)) = wanted.last() {
            if questions.known(next).is_some() || kept.has(next) {
                wanted.pop();
                continue;
            }
            let question = questions.open_with(Rc::clone(next), work.clone());
            match questions.nested.get() {
                0 => self.answer_open_ones(),
                MAX_NESTED => return Err(PutOff),
                _ => wanted.extend(self.answer(&question)?),
            }
        }
        if let Some(known) = questions.known(&key) {
            questions.lean(&known);
            let answer = known.answer.borrow().clone();
            return Ok(answer);
        }
        Ok(kept.get(&key).unwrap_or(Answer::Unknown))
    }

    fn answer_open_ones(&self) {
        let last = || self.questions.open.borrow().last().cloned();
        while let Some(question) = last() {
            if let Ok(Some((key, work))) = self.answer(&question) {
                self.questions.open_with(key, work);
            }
        }
    }

    /// Answers the last open question, or drops it and says which one to
    /// answer before it.
    fn answer(&self, question: &Rc<Question<'f>>) -> Answered<Option<(Rc<Key>, Work<'f>)>> {
        let nested = &self.questions.nested;
        nested.set(nested.get() + 1);
        let least = self.answered(question);
        nested.set(nested.get() - 1);
        if let Some(least) = least? {
            self.questions.forget(question);
            return Ok(Some((Rc::clone(&least.key), least.work.clone())));
        }
        self.questions.close(question, &self.view.kept);
        Ok(None)
    }

    fn answered(&self, question: &Rc<Question<'f>>) -> Answered<Option<Rc<Question<'f>>>> {
        if question.circle.len.get() == 0 {
            let answer = self.work(&question.work)?;
            question.answer.replace(answer);
            if question.asked.borrow().is_empty() {
                return Ok(None);
            }
        }
        self.go_round(question)
    }

    /// Answers the circle `first` began, unless it began before that, and
    /// returns the question the circle is to be asked from where that is
    /// another one.
    ///
    /// Called again from its top after a question of the circle put one off,
    /// so all it has done is with `first`.
    fn go_round(&self, first: &Rc<Question<'f>>) -> Answered<Option<Rc<Question<'f>>>> {
        let circle = &first.circle;
        while first.lowest.get() == first.number {
            let members = self.questions.members(first);
            if circle.len.get() != members.len() {
                // New, or an answer led one of them to a question that leans
                // on the circle too: from the start, with that one in it.
                let least = members.iter().min_by(|one, other| one.key.cmp(&other.key));
                if let Some(least) = least.filter(|least| !Rc::ptr_eq(least, first)) {
                    return Ok(Some(Rc::clone(least)));
                }
                circle.len.set(members.len());
                circle.heard.take();
                circle.askers.take();
                for member in &members {
                    member.answer.replace(Answer::Unknown);
                }
                let keys = members.iter().map(|member| Rc::clone(&member.key));
                circle.due.replace(keys.collect());
            }
            self.ask_round(first)?;
            if circle.len.get() == self.questions.members(first).len() {
                let told = self.questions.told(first);
                if told.is_empty() {
                    break;
                }
                circle.due.replace(told);
            }
        }
        Ok(None)
    }

    /// Asks whoever is due. One leaves the list only once it answered: a
    /// question put off meanwhile unwinds this too.
    fn ask_round(&self, first: &Rc<Question<'f>>) -> Answered<()> {
        let circle = &first.circle;
        loop {
            let member = circle.due.borrow().last().cloned();
            let Some(key) = member else {
                return Ok(());
            };
            if let Some(member) = self.questions.known(&key) {
                first.asked.take();
                let answer = self.work(&member.work)?;
                circle.heard.borrow_mut().push((Rc::clone(&key), answer));
                let mut askers = circle.askers.borrow_mut();
                for asked in first.asked.borrow().iter() {
                    let askers = askers.entry(Rc::clone(asked)).or_default();
                    askers.insert(Rc::clone(&key));
                }
            }
            circle.due.borrow_mut().pop();
        }
    }
}
