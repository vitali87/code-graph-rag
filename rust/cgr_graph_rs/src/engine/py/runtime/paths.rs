//! What a module's names hold on each way through its statements, and how the
//! ways join (`RuntimePath`, `_merge_paths` in
//! `codebase_rag/parsers/python_runtime_exports.py`).
//!
//! Python copies a dict at every branch and keeps one for every statement an
//! exception may leave. Here a name and what it holds are numbers, so a copy
//! is a block of memory, and the ways that leave a block join as they come.

use std::collections::hash_map::Entry;
use std::collections::{BTreeSet, HashMap};
use std::hash::Hash;
use std::mem;

/// A star import binds `*module`, and `*?` stands for star imports no longer
/// known one by one (`cs.GLOB_ALL`, `OPAQUE_STAR`).
const STAR: char = '*';
const ANY_STAR: &str = "*?";
const DOT: char = '.';
/// The ways kept apart (`_MAX_LIVE_PATHS`).
const MOST_WAYS: usize = 16;

/// A name's number.
pub type Name = usize;

/// The module's names, each numbered as it is first met, and what they hold.
#[derive(Default)]
pub struct Names {
    texts: Vec<String>,
    stars: Vec<bool>,
    numbers: HashMap<String, Name>,
    /// Every name in its text's order.
    sorted: Vec<Name>,
    dotted: Table<(Option<usize>, String)>,
    late: Table<LateRead>,
    stamps: u64,
}

/// Values numbered by what they are, so equal ones have one number.
struct Table<T> {
    rows: Vec<T>,
    numbers: HashMap<T, usize>,
}

impl<T> Default for Table<T> {
    fn default() -> Self {
        Table {
            rows: Vec::new(),
            numbers: HashMap::new(),
        }
    }
}

impl<T: Clone + Eq + Hash> Table<T> {
    fn number(&mut self, row: T) -> usize {
        match self.numbers.entry(row) {
            Entry::Occupied(held) => *held.get(),
            Entry::Vacant(free) => {
                self.rows.push(free.key().clone());
                *free.insert(self.rows.len() - 1)
            }
        }
    }
}

/// A dotted name's number: a name and its attributes, each after the one
/// before it, so a chain of them costs one row each.
pub type Dotted = usize;

/// What a name holds.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum Held {
    /// A later write, a deletion or a branch leaves it unknown (`_UNKNOWN`).
    Unknown,
    /// What an import binds, or an attribute of it.
    Target(Dotted),
    /// What a name held that an earlier star import may have replaced: the
    /// number of a `LateRead`.
    Late(usize),
}

/// A name read where a star import may have bound it
/// (`DeferredRuntimeBinding`).
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub struct LateRead {
    /// The name's own binding, if it has one, and the star imports after it.
    pub among: Vec<(Name, Held)>,
    pub name: Name,
    /// The attribute read of it, and that one's in turn.
    pub attribute: Option<Dotted>,
}

impl Names {
    pub fn number(&mut self, text: &str) -> Name {
        if let Some(number) = self.numbers.get(text) {
            return *number;
        }
        let number = self.texts.len();
        let texts = &self.texts;
        let at = self.sorted.partition_point(|name| *texts[*name] < *text);
        self.sorted.insert(at, number);
        self.texts.push(text.to_owned());
        self.stars.push(text.starts_with(STAR));
        self.numbers.insert(text.to_owned(), number);
        number
    }

    pub fn text(&self, name: Name) -> &str {
        &self.texts[name]
    }

    pub fn is_star(&self, name: Name) -> bool {
        self.stars[name]
    }

    pub fn any_star(&mut self) -> Name {
        self.number(ANY_STAR)
    }

    /// What holds `target`; Unknown for "".
    pub fn held(&mut self, target: &str) -> Held {
        if target.is_empty() {
            return Held::Unknown;
        }
        let mut parts = target.split(DOT);
        let first = self.dotted(None, parts.next().unwrap_or_default());
        Held::Target(parts.fold(first, |of, part| self.dotted(Some(of), part)))
    }

    /// The attribute `part` of `of`.
    pub fn dotted(&mut self, of: Option<Dotted>, part: &str) -> Dotted {
        self.dotted.number((of, part.to_owned()))
    }

    pub fn dotted_text(&self, dotted: Dotted) -> String {
        let mut parts = Vec::new();
        let mut next = Some(dotted);
        while let Some(at) = next {
            let (of, part) = &self.dotted.rows[at];
            parts.push(part.as_str());
            next = *of;
        }
        parts.reverse();
        parts.join(".")
    }

    pub fn late(&mut self, read: LateRead) -> Held {
        Held::Late(self.late.number(read))
    }

    pub fn late_read(&self, number: usize) -> &LateRead {
        &self.late.rows[number]
    }

    fn stamp(&mut self) -> u64 {
        self.stamps += 1;
        self.stamps
    }
}

/// A name's place among the names a path binds, 0 for one it does not, and
/// what it holds.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct Slot {
    at: usize,
    held: Held,
}

const FREE: Slot = Slot {
    at: 0,
    held: Held::Unknown,
};

impl Slot {
    fn held(&self) -> Option<Held> {
        (self.at > 0).then_some(self.held)
    }
}

/// One way through the module: what each name holds, in the order they were
/// bound last.
#[derive(Debug, Clone, Default)]
pub struct Path {
    slots: Vec<Slot>,
    /// The star imports with their places, in order.
    stars: Vec<(usize, Name)>,
    last: usize,
    /// Two paths of one stamp are copies of each other.
    stamp: u64,
}

impl Path {
    /// The path that binds each name of `bound`, which has it once, in order.
    fn of(bound: impl Iterator<Item = (Name, Held)>, names: &mut Names) -> Self {
        let mut path = Path {
            slots: vec![FREE; names.texts.len()],
            ..Path::default()
        };
        for (at, (name, held)) in (1..).zip(bound) {
            path.slots[name] = Slot { at, held };
            path.last = at;
            if names.is_star(name) {
                path.stars.push((at, name));
            }
        }
        path.stamp = names.stamp();
        path
    }

    /// `_bind`: a name bound again moves to the end.
    pub fn bind(&mut self, name: Name, held: Held, names: &mut Names) {
        if name >= self.slots.len() {
            self.slots.resize(name + 1, FREE);
        }
        self.last += 1;
        self.slots[name] = Slot {
            at: self.last,
            held,
        };
        if names.is_star(name) {
            self.stars.retain(|(_, star)| *star != name);
            self.stars.push((self.last, name));
        }
        self.stamp = names.stamp();
    }

    /// Where `name` was bound last, 0 for a name that is not.
    pub fn place(&self, name: Name) -> usize {
        self.slots.get(name).map_or(0, |slot| slot.at)
    }

    /// What `name` holds; None where nothing binds it.
    pub fn get(&self, name: Name) -> Option<Held> {
        self.slots.get(name)?.held()
    }

    /// The star imports after `place`, in order.
    pub fn stars_after(&self, place: usize) -> &[(usize, Name)] {
        &self.stars[self.stars.partition_point(|(at, _)| *at <= place)..]
    }

    /// The names it binds with what they hold, in order.
    pub fn in_order(&self) -> Vec<(Name, Held)> {
        let mut bound: Vec<(Name, Slot)> = self.bound().collect();
        bound.sort_unstable_by_key(|(_, slot)| slot.at);
        bound
            .into_iter()
            .map(|(name, slot)| (name, slot.held))
            .collect()
    }

    fn bound(&self) -> impl Iterator<Item = (Name, Slot)> + '_ {
        let slots = self.slots.iter().copied().enumerate();
        slots.filter(|(_, slot)| slot.at > 0)
    }

    /// Whether the two bind the same names to the same, in the same order.
    pub fn is_same(&self, other: &Path) -> bool {
        if self.stamp == other.stamp || self.bound().eq(other.bound()) {
            return true;
        }
        // Most that differ bind other names, which no order has to tell.
        let held = |(name, slot): (Name, Slot)| (name, slot.held);
        self.bound().map(held).eq(other.bound().map(held)) && self.in_order() == other.in_order()
    }

    /// What tells it from the paths it is not joined with
    /// (`_path_signature`): its star imports, and the names bound before the
    /// last of them, each with how many it stands after.
    fn signature(&self) -> Signature {
        let Some((last, _)) = self.stars.last() else {
            return Signature::default();
        };
        let before = self.bound().filter(|(_, slot)| slot.at < *last);
        let places = before.filter_map(|(name, slot)| {
            let after = self.stars.partition_point(|(at, _)| *at < slot.at);
            (self.stars[after].1 != name).then_some((name, after))
        });
        Signature {
            stars: self.stars.iter().map(|(_, star)| *star).collect(),
            before: places.collect(),
        }
    }
}

#[derive(Debug, Clone, Default, PartialEq, Eq, Hash)]
struct Signature {
    stars: Vec<Name>,
    before: Vec<(Name, usize)>,
}

/// What each name holds where ways of one signature meet: what all of them
/// bind it to, else Unknown (`_joined_binding`). None for a name that none
/// binds.
#[derive(Debug, Clone, Default)]
struct Meeting(Vec<Option<Held>>);

impl Meeting {
    fn of(path: &Path) -> Self {
        Meeting(path.slots.iter().map(Slot::held).collect())
    }

    /// `path` as one of more ways than are kept apart
    /// (`_collapse_conservative`): what it binds above a star import is
    /// unknown.
    fn below_stars(path: &Path) -> Self {
        let last = path.stars.last().map_or(0, |(at, _)| *at);
        let held = |slot: &Slot| {
            let held = slot.held()?;
            Some(if slot.at > last { held } else { Held::Unknown })
        };
        Meeting(path.slots.iter().map(held).collect())
    }

    fn join(&mut self, other: &Meeting) {
        self.join_each(other.0.iter().copied());
    }

    /// Join what another way holds of each name, in the names' order.
    fn join_each(&mut self, other: impl ExactSizeIterator<Item = Option<Held>>) {
        if other.len() > self.0.len() {
            self.0.resize(other.len(), None);
        }
        let others = other.chain(std::iter::repeat(None));
        for (held, other) in self.0.iter_mut().zip(others) {
            if *held != other {
                *held = Some(Held::Unknown);
            }
        }
    }
}

/// The ways of one signature.
#[derive(Debug, Clone)]
struct Group {
    signature: Signature,
    /// The first of them, as it is: a way alone in its group is not changed.
    first: Path,
    /// The stamp of the last, which a copy of it adds nothing to.
    last: u64,
    /// What they come to; None while there is one.
    meeting: Option<Meeting>,
}

impl Group {
    fn meeting(&mut self) -> &mut Meeting {
        let first = &self.first;
        self.meeting.get_or_insert_with(|| Meeting::of(first))
    }

    /// `_join_same_signature`: one path of them, the names between two star
    /// imports in their texts' order.
    fn joined(self, names: &mut Names) -> Path {
        let Some(Meeting(held)) = self.meeting else {
            return self.first;
        };
        let Signature { stars, before } = self.signature;
        let mut between: Vec<Vec<Name>> = vec![Vec::new(); stars.len() + 1];
        let before: HashMap<Name, usize> = before.into_iter().collect();
        let is_bound = |name: &&Name| held.get(**name).is_some_and(Option::is_some);
        for name in names.sorted.iter().filter(is_bound) {
            if !names.is_star(*name) {
                between[before.get(name).copied().unwrap_or(stars.len())].push(*name);
            }
        }
        let mut stars = stars.into_iter();
        let order = between
            .into_iter()
            .flat_map(|run| run.into_iter().chain(stars.next()));
        let bound = order.map(|name| (name, held[name].unwrap_or(Held::Unknown)));
        Path::of(bound, names)
    }
}

/// The ways that leave a block together, joined as they are added
/// (`_merge_paths`). Python keeps the list and joins it in the end.
#[derive(Debug, Clone, Default)]
pub struct Ways {
    groups: Vec<Group>,
    by_signature: HashMap<Signature, usize>,
    /// How many were added, and whether the first two are the same.
    count: usize,
    twins: bool,
    /// What they come to once their groups are more than are kept apart.
    collapsed: Option<Meeting>,
}

impl Ways {
    pub fn is_empty(&self) -> bool {
        self.count == 0
    }

    pub fn add(&mut self, path: &Path) {
        self.count += 1;
        if let Some(meeting) = &mut self.collapsed {
            meeting.join(&Meeting::below_stars(path));
            return;
        }
        let signature = path.signature();
        if let Some(at) = self.by_signature.get(&signature) {
            let group = &mut self.groups[*at];
            if self.count == 2 {
                self.twins = group.first.is_same(path);
            }
            // A copy of the last holds nothing else.
            if group.last != path.stamp || group.meeting.is_none() {
                let held = path.slots.iter().map(Slot::held);
                group.meeting().join_each(held);
            }
            group.last = path.stamp;
            return;
        }
        self.start(Group {
            signature,
            first: path.clone(),
            last: path.stamp,
            meeting: None,
        });
    }

    fn start(&mut self, group: Group) {
        self.by_signature
            .insert(group.signature.clone(), self.groups.len());
        self.groups.push(group);
        if self.groups.len() > MOST_WAYS {
            self.collapse();
        }
    }

    fn collapse(&mut self) {
        let mut met: Option<Meeting> = None;
        for group in mem::take(&mut self.groups) {
            let mut meeting = Meeting::below_stars(&group.first);
            if let Some(all) = &group.meeting {
                // A name bound above a star import is so on all of a group.
                let above = |name: Name| meeting.0.get(name).copied().flatten();
                let kept = |(name, held): (Name, &Option<Held>)| {
                    let same = above(name) == Some(Held::Unknown);
                    held.map(|held| if same { Held::Unknown } else { held })
                };
                meeting = Meeting(all.0.iter().enumerate().map(kept).collect());
            }
            match &mut met {
                Some(met) => met.join(&meeting),
                None => met = Some(meeting),
            }
        }
        self.by_signature.clear();
        self.collapsed = met;
    }

    pub fn add_all(&mut self, paths: &[Path]) {
        for path in paths {
            self.add(path);
        }
    }

    /// The ways of `other` after these.
    pub fn extend(&mut self, other: &Ways) {
        if self.count == 0 {
            *self = other.clone();
            return;
        }
        let count = self.count + other.count;
        if let Some(met) = &other.collapsed {
            if self.collapsed.is_none() {
                self.collapse();
            }
            if let Some(held) = &mut self.collapsed {
                held.join(met);
            }
        }
        for group in &other.groups {
            self.extend_by(group);
        }
        self.twins = count == 2 && self.twins;
        self.count = count;
    }

    fn extend_by(&mut self, group: &Group) {
        let Some(meeting) = &group.meeting else {
            self.add(&group.first);
            return;
        };
        if self.collapsed.is_some() {
            let mut alone = Ways {
                groups: vec![group.clone()],
                ..Ways::default()
            };
            alone.collapse();
            if let (Some(met), Some(other)) = (&mut self.collapsed, &alone.collapsed) {
                met.join(other);
            }
            return;
        }
        match self.by_signature.get(&group.signature) {
            Some(at) => {
                let held = &mut self.groups[*at];
                held.meeting().join(meeting);
                held.last = group.last;
            }
            None => self.start(group.clone()),
        }
    }

    /// The ways that are left: one for each signature, or one in all where
    /// those are more than are kept apart.
    pub fn joined(self, names: &mut Names) -> Vec<Path> {
        if let Some(Meeting(held)) = self.collapsed {
            let star = names.any_star();
            let bound = |name: &Name| Some((*name, held.get(*name).copied().flatten()?));
            let plain = names.sorted.iter().filter(|name| !names.is_star(**name));
            let bound: Vec<(Name, Held)> = plain.filter_map(bound).collect();
            let all = std::iter::once((star, Held::Unknown)).chain(bound);
            return vec![Path::of(all, names)];
        }
        if self.count == 2 && self.twins {
            return self.groups.into_iter().map(|group| group.first).collect();
        }
        self.groups
            .into_iter()
            .map(|group| group.joined(names))
            .collect()
    }
}

/// Whether two lists of ways hold the same ones, each once
/// (`_paths_key`).
pub fn are_same(left: &[Path], right: &[Path]) -> bool {
    let rows = |paths: &[Path]| -> BTreeSet<Vec<(Name, Held)>> {
        paths.iter().map(Path::in_order).collect()
    };
    rows(left) == rows(right)
}
