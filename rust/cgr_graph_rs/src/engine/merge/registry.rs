//! The definition registry the fold fills: a port of the naming half of
//! `FunctionRegistryTrie` (`codebase_rag/function_registry.py`), what
//! `register_unique_qn` and the insert beside it decide.
//!
//! A definition's natural name is its container's name and its own. The
//! first registration of a natural name takes it plain; a later one takes
//! `@line`, or `@line_col` when another definition already claimed that
//! line at another column (#1071). A definition whose natural name another
//! file may declare again (a Go method of a type each build declares, #3360)
//! carries its file: the same line and column in another file is another
//! definition, which takes the first column slot past every real one,
//! `_10000·k`. The label is last-wins, and each name is found by its last
//! dotted part and by the definition's own name (`simple_name_lookup`).
//!
//! A name another language's definition holds (`Held`) takes part in the
//! naming and in nothing else: Python registers every language in one
//! registry, so a C# class `proj.Core.Util.Helper` of `namespace Util` in
//! `Core.cs` leaves Go's `func Helper` of `Core/Util.go` its `@line`.
//!
//! TypeScript keeps two declaration spaces (`claim_other_space`, issue
//! #2520): a type (an interface, a type alias) and a value of one name both
//! keep it, the value holding the entry and the type held beside it as its
//! twin, so a later declaration of either space takes `@line`
//! (`register_js_ts`).

use std::collections::{BTreeMap, BTreeSet, HashMap};

/// Between a natural name and the line of a duplicate (`cs.DUP_QN_MARKER`).
const LINE_MARKER: char = '@';
/// Between that line and the column it was claimed at
/// (`cs.DUP_QN_COLUMN_MARKER`).
const COLUMN_MARKER: char = '_';
/// A column no source line reaches (`_ORIGIN_SLOT`).
const ORIGIN_SLOT: usize = 10_000;
/// Between a qualified name's parts (`cs.SEPARATOR_DOT`).
const DOT: char = '.';

/// What a definition is registered as: `NodeType`'s values.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub enum Label {
    Function,
    Method,
    Class,
    Interface,
    Type,
    Enum,
}

impl Label {
    const EACH: [Label; 6] = [
        Label::Function,
        Label::Method,
        Label::Class,
        Label::Interface,
        Label::Type,
        Label::Enum,
    ];

    /// The label that Python spells `name`, if it is one.
    pub fn named(name: &str) -> Option<Label> {
        Label::EACH.into_iter().find(|label| label.name() == name)
    }

    /// The label as Python spells it (`NodeType`'s value).
    pub fn name(self) -> &'static str {
        match self {
            Label::Function => "Function",
            Label::Method => "Method",
            Label::Class => "Class",
            Label::Interface => "Interface",
            Label::Type => "Type",
            Label::Enum => "Enum",
        }
    }

    /// Whether it lives in TypeScript's type declaration space alone
    /// (`TYPE_SPACE_KINDS`): a class or an enum is a value too.
    pub fn is_type_space(self) -> bool {
        matches!(self, Label::Interface | Label::Type)
    }
}

/// One registration, in the order the fold made it: the name it took, the
/// natural name it asked for, its label, its own name, where it starts
/// (line from 1, byte column from 0), and the file it carried, if any.
/// Python's registry is rebuilt from these, its duplicate bookkeeping
/// included, when the engine's index is handed back.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Registered {
    pub qualified_name: String,
    pub natural: String,
    pub label: Label,
    pub name: String,
    pub line: usize,
    pub column: usize,
    pub origin: Option<String>,
}

/// A name another language's definition holds, as Python's registry holds
/// it once pass 2 is done: the name, the natural name it is a variant of
/// (itself when plain), and for a variant the column its `natural@line`
/// is claimed at, that line, and the file it carried, if any.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Held {
    pub qualified_name: String,
    pub natural: String,
    pub line: usize,
    pub column: usize,
    pub origin: Option<String>,
}

#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct Registry {
    labels: HashMap<String, Label>,
    /// The names other languages' definitions hold (`hold`), each with its
    /// label where it was given.
    held: HashMap<String, Option<Label>>,
    /// A name a type and a value both hold, by the type's label
    /// (`_type_twins`).
    twins: HashMap<String, Label>,
    registered: Vec<Registered>,
    simple_names: BTreeMap<String, BTreeSet<String>>,
    /// `natural@line` -> the column that first claimed that line.
    variant_columns: HashMap<String, usize>,
    /// Each variant a file claimed -> that file.
    variant_origins: HashMap<String, String>,
    /// The `@line` names registered of each natural name, each with the
    /// position it marks (`_variant_position`).
    variants: HashMap<String, Vec<(usize, usize, String)>>,
    /// The plain names the file being registered keeps for a definition
    /// (`reserve`), each with the line and column that one starts at.
    reserved: HashMap<String, (usize, usize)>,
}

impl Registry {
    /// Keep each plain name for the definition at its line and column
    /// (`reserve_qns`): one that registers before it and starts below it
    /// takes `@line`. Each call replaces what the last one kept.
    pub fn reserve(&mut self, reserved: HashMap<String, (usize, usize)>) {
        self.reserved = reserved;
    }

    /// Register a definition under the name `natural` asks for, as
    /// `register_unique_qn` names it and `insert` records it, and index it
    /// by `name` too; the name it took.
    pub fn register(
        &mut self,
        natural: String,
        name: String,
        label: Label,
        (line, column): (usize, usize),
        origin: Option<&str>,
    ) -> String {
        let qualified_name = self.unique(&natural, line, column, origin);
        self.keep_variant(&qualified_name, &natural, (line, column));
        self.labels.insert(qualified_name.clone(), label);
        let last = last_part(&qualified_name).to_owned();
        for key in [last, name.clone()] {
            self.simple_names
                .entry(key)
                .or_default()
                .insert(qualified_name.clone());
        }
        self.registered.push(Registered {
            qualified_name: qualified_name.clone(),
            natural,
            label,
            name,
            line,
            column,
            origin: origin.map(str::to_owned),
        });
        qualified_name
    }

    /// Take `held` as another language's definition: its name is taken and
    /// a variant's claims are made, as Python's registry holds them, but it
    /// is neither registered nor found by name here. A plain holder was the
    /// first of its natural name, and a variant's claims are their final
    /// columns and files, so holding before any registration names every
    /// later one as Python does whatever the order.
    pub fn hold(&mut self, held: Held) {
        self.hold_labelled(held, None);
    }

    /// `hold`, with the label Python's registry holds the name under, which
    /// TypeScript's declaration spaces read (`claim_other_space`).
    pub fn hold_labelled(&mut self, held: Held, label: Option<Label>) {
        if held.qualified_name != held.natural {
            let line_variant = format!("{}{LINE_MARKER}{}", held.natural, held.line);
            self.variant_columns
                .entry(line_variant)
                .or_insert(held.column);
            if let Some(origin) = held.origin {
                self.variant_origins
                    .entry(held.qualified_name.clone())
                    .or_insert(origin);
            }
        }
        self.held.insert(held.qualified_name, label);
    }

    /// A JS/TS definition registered as pass 2 registers it: under the name
    /// `register_unique_qn(natural, line, column, kind)` gives it, `kind`
    /// passed where TypeScript's declaration spaces count (`typed`), then
    /// inserted with the twin rule (`insert`), and found by its last dotted
    /// part and by `name` unless that is empty. The name it took.
    pub fn register_js_ts(
        &mut self,
        natural: String,
        name: String,
        label: Label,
        typed: bool,
        (line, column): (usize, usize),
    ) -> String {
        let qualified_name = if typed && self.claims_other_space(&natural, label) {
            natural.clone()
        } else {
            self.unique(&natural, line, column, None)
        };
        self.keep_variant(&qualified_name, &natural, (line, column));
        let kept_by_value = self
            .entry(&qualified_name)
            .is_some_and(|held| held != label && self.twins.get(&qualified_name) == Some(&label));
        if !kept_by_value {
            self.labels.insert(qualified_name.clone(), label);
        }
        let last = last_part(&qualified_name).to_owned();
        for key in [last, name.clone()] {
            self.simple_names
                .entry(key)
                .or_default()
                .insert(qualified_name.clone());
        }
        self.registered.push(Registered {
            qualified_name: qualified_name.clone(),
            natural,
            label,
            name,
            line,
            column,
            origin: None,
        });
        qualified_name
    }

    /// `claim_other_space` for a name that is taken: a type sharing a
    /// value's name, or a value a type's, keeps it, once.
    fn claims_other_space(&mut self, natural: &str, label: Label) -> bool {
        if !self.contains(natural) {
            return false;
        }
        let Some(held) = self.entry(natural) else {
            return false;
        };
        if self.twins.contains_key(natural) || label.is_type_space() == held.is_type_space() {
            return false;
        }
        let twin = if label.is_type_space() { label } else { held };
        self.twins.insert(natural.to_owned(), twin);
        true
    }

    /// `function_registry.get(qn)`: the label of the entry, a held name's
    /// included.
    pub fn entry(&self, qualified_name: &str) -> Option<Label> {
        self.labels
            .get(qualified_name)
            .copied()
            .or_else(|| self.held.get(qualified_name).copied().flatten())
    }

    /// `qn in function_registry`, a held name included.
    pub fn contains(&self, qualified_name: &str) -> bool {
        self.labels.contains_key(qualified_name) || self.held.contains_key(qualified_name)
    }

    /// Every name of the registry, the held ones included, in no order.
    pub fn names(&self) -> impl Iterator<Item = &str> {
        let held = self
            .held
            .keys()
            .filter(|name| !self.labels.contains_key(*name));
        self.labels.keys().chain(held).map(String::as_str)
    }

    /// The type twin a value's name holds, if any (`_type_twins`).
    pub fn twin(&self, qualified_name: &str) -> Option<Label> {
        self.twins.get(qualified_name).copied()
    }

    /// The column a `natural@line` variant is claimed at, if it is.
    pub fn line_claim(&self, line_variant: &str) -> Option<usize> {
        self.variant_columns.get(line_variant).copied()
    }

    /// Whether `qualified_name` is a name another language holds.
    pub fn is_held(&self, qualified_name: &str) -> bool {
        self.held.contains_key(qualified_name)
    }

    /// Keep the name a definition took where it is not the one it asked for.
    fn keep_variant(&mut self, qualified_name: &str, natural: &str, at: (usize, usize)) {
        if qualified_name == natural {
            return;
        }
        // Where the name says it stands: the first to take a line's plain
        // `@line` comes before that line's `@line_column` ones.
        let (line, column) = at;
        let plain = qualified_name.ends_with(&format!("{LINE_MARKER}{line}"));
        let column = if plain { 0 } else { column };
        self.variants.entry(natural.to_owned()).or_default().push((
            line,
            column,
            qualified_name.to_owned(),
        ));
    }

    /// The names registered beside the holder of `natural`, in the order
    /// Python takes them (`_variant_position`).
    pub fn variants(&self, natural: &str) -> Vec<&str> {
        let mut found: Vec<_> = self.variants.get(natural).into_iter().flatten().collect();
        found.sort();
        found.iter().map(|(_, _, name)| name.as_str()).collect()
    }

    /// `register_unique_qn(natural, line, column, origin=origin)`.
    fn unique(
        &mut self,
        natural: &str,
        line: usize,
        column: usize,
        origin: Option<&str>,
    ) -> String {
        // A definition above the one a name is kept for still takes it.
        let start = (line, column);
        let kept = self.reserved.get(natural).is_some_and(|kept| *kept < start);
        if !kept && !self.labels.contains_key(natural) && !self.held.contains_key(natural) {
            return natural.to_owned();
        }
        let line_variant = format!("{natural}{LINE_MARKER}{line}");
        let claimed = *self
            .variant_columns
            .entry(line_variant.clone())
            .or_insert(column);
        let mut variant = if claimed == column {
            line_variant
        } else {
            format!("{line_variant}{COLUMN_MARKER}{column}")
        };
        if let Some(origin) = origin {
            let mut slot = 0;
            while self
                .variant_origins
                .entry(variant.clone())
                .or_insert_with(|| origin.to_owned())
                != origin
            {
                slot += 1;
                variant = format!(
                    "{natural}{LINE_MARKER}{line}{COLUMN_MARKER}{}",
                    column + ORIGIN_SLOT * slot
                );
            }
        }
        variant
    }

    /// The label `qualified_name` is registered with.
    pub fn label(&self, qualified_name: &str) -> Option<Label> {
        self.labels.get(qualified_name).copied()
    }

    /// The names registered under `name` (`simple_name_lookup[name]`),
    /// sorted.
    pub fn named(&self, name: &str) -> impl Iterator<Item = &String> {
        self.simple_names.get(name).into_iter().flatten()
    }

    /// Every registration, in the order made.
    pub fn registered(&self) -> &[Registered] {
        &self.registered
    }

    /// Each name and what it finds, by name.
    pub fn simple_names(&self) -> &BTreeMap<String, BTreeSet<String>> {
        &self.simple_names
    }

    /// Each registered name and its label (`function_registry.items()`).
    pub fn labels(&self) -> &HashMap<String, Label> {
        &self.labels
    }
}

/// A qualified name's last dotted part, as `rsplit(".", 1)[-1]` gives it.
pub fn last_part(qualified_name: &str) -> &str {
    qualified_name
        .rfind(DOT)
        .map_or(qualified_name, |at| &qualified_name[at + DOT.len_utf8()..])
}

/// A qualified name less its last dotted part (`rsplit(".", 1)[0]`); the
/// name itself when it has no dot.
pub fn container_of(qualified_name: &str) -> &str {
    qualified_name
        .rfind(DOT)
        .map_or(qualified_name, |at| &qualified_name[..at])
}
