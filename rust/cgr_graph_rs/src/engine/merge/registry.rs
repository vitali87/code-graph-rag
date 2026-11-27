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
}

impl Label {
    /// The label as Python spells it (`NodeType`'s value).
    pub fn name(self) -> &'static str {
        match self {
            Label::Function => "Function",
            Label::Method => "Method",
            Label::Class => "Class",
            Label::Interface => "Interface",
            Label::Type => "Type",
        }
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

#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct Registry {
    labels: HashMap<String, Label>,
    registered: Vec<Registered>,
    simple_names: BTreeMap<String, BTreeSet<String>>,
    /// `natural@line` -> the column that first claimed that line.
    variant_columns: HashMap<String, usize>,
    /// Each variant a file claimed -> that file.
    variant_origins: HashMap<String, String>,
}

impl Registry {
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

    /// `register_unique_qn(natural, line, column, origin=origin)`.
    fn unique(
        &mut self,
        natural: &str,
        line: usize,
        column: usize,
        origin: Option<&str>,
    ) -> String {
        if !self.labels.contains_key(natural) {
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
