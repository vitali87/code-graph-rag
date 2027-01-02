//! What the `case` patterns of a function's `match` statements give the names
//! they bind (`_type_match_aliases` and `_type_match_captures` in
//! `codebase_rag/parsers/py/ast_analyzer.py`): the class of `case C() as t`,
//! and the subject's type for a bare `case t`. The map holds one type per
//! name, so only a name's last binding decides, and only where every `case`
//! that binds it agrees.

use std::collections::{BTreeMap, BTreeSet, HashMap, HashSet};

use super::annotations::is_dotted_name;
use super::answers::Answered;
use super::infer::Infer;
use super::lookups::head_of;
use super::scopes::capture_targets;
use super::syntax_node::Syn;
use super::walks::{
    alias_parts, case_patterns, match_binding_positions, match_pattern_class, pattern_nodes,
    Decisions,
};
use super::Types;
use crate::engine::py::syntax as py;

/// A name and what is decided for it: a type, or None for none.
type Decided = BTreeMap<String, Option<String>>;

/// What the bindings of one name say, and where the last of them is.
#[derive(Default)]
struct Found {
    types: BTreeSet<Option<String>>,
    at: BTreeSet<usize>,
}

impl Found {
    fn add(&mut self, found: Option<String>, at: usize) {
        self.types.insert(found);
        self.at.insert(at);
    }

    /// Whether a binding of the name after these decides instead.
    fn is_superseded(&self, last: Option<&usize>) -> bool {
        last > self.at.last()
    }

    /// The one type all of them have.
    fn only(mut self) -> Option<String> {
        let found = self.types.pop_first().flatten();
        found.filter(|_| self.types.is_empty())
    }
}

/// A bare capture: the identifier of a pattern that is one plain name
/// (`case t`).
fn bare_capture(pattern: Syn<'_>) -> Option<Syn<'_>> {
    let name = pattern.only().filter(|only| only.is(py::DOTTED_NAME))?;
    name.only().filter(|only| only.is(py::IDENTIFIER))
}

impl<'f> Infer<'f> {
    /// `_type_match_aliases`.
    pub fn match_aliases(
        &self,
        function: Syn<'f>,
        clauses: &[Syn<'f>],
        last: &HashMap<String, usize>,
        module_qn: &str,
    ) -> Decided {
        if clauses.is_empty() {
            return Decided::new();
        }
        // A class name the function binds itself is not the module's class.
        let shadowed = if function.is(py::FUNCTION_DEFINITION) {
            self.local_names(function, module_qn)
        } else {
            HashSet::new()
        };
        let mut aliases: BTreeMap<String, Found> = BTreeMap::new();
        let mut captured: HashSet<String> = HashSet::new();
        let patterns = case_patterns(clauses).into_iter();
        for node in patterns.flat_map(|(_, pattern)| pattern_nodes(pattern)) {
            if node.is(py::CASE_PATTERN) {
                let names = capture_targets(node).into_iter();
                captured.extend(names.map(|name| name.text().into_owned()));
            }
            let Some((pattern, alias)) = alias_parts(node) else {
                continue;
            };
            if alias.text().is_empty() {
                continue;
            }
            let class = self.pattern_class(pattern, &shadowed, module_qn);
            let found = aliases.entry(alias.text().into_owned()).or_default();
            found.add(class, alias.start());
        }
        // A capture of the name in another arm binds whatever was matched
        // there, so the arms agree on no class.
        for (name, found) in &mut aliases {
            if captured.contains(name) {
                found.types.insert(None);
            }
        }
        let decides = |name: &String, found: &Found| !found.is_superseded(last.get(name));
        aliases
            .into_iter()
            .filter(|(name, found)| decides(name, found))
            .map(|(name, found)| (name, found.only()))
            .collect()
    }

    /// `_alias_class_type`: the class a `case <pattern> as t` binds; None
    /// where the pattern names no single one, or one the function rebinds.
    fn pattern_class(
        &self,
        pattern: Syn<'f>,
        shadowed: &HashSet<String>,
        module_qn: &str,
    ) -> Option<String> {
        let class = match_pattern_class(pattern)
            .filter(|class| is_dotted_name(class, self.view.interpreter))?;
        if shadowed.contains(head_of(&class)) {
            return None;
        }
        self.resolved_type(&class, module_qn)
    }

    /// `_type_match_captures`: each bare capture that is its name's last
    /// binding, by the subject as it is read there, with what is decided
    /// before it.
    pub fn match_captures(
        &self,
        clauses: &[Syn<'f>],
        decisions: &Decisions,
        types: &Types,
        module_qn: &str,
    ) -> Answered<Decided> {
        let last = &decisions.last;
        let mut seen = decisions.clone();
        let mut captures: BTreeMap<String, Found> = BTreeMap::new();
        let mut patterns = case_patterns(clauses);
        patterns.sort_by_key(|(_, pattern)| pattern.start());
        for (clause, pattern) in patterns {
            let Some(capture) = bare_capture(pattern).filter(|name| !name.text().is_empty()) else {
                continue;
            };
            let name = capture.text().into_owned();
            let found = self.captured_type(clause, &seen, types, module_qn)?;
            let at = capture.start();
            if last.get(&name).is_none_or(|last| *last <= at) {
                seen.types.insert(name.clone(), found.clone());
            }
            captures.entry(name).or_default().add(found, at);
        }
        let bound = match_binding_positions(clauses);
        let mut decided = Decided::new();
        for (name, mut found) in captures {
            if found.is_superseded(last.get(&name)) {
                continue;
            }
            let others = bound.get(&name);
            if others.is_some_and(|others| !others.is_subset(&found.at)) {
                found.types.insert(None);
            }
            decided.insert(name, found.only());
        }
        Ok(decided)
    }

    /// `_type_bare_capture`: the type of `clause`'s subject where it is read;
    /// None for a subject bound again after that, as the map holds the later
    /// type.
    fn captured_type(
        &self,
        clause: Syn<'f>,
        decisions: &Decisions,
        types: &Types,
        module_qn: &str,
    ) -> Answered<Option<String>> {
        let mut around = clause.around();
        let statement = around.find(|node| node.is(py::MATCH_STATEMENT));
        let subject = statement.and_then(|statement| statement.field(py::FIELD_SUBJECT));
        let Some(subject) = subject else {
            return Ok(None);
        };
        if subject.is(py::IDENTIFIER) {
            let last = decisions.last.get(subject.text().as_ref());
            if last.is_some_and(|last| *last > subject.end()) {
                return Ok(None);
            }
        }
        let reads = decisions.reads_at(types, subject.start());
        self.read_type(subject, module_qn, &reads)
    }
}
