//! What each local of a function was assigned, reduced to the expressions its
//! value can come from, and the type they give it (`_Alias` and the methods
//! that read one in `codebase_rag/parsers/py/variable_analyzer.py`).

use std::collections::BTreeSet;
use std::sync::LazyLock;

use super::annotations::UNION;
use super::answers::Answered;
use super::infer::Infer;
use super::syntax_node::Syn;
use super::unions::union_members;
use super::Types;
use crate::engine::py::syntax as py;
use crate::trees::aliases::{alias_nodes, value_nodes, AliasNodes, AliasRules};

/// The deepest chain of operands that is read (`_MAX_ALIAS_DEPTH`).
const MAX_DEPTH: usize = 32;
/// The type of a call nothing is known of, beside one that is known
/// (`_UNKNOWN_CANDIDATE_TYPE`).
const UNKNOWN: &str = "<unknown>";
/// What gives its right operand where the left is true (`cs.PY_OP_AND`).
const AND: &str = "and";
/// Each operator's own method (`cs.PY_BINARY_OPERATOR_DUNDERS`).
const DUNDERS: [(&str, &str); 13] = [
    ("+", "__add__"),
    ("-", "__sub__"),
    ("*", "__mul__"),
    ("/", "__truediv__"),
    ("//", "__floordiv__"),
    ("%", "__mod__"),
    ("@", "__matmul__"),
    ("**", "__pow__"),
    ("|", "__or__"),
    ("&", "__and__"),
    ("^", "__xor__"),
    ("<<", "__lshift__"),
    (">>", "__rshift__"),
];

static RULES: LazyLock<AliasRules> = LazyLock::new(|| {
    let bytes = |text: &str| text.as_bytes().to_vec();
    let boundaries = [py::FUNCTION_DEFINITION, py::CLASS_DEFINITION];
    let owned = |(token, dunder): &(&str, &str)| ((*token).to_owned(), (*dunder).to_owned());
    AliasRules {
        boundaries: boundaries.iter().map(|kind| bytes(kind)).collect(),
        assignment: bytes(py::ASSIGNMENT),
        identifier: bytes(py::IDENTIFIER),
        attribute: bytes(py::ATTRIBUTE),
        call: bytes(py::CALL),
        binary_operator: bytes(py::BINARY_OPERATOR),
        boolean_operator: bytes(py::BOOLEAN_OPERATOR),
        conditional_expression: bytes(py::CONDITIONAL_EXPRESSION),
        parenthesized_expression: bytes(py::PARENTHESIZED_EXPRESSION),
        left_field: bytes(py::FIELD_LEFT),
        right_field: bytes(py::FIELD_RIGHT),
        operator_field: bytes(py::FIELD_OPERATOR),
        and_operator: AND.to_owned(),
        dunders: DUNDERS.iter().map(owned).collect(),
        max_depth: MAX_DEPTH,
    }
});

/// What a local was assigned (`_Alias`): the leaves it can be, and for an
/// operator its method and the right operand's leaves.
pub struct Alias<'f> {
    pub local: String,
    candidates: Vec<Syn<'f>>,
    dunder: Option<String>,
    reflected: Vec<Syn<'f>>,
}

/// `alias`, whose nodes are in the file of `near`.
fn alias_in<'f>(near: Syn<'f>, alias: AliasNodes<'f>) -> Alias<'f> {
    let at = |nodes: Vec<_>| nodes.into_iter().map(|node| near.file.at(node)).collect();
    Alias {
        local: alias.local,
        candidates: at(alias.candidates),
        dunder: alias.dunder,
        reflected: at(alias.reflected),
    }
}

/// `local_aliases`: each local's first alias, in the order Python meets them.
pub fn local_aliases(caller: Syn<'_>) -> Vec<Alias<'_>> {
    let aliases = alias_nodes(caller.node, caller.file.source, &RULES).into_iter();
    aliases.map(|alias| alias_in(caller, alias)).collect()
}

/// Several types as the union an annotation would spell.
pub fn union_of(types: impl IntoIterator<Item = String>) -> Option<String> {
    let types: Vec<String> = types.into_iter().collect();
    (!types.is_empty()).then(|| types.join(&format!(" {UNION} ")))
}

impl<'f> Infer<'f> {
    /// `_propagate_alias_types`: give each alias without a type its leaves',
    /// and say whether one took it.
    pub fn type_aliases(
        &self,
        aliases: &[Alias<'f>],
        types: &mut Types,
        module_qn: &str,
    ) -> Answered<bool> {
        let mut added = false;
        for alias in aliases {
            if types.contains_key(&alias.local) {
                continue;
            }
            if let Some(found) = self.alias_type(alias, types, module_qn)? {
                types.insert(alias.local.clone(), found);
                added = true;
            }
        }
        Ok(added)
    }

    /// The type `value` gives by its operands, as an alias of it would take it
    /// (`_get_assignment_alias`, `_get_alias_type`).
    pub fn operand_type(
        &self,
        value: Syn<'f>,
        types: &Types,
        module_qn: &str,
    ) -> Answered<Option<String>> {
        let alias = value_nodes(value.node, value.file.source, &RULES);
        let alias = alias.map(|alias| alias_in(value, alias));
        alias.map_or(Ok(None), |alias| self.alias_type(&alias, types, module_qn))
    }

    /// `_get_alias_type`: the type an alias gives its variable, after its
    /// operator if it has one.
    fn alias_type(
        &self,
        alias: &Alias<'f>,
        types: &Types,
        module_qn: &str,
    ) -> Answered<Option<String>> {
        let left = self.leaves_type(&alias.candidates, types, module_qn)?;
        let Some(dunder) = &alias.dunder else {
            return Ok(left);
        };
        let right = self.leaves_type(&alias.reflected, types, module_qn)?;
        self.operator_type(left.as_deref(), dunder, right.as_deref(), module_qn)
    }

    /// `_get_candidate_types`: the type of the leaves, those of several types
    /// as a union: an optional and its bare type are one receiver.
    fn leaves_type(
        &self,
        leaves: &[Syn<'f>],
        types: &Types,
        module_qn: &str,
    ) -> Answered<Option<String>> {
        let mut found: Vec<(BTreeSet<String>, String)> = Vec::new();
        let mut add = |members: BTreeSet<String>, spelled: String| {
            if found.iter().all(|(known, _)| *known != members) {
                found.push((members, spelled));
            }
        };
        let (mut is_known, mut has_unknown_call) = (false, false);
        for leaf in leaves {
            let inferred = if leaf.is(py::CALL) {
                let inferred = self.value_type(*leaf, module_qn, Some(*leaf))?;
                has_unknown_call |= inferred.is_none();
                inferred
            } else {
                types.get(leaf.text().as_ref()).cloned()
            };
            if let Some(inferred) = inferred.filter(|inferred| !inferred.is_empty()) {
                is_known = true;
                let members = union_members(&inferred, self.view.interpreter);
                add(members.into_iter().collect(), inferred);
            }
        }
        if is_known && has_unknown_call {
            add(BTreeSet::from([UNKNOWN.to_owned()]), UNKNOWN.to_owned());
        }
        Ok(union_of(found.into_iter().map(|(_, spelled)| spelled)))
    }
}
