//! What Python asks of single JS/TS files outside an index: the edit tools
//! whether a module publishes through CommonJS, and a sync which of the
//! importers of an edited file hold an instance other files call through.
//! Which importers wait for an added file is `resolve::Resolver::awaiting`.

use std::collections::HashSet;
use std::path::Path;

use tree_sitter::Node;

use super::{commonjs, read_source, syntax as sx, Grammar, Parsers, Sources};
use crate::engine::go::extract::{named_children, text};
use crate::engine::Engine;

/// The sign a JavaScript name may hold beside letters, digits and `_`.
const DOLLAR: char = '$';
const UNDERSCORE: char = '_';

/// A file, by its path from the root, the name of its language, and the
/// names it imports.
pub type Importer = (String, String, HashSet<String>);

/// Whether a JS/TS module publishes its values through CommonJS alone
/// (`commonjs::is_commonjs_module`); false for a language outside the family
/// and a parse that did not finish.
pub fn is_commonjs(source: &[u8], language: &str) -> bool {
    let tree = Grammar::of(language)
        .and_then(|grammar| Parsers::default().of(grammar)?.parse(source, None));
    tree.is_some_and(|tree| commonjs::is_commonjs(tree.root_node(), source))
}

impl Engine {
    /// Whether each file of `importers` under `root` holds a variable of its
    /// module whose class, or whose factory, is one of the names given with
    /// it. `const store = new Store()` gives every importer's `store.save()`
    /// its callee, so a change to the file of `Store` moves calls in files
    /// that import only the module holding `store` (issue #3115). Read on the
    /// pool; false for a file that cannot be read.
    pub fn js_ts_instance_holders(&self, root: &Path, importers: &[Importer]) -> Vec<bool> {
        self.map_init_ordered(importers, Parsers::default, |parsers, importer| {
            let (path, language, names) = importer;
            let parser = Grammar::of(language).and_then(|grammar| parsers.of(grammar));
            let source = read_source(root, path, &Sources::new());
            let Some((parser, (source, _))) = parser.zip(source) else {
                return false;
            };
            parser
                .parse(&source, None)
                .is_some_and(|tree| holds_instance(tree.root_node(), &source, names))
        })
    }
}

/// Whether a variable of the module's own is typed by one of `names`.
fn holds_instance(root: Node<'_>, source: &[u8], names: &HashSet<String>) -> bool {
    named_children(root)
        .into_iter()
        .filter_map(|statement| match statement.kind() {
            sx::EXPORT_STATEMENT => statement.child_by_field_name(sx::FIELD_DECLARATION),
            _ => Some(statement),
        })
        .filter(|found| {
            matches!(
                found.kind(),
                sx::LEXICAL_DECLARATION | sx::VARIABLE_DECLARATION
            )
        })
        .flat_map(named_children)
        .filter(|found| found.kind() == sx::VARIABLE_DECLARATOR)
        .filter_map(type_source)
        .any(|found| written_names(&text(found, source)).any(|name| names.contains(name)))
}

/// What types the variable: its annotation, else what it constructs or
/// calls, without the arguments.
fn type_source(declarator: Node<'_>) -> Option<Node<'_>> {
    declarator.child_by_field_name(sx::FIELD_TYPE).or_else(|| {
        let value = declarator.child_by_field_name(sx::FIELD_VALUE)?;
        value
            .child_by_field_name(sx::FIELD_CONSTRUCTOR)
            .or_else(|| value.child_by_field_name(sx::FIELD_FUNCTION))
    })
}

/// Every name written in `text`.
fn written_names(text: &str) -> impl Iterator<Item = &str> {
    let is_part = |found: char| found.is_alphanumeric() || matches!(found, UNDERSCORE | DOLLAR);
    text.split(move |found| !is_part(found))
        .map(|word| word.trim_start_matches(char::is_numeric))
        .filter(|name| !name.is_empty())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn holds(source: &str, names: &[&str]) -> bool {
        let tree = Parsers::default()
            .of(Grammar::TypeScript)
            .and_then(|parser| parser.parse(source, None))
            .unwrap();
        let names = names.iter().map(|name| (*name).to_owned()).collect();
        holds_instance(tree.root_node(), source.as_bytes(), &names)
    }

    #[test]
    fn a_module_s_variable_is_an_instance_by_what_types_it() {
        for source in [
            "const store = new Store();",
            "export const store = new Store();",
            "var store = Store.create();",
            "export let store: Map<string, Store> = made;",
            "const store = new models.Store(1);",
            "const a = 1, store = new Store();",
        ] {
            assert!(holds(source, &["Store", "models"]), "{source}");
        }
        for source in [
            "function make() { const store = new Store(); }",
            "const store = make(Store);",
            "const store = new Stores();",
            "const text = 'Store';",
            "Store.create();",
            "",
        ] {
            assert!(!holds(source, &["Store"]), "{source}");
        }
        assert!(!holds("const store = new Store();", &[]));
    }

    #[test]
    fn a_name_is_whole_and_starts_with_no_digit() {
        let names: Vec<&str> = written_names("$a<b_1, 2c>[Été.$] 3").collect();
        assert_eq!(names, ["$a", "b_1", "c", "Été", "$"]);
    }

    #[test]
    fn a_commonjs_module_is_told_from_an_es_one() {
        for (source, expected) in [
            ("module.exports = { Svc }\n", true),
            ("exports.Svc = Svc\n", true),
            ("export = { Svc }\n", true),
            ("export type { T } from './t'\nmodule.exports = {}\n", true),
            ("exports = { Svc }\n", false),
            ("console.log('module.exports')\n", false),
            ("export const v = 1\nmodule.exports = {}\n", false),
        ] {
            assert_eq!(
                is_commonjs(source.as_bytes(), "typescript"),
                expected,
                "{source}"
            );
        }
        assert!(!is_commonjs(b"module.exports = {}\n", "python"));
    }
}
