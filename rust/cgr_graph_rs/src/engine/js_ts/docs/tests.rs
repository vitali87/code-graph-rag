//! JSDoc as pass 2 reads it: a block opened `/**` or `/*!` directly above a
//! definition or the one declaration wrapping it, and above a file's first
//! statement when it touches no declaration.

use tree_sitter::Node;

use super::*;
use crate::engine::js_ts::{Grammar, Parsers};

fn with_tree<R>(source: &str, read: impl FnOnce(Node<'_>, &[u8]) -> R) -> R {
    let tree = Parsers::default()
        .of(Grammar::TypeScript)
        .unwrap()
        .parse(source.as_bytes(), None)
        .unwrap();
    read(tree.root_node(), source.as_bytes())
}

/// The doc of the first node of `kind` in `source`.
fn doc_of(source: &str, kind: &str) -> Option<String> {
    with_tree(source, |root, bytes| {
        let mut pending = vec![root];
        while let Some(node) = pending.pop() {
            if node.kind() == kind {
                return definition_docstring(node, bytes, &SiblingIndex::default());
            }
            let mut found = children(node);
            found.reverse();
            pending.extend(found);
        }
        panic!("no {kind} in the source")
    })
}

fn module_doc(source: &str) -> Option<String> {
    with_tree(source, module_docstring)
}

#[test]
fn a_block_is_cleaned_of_its_delimiters_and_its_lines_asterisks() {
    assert_eq!(clean_block("/** One. */"), "One.");
    assert_eq!(
        clean_block("/**\n * Two\n *   lines.\n */"),
        "Two\n  lines."
    );
    assert_eq!(clean_block("/*! Bang */"), "Bang");
    assert_eq!(clean_block("/***/"), "");
    assert_eq!(clean_block("/**/"), "");
    assert_eq!(clean_block("/**\r\n * crlf\r\n */"), "crlf");
    assert_eq!(clean_block("/** a ****/"), "a");
}

#[test]
fn a_definition_takes_the_jsdoc_touching_it_or_its_one_wrapper() {
    assert_eq!(
        doc_of("/** F */\nfunction f() {}\n", "function_declaration").as_deref(),
        Some("F")
    );
    assert_eq!(
        doc_of("/** E */\nexport function f() {}\n", "function_declaration").as_deref(),
        Some("E")
    );
    assert_eq!(
        doc_of("/** A */\nconst a = () => 1;\n", "arrow_function").as_deref(),
        Some("A")
    );
    assert_eq!(
        doc_of(
            "/** C */\nexports.c = function () {};\n",
            "function_expression"
        )
        .as_deref(),
        Some("C")
    );
    assert_eq!(
        doc_of("class K {\n  /** M */\n  m() {}\n}\n", "method_definition").as_deref(),
        Some("M")
    );
}

#[test]
fn a_definition_takes_no_comment_that_is_not_jsdoc_detached_or_trailing() {
    assert_eq!(
        doc_of("// line\nfunction f() {}\n", "function_declaration"),
        None
    );
    assert_eq!(
        doc_of("/* plain */\nfunction f() {}\n", "function_declaration"),
        None
    );
    assert_eq!(
        doc_of(
            "/** detached */\n\nfunction f() {}\n",
            "function_declaration"
        ),
        None
    );
    assert_eq!(
        doc_of(
            "x(); /** trailing */\nfunction f() {}\n",
            "function_declaration"
        ),
        None
    );
    assert_eq!(
        doc_of(
            "/** @deprecated */\nfunction f() {}\n",
            "function_declaration"
        )
        .as_deref(),
        Some("@deprecated")
    );
    assert_eq!(
        doc_of("/** */\nfunction f() {}\n", "function_declaration"),
        None
    );
    // Two declarators: the comment documents neither.
    assert_eq!(
        doc_of(
            "/** both */\nconst a = () => 1, b = () => 2;\n",
            "arrow_function"
        ),
        None
    );
}

#[test]
fn a_file_takes_the_jsdoc_opening_it_unless_it_touches_a_declaration() {
    assert_eq!(
        module_doc("/** File. */\n\nfunction f() {}\n").as_deref(),
        Some("File.")
    );
    assert_eq!(
        module_doc("#!/usr/bin/env node\n/** After a shebang. */\n\nx();\n").as_deref(),
        Some("After a shebang.")
    );
    assert_eq!(module_doc("/** Touching. */\nfunction f() {}\n"), None);
    assert_eq!(module_doc("/** Touching. */\nexport class C {}\n"), None);
    assert_eq!(module_doc("/** Binding. */\nconst f = () => 1;\n"), None);
    assert_eq!(
        module_doc("/** Value. */\nconst x = 1;\n").as_deref(),
        Some("Value.")
    );
    assert_eq!(module_doc("// Not JSDoc.\n\nx();\n"), None);
    assert_eq!(module_doc("x();\n/** Late. */\n"), None);
    assert_eq!(module_doc(""), None);
}
