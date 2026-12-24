//! JSDoc as pass 2 reads it: a block opened `/**` or `/*!` directly above a
//! definition or the one declaration wrapping it, and above a file's first
//! statement when it touches no declaration.

use std::time::{Duration, Instant};

use tree_sitter::Node;

use super::*;
use crate::engine::js_ts::{Grammar, Parsers};

/// What cleaning a long block may take on a debug build, far past what it
/// takes.
const LONG_BLOCK_BUDGET: Duration = Duration::from_secs(10);
/// How many functions a generated declaration binds: counting the
/// declaration's children again for each, to tell whether it wraps one
/// function alone, takes the square of their number, minutes on a debug
/// build.
const MANY: usize = 50_000;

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
fn a_block_keeps_its_inner_blank_lines_and_an_all_blank_one_is_empty() {
    assert_eq!(
        clean_block("/**\n *\n * a\n *\n *\n * b\n *\n */"),
        "a\n\n\nb"
    );
    assert_eq!(clean_block("/**\n *\n *   \n */"), "");
}

#[test]
fn a_block_of_many_blank_lines_is_cleaned_in_one_pass() {
    // Dropping the blank lines one at a time from the front shifted the
    // rest each time, which for these 400,000 took a minute where one pass
    // takes a moment.
    let blank = " *\n".repeat(200_000);
    let block = format!("/**\n{blank} * text\n *\n * more\n{blank} */");
    let started = Instant::now();

    let cleaned = clean_block(&block);

    let elapsed = started.elapsed();
    assert!(elapsed < LONG_BLOCK_BUDGET, "{elapsed:?}");
    assert_eq!(cleaned, "text\n\nmore");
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

#[test]
fn each_of_many_functions_one_declaration_binds_climbs_it_once() {
    // `const f0 = () => 0, f1 = () => 0, ...`: each arrow climbs to its
    // declarator, and not past the declaration, which binds many; the doc
    // above it is none of theirs. One declarator alone takes the doc.
    let bindings: Vec<String> = (0..MANY).map(|k| format!("f{k} = () => {k}")).collect();
    let source = format!(
        "/** Many. */\nconst {};\n/** One. */\nconst g = () => 0;\n",
        bindings.join(", ")
    );
    let found = with_tree(&source, |root, bytes| {
        let mut arrows = Vec::new();
        let mut pending = vec![root];
        while let Some(node) = pending.pop() {
            if node.kind() == "arrow_function" {
                arrows.push(node);
            }
            pending.extend(children(node));
        }
        let index = SiblingIndex::default();
        let started = Instant::now();
        let docs: Vec<Option<String>> = arrows
            .iter()
            .map(|arrow| definition_docstring(*arrow, bytes, &index))
            .collect();
        let elapsed = started.elapsed();
        assert!(elapsed < LONG_BLOCK_BUDGET, "{elapsed:?}");
        docs
    });

    assert_eq!(found.len(), MANY + 1);
    assert_eq!(found.iter().filter(|doc| doc.is_some()).count(), 1);
    assert!(found.contains(&Some("One.".to_owned())));
}
