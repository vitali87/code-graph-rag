//! What one Go file states for the project index on its own, read from its
//! tree: its `package` clause (`extract_package_name` in
//! `codebase_rag/parsers/go/utils.py`) and its imports
//! (`_parse_go_imports` in `codebase_rag/parsers/import_processor.py`),
//! each the way Python's pass 2 reads it.
//!
//! Text is decoded as `safe_decode_text` decodes it, invalid UTF-8 replaced.

use std::borrow::Cow;

use tree_sitter::Node;

#[cfg(test)]
mod tests;

use super::syntax::{
    DOT, IMPORT_DECLARATION, IMPORT_SPEC, IMPORT_SPEC_LIST, INTERPRETED_STRING_LITERAL,
    PACKAGE_CLAUSE, PACKAGE_IDENTIFIER,
};

/// Around an interpreted string literal; stripped from both ends, every
/// one of them, as `str.strip('"')` strips.
const QUOTE: char = '"';
/// Between an import path's parts.
const SLASH: char = '/';
/// What a dot import's key starts with: no identifier holds it, so a bare
/// name looked up later can tell the key apart from a package's
/// (`cs.SEPARATOR_DOT`).
const DOT_IMPORT_PREFIX: char = '.';

/// The text of `node` in `source`, invalid UTF-8 replaced.
fn text<'a>(node: Node<'_>, source: &'a [u8]) -> Cow<'a, str> {
    String::from_utf8_lossy(&source[node.byte_range()])
}

/// The name in the file's first `package` clause that has one, as
/// `extract_package_name` reads it: None when no clause names a package.
/// An empty name (a missing identifier the parser put in) is returned as
/// it is; Python records no clause for it.
pub fn package_clause(root: Node<'_>, source: &[u8]) -> Option<String> {
    let mut clauses = root.walk();
    for clause in root.named_children(&mut clauses) {
        if clause.kind() != PACKAGE_CLAUSE {
            continue;
        }
        let mut idents = clause.walk();
        for ident in clause.named_children(&mut idents) {
            if ident.kind() == PACKAGE_IDENTIFIER {
                return Some(text(ident, source).into_owned());
            }
        }
    }
    None
}

/// One import as the file writes it: the key it binds (its alias, else
/// the path's last part; a dot import's prefixed with `.`), and its path.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Import {
    pub key: String,
    pub path: String,
}

/// The import of one `import_spec`, `_parse_go_import_spec`: None when it
/// names no path. Its children are read in order, so a later one of a kind
/// replaces an earlier one, as Python's loop assigns them.
fn spec_import(spec: Node<'_>, source: &[u8]) -> Option<Import> {
    let mut alias: Option<String> = None;
    let mut path: Option<String> = None;
    let mut is_dot = false;
    let mut cursor = spec.walk();
    for child in spec.children(&mut cursor) {
        match child.kind() {
            PACKAGE_IDENTIFIER => alias = Some(text(child, source).into_owned()),
            DOT => is_dot = true,
            INTERPRETED_STRING_LITERAL => {
                path = Some(text(child, source).trim_matches(QUOTE).to_owned());
            }
            _ => {}
        }
    }
    let path = path.filter(|path| !path.is_empty())?;
    let package = match alias {
        Some(alias) if !alias.is_empty() => alias,
        _ => path.rsplit(SLASH).next().unwrap_or_default().to_owned(),
    };
    let key = if is_dot {
        format!("{DOT_IMPORT_PREFIX}{package}")
    } else {
        package
    };
    Some(Import { key, path })
}

/// The imports of one `import_declaration`: its specs, alone or in a
/// parenthesised list, in order.
fn declaration_imports(declaration: Node<'_>, source: &[u8], imports: &mut Vec<Import>) {
    let mut cursor = declaration.walk();
    for child in declaration.children(&mut cursor) {
        match child.kind() {
            IMPORT_SPEC => imports.extend(spec_import(child, source)),
            IMPORT_SPEC_LIST => {
                let mut specs = child.walk();
                for spec in child.children(&mut specs) {
                    if spec.kind() == IMPORT_SPEC {
                        imports.extend(spec_import(spec, source));
                    }
                }
            }
            _ => {}
        }
    }
}

/// Every import of the file, in the order its declarations start: the
/// imports query captures each `import_declaration` wherever the tree holds
/// one, an error's inside included, and Python sorts the captures by where
/// they start and end. Declarations never nest, so that is the tree's own
/// order.
pub fn imports(root: Node<'_>, source: &[u8]) -> Vec<Import> {
    let mut found = Vec::new();
    let mut cursor = root.walk();
    let mut descend = true;
    loop {
        let node = cursor.node();
        if descend && node.kind() == IMPORT_DECLARATION {
            declaration_imports(node, source, &mut found);
        }
        if descend && cursor.goto_first_child() {
            continue;
        }
        if cursor.goto_next_sibling() {
            descend = true;
            continue;
        }
        if !cursor.goto_parent() {
            break;
        }
        descend = false;
    }
    found
}
