use tree_sitter::{Parser, Tree};

use super::{imports, package_clause, Import};
use crate::engine::go::language;

fn parse(source: &str) -> Tree {
    let mut parser = Parser::new();
    parser.set_language(&language()).unwrap();
    parser.parse(source, None).unwrap()
}

fn clause(source: &str) -> Option<String> {
    package_clause(parse(source).root_node(), source.as_bytes())
}

fn read_imports(source: &str) -> Vec<(String, String)> {
    imports(parse(source).root_node(), source.as_bytes())
        .into_iter()
        .map(|Import { key, path }| (key, path))
        .collect()
}

fn pairs(expected: &[(&str, &str)]) -> Vec<(String, String)> {
    expected
        .iter()
        .map(|(key, path)| (key.to_string(), path.to_string()))
        .collect()
}

#[test]
fn the_clause_is_the_first_package_name_after_any_comments() {
    assert_eq!(clause("package store\n"), Some("store".into()));
    assert_eq!(
        clause("// Copyright\n/* doc */\n//go:build linux\n\npackage sys_test\n"),
        Some("sys_test".into())
    );
    assert_eq!(
        clause("package main; func main() {}\n"),
        Some("main".into())
    );
}

#[test]
fn a_file_without_a_clause_names_no_package() {
    assert_eq!(clause(""), None);
    assert_eq!(clause("func f() {}\n"), None);
}

#[test]
fn each_import_binds_its_alias_or_the_path_s_last_part() {
    let source = concat!(
        "package p\n\n",
        "import \"fmt\"\n",
        "import (\n",
        "\t\"net/http\"\n",
        "\tstr \"strings\"\n",
        "\t. \"math\"\n",
        "\t_ \"embed\"\n",
        "\t\"example.com/tool/v2/pkg\"\n",
        ")\n",
    );
    assert_eq!(
        read_imports(source),
        pairs(&[
            ("fmt", "fmt"),
            ("http", "net/http"),
            ("str", "strings"),
            (".math", "math"),
            ("embed", "embed"),
            ("pkg", "example.com/tool/v2/pkg"),
        ])
    );
}

#[test]
fn a_raw_string_path_and_an_empty_path_import_nothing() {
    // Python reads interpreted string literals only.
    let source = "package p\n\nimport (\n\t`fmt`\n\t\"\"\n\t\"os\"\n)\n";
    assert_eq!(read_imports(source), pairs(&[("os", "os")]));
}

#[test]
fn imports_keep_the_order_the_file_writes_them_in() {
    let source = "package p\n\nimport \"b\"\nimport \"a\"\n\nfunc f() {}\n\nimport \"c\"\n";
    let keys: Vec<String> = read_imports(source)
        .into_iter()
        .map(|(key, _)| key)
        .collect();
    assert_eq!(keys, ["b", "a", "c"]);
}

#[test]
fn text_that_is_not_utf8_is_replaced_as_python_decodes_it() {
    let source = b"package p\xff\n\nimport \"a\xffb\"\n";
    let tree = {
        let mut parser = Parser::new();
        parser.set_language(&language()).unwrap();
        parser.parse(source, None).unwrap()
    };
    let found = imports(tree.root_node(), source);
    assert_eq!(found.len(), 1);
    assert_eq!(found[0].path, "a\u{fffd}b");
    assert_eq!(found[0].key, "a\u{fffd}b");
}
