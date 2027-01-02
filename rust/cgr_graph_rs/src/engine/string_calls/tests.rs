use super::*;

fn callable(qualified_name: &str, is_method: bool) -> Callable {
    Callable {
        qualified_name: qualified_name.to_owned(),
        is_method,
    }
}

fn target(written: &str) -> Option<String> {
    literal_target(written)
}

#[test]
fn a_literal_names_the_routine_as_postgresql_folds_it() {
    for (written, expected) in [
        ("'usp_Invoice'", Some("usp_invoice")),
        ("\"App.Usp_X\"", Some("app.usp_x")),
        ("`app.\"My.Func\"`", Some("app.My\u{2024}Func")),
        // Whitespace outside the quotes separates the parts; inside, it
        // is part of the name.
        ("'app . \"MyFunc\"'", Some("app.MyFunc")),
        ("'\"app\" . \"MyFunc\"'", Some("app.MyFunc")),
        ("'\" MyFunc \"'", Some(" MyFunc ")),
        ("'\"a\"\"b\"'", Some("a\"b")),
        ("'..x..'", Some("x")),
        ("  'x'  ", Some("x")),
        ("''", None),
        ("'  '", None),
        ("'.'", None),
        ("'", None),
        ("name", None),
        ("'a\"", None),
        ("`usp_${kind}`", None),
        ("'usp_%s'", None),
    ] {
        assert_eq!(target(written).as_deref(), expected, "{written}");
    }
}

#[test]
fn an_escape_is_read_as_the_string_the_program_runs_with() {
    for (written, expected) in [
        (r"'usp\u005finvoice'", Some("usp_invoice")),
        (r"'usp\u{5f}invoice'", Some("usp_invoice")),
        (r"'usp\x5Finvoice'", Some("usp_invoice")),
        (r"'usp\137invoice'", Some("usp_invoice")),
        (r"'usp\U0000005finvoice'", Some("usp_invoice")),
        // Two backslashes are one, and what follows is text.
        (r"'a\\u{5f}b'", Some(r"a\u{5f}b")),
        // An unknown escape stays as written.
        (r"'a\qb'", Some(r"a\qb")),
        ("'caf\u{e9}\\x5f\u{4e2d}'", Some("caf\u{e9}_\u{4e2d}")),
        (r"'a\x5'", None),
        (r"'a\x+5'", None),
        (r"'a\u{110000}'", None),
        (r"'a\ud800'", None),
        (r"'a\N{DIGIT ONE}'", None),
        (r"'a\'", None),
    ] {
        assert_eq!(target(written).as_deref(), expected, "{written}");
    }
}

#[test]
fn a_jdbc_escape_expression_names_the_routine_it_calls() {
    for (written, expected) in [
        ("\"{call usp_x(?)}\"", Some("usp_x")),
        ("\"{ ? = CALL App.fn(?, ?) }\"", Some("app.fn")),
        ("\"{call usp_x}\"", Some("usp_x")),
        // No call, or no routine: the text itself is the name.
        ("\"{callusp_x}\"", Some("{callusp_x}")),
        ("\"{call }\"", Some("{call }")),
        ("\"{? call x}\"", Some("{? call x}")),
        ("\"{call usp_x(?)\"", Some("{call usp_x(?)")),
    ] {
        assert_eq!(target(written).as_deref(), expected, "{written}");
    }
}

#[test]
fn a_name_finds_functions_and_methods_by_their_whole_trailing_parts() {
    let calls = StringCalls::new(
        vec![("callSp".to_owned(), 0)],
        [
            (
                "refresh".to_owned(),
                vec![
                    callable("p.b.app.refresh", false),
                    callable("p.a.app.refresh", true),
                    callable("p.a.myapp.refresh", false),
                ],
            ),
            // A name that finds a class alone finds nothing to call.
            ("odd.name".to_owned(), vec![]),
            ("name".to_owned(), vec![callable("p.odd.name", false)]),
        ],
    );
    let found = |suffix: &str| -> Vec<String> {
        calls
            .ending_with(suffix)
            .into_iter()
            .map(|callable| callable.qualified_name.clone())
            .collect()
    };
    assert_eq!(
        found("refresh"),
        ["p.a.app.refresh", "p.a.myapp.refresh", "p.b.app.refresh"]
    );
    assert_eq!(found("app.refresh"), ["p.a.app.refresh", "p.b.app.refresh"]);
    assert_eq!(found("odd.name"), [""; 0]);
    assert_eq!(found("absent"), [""; 0]);
    assert_eq!(found("absent.refresh"), [""; 0]);
}

#[test]
fn a_dispatcher_is_matched_on_its_last_name_and_its_declared_argument() {
    let source = br#"package p

func f() {
	db.callSp(ctx, /* why */ "app.refresh")
	callSp("app.refresh")
	other(ctx, "app.refresh")
	callSp[Row](ctx, "app.refresh")
	callSp(ctx, name)
}
"#;
    let calls = StringCalls::new(vec![("callSp".to_owned(), 1), ("callSp".to_owned(), 0)], []);
    let tree = crate::engine::go::go_parser()
        .and_then(|mut parser| parser.parse(source, None))
        .expect("Go parses");
    let mut found = Vec::new();
    let mut stack = vec![tree.root_node()];
    while let Some(node) = stack.pop() {
        if node.kind() == "call_expression" {
            let name = node
                .child_by_field_name("function")
                .map(|callee| String::from_utf8_lossy(&source[callee.byte_range()]).into_owned())
                .unwrap_or_default();
            let name = name.trim_end_matches("[Row]");
            found.push((
                node.start_position().row,
                calls.target_name(node, name, source),
            ));
        }
        let mut cursor = node.walk();
        stack.extend(node.named_children(&mut cursor));
    }
    found.sort();
    let refresh = Some("app.refresh".to_owned());
    assert_eq!(
        found,
        [
            (3, refresh.clone()),
            (4, None),
            (5, None),
            (6, refresh),
            (7, None)
        ]
    );
}
