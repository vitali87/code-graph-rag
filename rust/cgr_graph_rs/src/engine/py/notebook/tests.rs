//! The cases of `codebase_rag/tests/test_notebook_reader.py`, and the ones of
//! the JSON and of the layout that no notebook Jupyter writes has.
//! `codebase_rag/tests/test_python_engine_notebook.py` compares the reader
//! with Python's.

use super::{number, read, Skipped};

/// The notebook of `cells`, each the JSON of a cell's source, one line of the
/// file for each.
fn notebook(cells: &[&str], metadata: &str) -> Vec<u8> {
    let cells: Vec<String> = cells
        .iter()
        .map(|source| format!("{{\"cell_type\": \"code\", \"source\": {source}}}"))
        .collect();
    format!(
        "{{\"cells\": [\n{}\n], \"metadata\": {{{metadata}}}, \"nbformat\": 4}}",
        cells.join(",\n")
    )
    .into_bytes()
}

fn source(data: &[u8]) -> Result<String, Skipped> {
    read(data, &char::is_alphanumeric).map(|source| String::from_utf8(source).unwrap())
}

/// A cell's lines as Jupyter writes them, each a string on its own line.
fn cell(lines: &[&str]) -> String {
    let lines: Vec<String> = lines
        .iter()
        .map(|line| {
            let escaped = line.replace('\\', "\\\\").replace('"', "\\\"");
            format!("\"{escaped}\\n\"")
        })
        .collect();
    format!("[\n{}\n]", lines.join(",\n"))
}

/// What the lines of one cell are read as.
fn read_lines(lines: &[&str]) -> Vec<String> {
    let text = source(&notebook(&[&cell(lines)], "")).unwrap();
    text.lines()
        .filter(|line| !line.is_empty())
        .map(str::to_owned)
        .collect()
}

#[test]
fn each_line_of_code_stands_on_its_own_line_of_the_notebook() {
    let data = notebook(
        &[
            &cell(&["import os", "", "def f():", "    pass"]),
            &cell(&["f()"]),
        ],
        "",
    );
    let written = String::from_utf8(data.clone()).unwrap();
    let text = source(&data).unwrap();

    let line_of = |text: &str, held: &str| text.lines().position(|line| line.contains(held));
    for code in ["import os", "def f():", "    pass", "f()"] {
        assert_eq!(line_of(&text, code), line_of(&written, code), "{code}");
    }
    assert_eq!(text.lines().filter(|line| !line.is_empty()).count(), 4);
}

#[test]
fn the_lines_of_one_string_move_down_past_one_another() {
    let data = notebook(&["\"a = 1\\r\\nb = 2\\rc = 3\"", "\"d = 4\""], "");

    assert_eq!(source(&data).unwrap(), "\na = 1\nb = 2\nc = 3\nd = 4\n");
}

#[test]
fn strings_of_one_line_of_code_join_on_the_line_of_the_first() {
    let data = notebook(&["[\n\"a\",\n\"\",\n\" = 1\",\n\"2\\nb = 3\"]"], "");

    assert_eq!(source(&data).unwrap(), "\n\na = 12\n\n\nb = 3\n");
}

#[test]
fn escapes_are_json_s_and_a_lone_surrogate_is_a_question_mark() {
    let data = notebook(
        &[
            r#""a = '\u00e9\ud83d\ude00\ud800\/\t\"\\'""#,
            "\"b = '\u{e9}'\"",
        ],
        "",
    );

    let text = source(&data).unwrap();
    assert_eq!(text, "\na = '\u{e9}\u{1f600}?/\t\"\\'\nb = '\u{e9}'\n");
    for broken in [r#""\x""#, r#""\u12""#, "\"a\tb\"", "\"a\nb\""] {
        assert_eq!(source(&notebook(&[broken], "")), Err(Skipped::Malformed));
    }
}

#[test]
fn only_code_cells_are_read_and_the_rest_is_skipped() {
    let data = br#"{"nbformat_minor": 5, "cells": [
        7, {"source": "a = 1", "cell_type": "code", "outputs": [{"text": ["]}", "\\\"{"]}]},
        {"source": "b = 1", "cell_type": "markdown"},
        {"cell_type": "markdown", "source": {"no": "source"}},
        {"cell_type": "code"}, {"cell_type": 3, "source": "c = 1"}, {},
        {"cell_type": "code", "source": "d = 1", "execution_count": null}
    ], "nbformat": 4, "metadata": null}"#;

    let text = source(data).unwrap();

    let code: Vec<&str> = text.lines().filter(|line| !line.is_empty()).collect();
    assert_eq!(code, ["a = 1", "d = 1"]);
    assert_eq!(text.lines().position(|line| line == "d = 1"), Some(5));
}

#[test]
fn ipython_s_own_syntax_is_blanked_where_a_statement_starts() {
    let written = [
        ("%matplotlib inline", "pass"),
        ("%%time", "pass"),
        ("    !cp {f} out/", "    pass"),
        ("?help", "pass"),
        ("files = !ls", "pass"),
        ("\u{e9}t\u{e9}.a[0], b = %sx ls", "pass"),
        ("a != b", "a != b"),
        ("a = b", "a = b"),
        ("a = %5", "a = %5"),
        ("f(x) = !ls", "f(x) = !ls"),
        ("= !ls", "= !ls"),
        ("%", "%"),
        ("%%%time", "%%%time"),
        ("!= 1", "!= 1"),
        ("a = '!b' # (", "a = '!b' # ("),
        ("!ls 'a (", "pass"),
        ("b = 1", "b = 1"),
    ];
    let lines: Vec<&str> = written.iter().map(|(line, _)| *line).collect();

    assert_eq!(read_lines(&lines), written.map(|(_, read)| read));
}

#[test]
fn the_same_text_inside_a_string_brackets_or_a_continuation_is_python() {
    let lines = [
        "doc = \"\"\"",
        "%matplotlib inline",
        "files = !ls",
        "\\\"\"\"",
        "!still inside",
        "\"\"\"",
        "total = (a[{",
        "    % b",
        "    != c}])",
        "rest = a \\",
        "    %divisor()",
        "s = 'one \\",
        "%not a magic'",
        "t = 'closed by its line",
    ];
    assert_eq!(read_lines(&lines), lines);

    let after = [&lines[..], &["!ls"]].concat();
    assert_eq!(read_lines(&after).last().unwrap(), "pass");
}

#[test]
fn a_cell_handed_to_something_else_is_no_python() {
    for (magic, kept) in [
        ("%%bash", false),
        ("  %%html", false),
        ("%%timeit\u{e9}", false),
        ("%%timeit -n 1", true),
        ("%%capture", true),
        ("%% time", true),
        ("%time", true),
    ] {
        let read = read_lines(&["", magic, "a = 1"]);
        assert_eq!(
            read.last().is_some_and(|line| line == "a = 1"),
            kept,
            "{magic}"
        );
    }
}

#[test]
fn a_notebook_of_another_kernel_is_not_python() {
    let of = |metadata: &str| source(&notebook(&["\"x = 1\""], metadata)).map(|_| ());
    for python in [
        "",
        r#""language_info": {"name": "Python"}"#,
        r#""language_info": {"name": " ipython3 "}, "kernelspec": {"language": "R"}"#,
        r#""language_info": {"name": "R", "name": "python"}"#,
        r#""language_info": {"name": 3}"#,
        r#""language_info": "R""#,
        r#""language_info": {"name": ""}, "kernelspec": {"language": "python2"}"#,
    ] {
        assert_eq!(of(python), Ok(()), "{python}");
    }
    for (other, name) in [
        (r#""kernelspec": {"language": "R", "name": "ir"}"#, "R"),
        (r#""language_info": {"name": "julia"}"#, "julia"),
        (r#""language_info": {"name": " "}"#, " "),
        (r#""kernelspec": {"language": ""}"#, ""),
    ] {
        assert_eq!(of(other), Err(Skipped::NotPython(name.to_owned())));
    }
}

#[test]
fn what_is_no_nbformat_4_document_is_malformed() {
    let good: [&[u8]; 4] = [
        b"{\"cells\": [], \"nbformat\": 4}\r\n \t\n",
        b"\xef\xbb\xbf{\"cells\": [], \"nbformat\": 4}",
        b"{\"cells\": [1], \"cells\": [], \"nbformat\": 3, \"nbformat\": 4}",
        // Which bracket closes what is skipped is not asked.
        b"{\"cells\": [[}], \"nbformat\": 4}",
    ];
    for data in good {
        assert_eq!(source(data), Ok(String::new()));
    }
    let bad: [&[u8]; 16] = [
        b"",
        b"[]",
        b"{}",
        b"{\"nbformat\": 4}",
        b"{\"cells\": []}",
        b"{\"cells\": [], \"nbformat\": 3}",
        b"{\"cells\": [], \"nbformat\": 4.0}",
        b"{\"cells\": [], \"nbformat\": \"4\"}",
        b"{\"cells\": {}, \"nbformat\": 4}",
        b"{\"cells\": [], \"nbformat\": 4} trailing",
        b"{\"cells\": [], \"nbformat\": 4,}",
        b"{\"cells\": [1,], \"nbformat\": 4}",
        b"{\"cells\": [[], \"nbformat\": 4}",
        b"{\"cells\": [{\"cell_type\": \"code\", \"source\": 4}], \"nbformat\": 4}",
        b"{\"cells\": [{\"cell_type\": \"code\", \"source\": [4]}], \"nbformat\": 4}",
        b"{\"cells\": [], \"nbformat\": 4, \"open",
    ];
    for data in bad {
        let shown = String::from_utf8_lossy(data);
        assert_eq!(source(data), Err(Skipped::Malformed), "{shown}");
    }
}

#[test]
fn bytes_that_are_no_utf_8_are_replaced() {
    let data =
        b"{\"cells\": [{\"cell_type\": \"code\", \"source\": \"a = '\xff'\"}], \"nbformat\": 4}";

    assert_eq!(source(data).unwrap(), "a = '\u{fffd}'\n");
}

#[test]
fn a_number_is_as_long_as_json_reads_it() {
    for (text, length) in [
        ("0", Some(1)),
        ("-0", Some(2)),
        ("12", Some(2)),
        ("1.5", Some(3)),
        ("-2.5E-3", Some(7)),
        ("0.5e+10,", Some(7)),
        ("01", Some(1)),
        ("1.", Some(1)),
        ("1e", Some(1)),
        ("1e+", Some(1)),
        (".5", None),
        ("+1", None),
        ("-", None),
        ("", None),
    ] {
        assert_eq!(number(text.as_bytes()), length, "{text}");
    }
}
