//! String literals as `ast.literal_eval` reads them; each expected value is
//! CPython's own.

use super::string_value;
use crate::engine::py::tests::Stub;

fn assert_value(text: &str, value: Option<&str>) {
    assert_eq!(string_value(text, &Stub).as_deref(), value, "{text}");
}

#[test]
fn quotes_prefixes_and_adjacent_literals() {
    assert_value("'a'", Some("a"));
    assert_value("\"a'b\"", Some("a'b"));
    assert_value("'''a'b''c'''", Some("a'b''c"));
    assert_value("''", Some(""));
    assert_value("''''''", Some(""));
    assert_value("'a' \"b\"", Some("ab"));
    assert_value("'a' \\\n 'b'", Some("ab"));
    assert_value("u'a' R'\\d'", Some("a\\d"));
    assert_value(r"r'\''", Some(r"\'"));
}

#[test]
fn what_is_no_str_has_no_value() {
    for text in [
        "b'a'",
        "f'a'",
        "t'a'",
        "rb'a'",
        "'a' b'b'",
        "'a",
        "'''a'",
        "'a\nb'",
        "'a'\n'b'",
        "",
        "'a' + 'b'",
        "'\\'",
        "'\0'",
    ] {
        assert_value(text, None);
    }
}

#[test]
fn escapes_decode_and_the_unknown_ones_stay() {
    assert_value(r"'\x41\u00e9\U0001F600'", Some("Aé😀"));
    assert_value(r"'\101\0\18'", Some("A\0\u{1}8"));
    assert_value(
        r"'\a\b\f\n\r\t\v\\\'\q'",
        Some("\x07\x08\x0c\n\r\t\x0b\\'\\q"),
    );
    assert_value(r"'\N{BULLET}'", Some("•"));
    assert_value("'a\\\nb'", Some("ab"));
    assert_value("'''a\r\nb\rc'''", Some("a\nb\nc"));
    for refused in [
        r"'\x4'",
        r"'\u12'",
        r"'\N{NO}'",
        r"'\N'",
        r"'\U00110000'",
        r"'\ud800'",
    ] {
        assert_value(refused, None);
    }
}
