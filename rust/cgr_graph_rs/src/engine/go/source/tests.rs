use super::grammar_bytes;

fn utf16(text: &str, little: bool) -> Vec<u8> {
    let mut bytes = if little {
        vec![0xFF, 0xFE]
    } else {
        vec![0xFE, 0xFF]
    };
    for unit in text.encode_utf16() {
        bytes.extend(if little {
            unit.to_le_bytes()
        } else {
            unit.to_be_bytes()
        });
    }
    bytes
}

fn utf32(text: &str, little: bool) -> Vec<u8> {
    let mut bytes = if little {
        vec![0xFF, 0xFE, 0x00, 0x00]
    } else {
        vec![0x00, 0x00, 0xFE, 0xFF]
    };
    for c in text.chars() {
        let value = c as u32;
        bytes.extend(if little {
            value.to_le_bytes()
        } else {
            value.to_be_bytes()
        });
    }
    bytes
}

const TEXT: &str = "package caf\u{e9}\n\nimport \"fmt\" // \u{1f600}\n";

#[test]
fn a_wide_source_is_parsed_as_its_text_in_utf8() {
    for little in [true, false] {
        assert_eq!(grammar_bytes(utf16(TEXT, little)), TEXT.as_bytes());
        assert_eq!(grammar_bytes(utf32(TEXT, little)), TEXT.as_bytes());
    }
}

#[test]
fn any_other_source_is_parsed_as_it_is() {
    for source in [
        TEXT.as_bytes().to_vec(),
        b"\xEF\xBB\xBFpackage p\n".to_vec(),
        b"\xFFpackage p\n".to_vec(),
        Vec::new(),
    ] {
        assert_eq!(grammar_bytes(source.clone()), source);
    }
}

#[test]
fn a_wide_source_that_does_not_decode_is_parsed_as_it_is() {
    let odd = [utf16(TEXT, true), vec![0x41]].concat();
    let lone_surrogate = [vec![0xFF, 0xFE], vec![0x00, 0xD8, 0x41, 0x00]].concat();
    let past_unicode = [vec![0x00, 0x00, 0xFE, 0xFF], vec![0x00, 0x11, 0x00, 0x00]].concat();
    let utf32_surrogate = [vec![0xFF, 0xFE, 0x00, 0x00], vec![0x00, 0xD8, 0x00, 0x00]].concat();
    for source in [odd, lone_surrogate, past_unicode, utf32_surrogate] {
        assert_eq!(grammar_bytes(source.clone()), source);
    }
}
