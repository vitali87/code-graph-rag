//! The bytes a Go file is parsed from: what `grammar_bytes` in
//! `codebase_rag/utils/source_encoding.py` hands tree-sitter for any
//! language but Python. A file marked as UTF-16 or UTF-32 by its byte-order
//! mark is decoded strictly in the order the mark names and parsed as UTF-8,
//! the mark dropped, so its declarations are found (#3153); any other file,
//! and one whose text does not decode, is parsed as the bytes it holds.

#[cfg(test)]
mod tests;

/// The marks, checked in this order: the UTF-32 little-endian mark begins
/// with the UTF-16 one.
const UTF32_LE: &[u8] = &[0xFF, 0xFE, 0x00, 0x00];
const UTF32_BE: &[u8] = &[0x00, 0x00, 0xFE, 0xFF];
const UTF16_LE: &[u8] = &[0xFF, 0xFE];
const UTF16_BE: &[u8] = &[0xFE, 0xFF];

/// The width and byte order a mark names.
#[derive(Clone, Copy)]
enum Wide {
    Utf32 { little: bool },
    Utf16 { little: bool },
}

/// The text after the mark, as Python's strict codec decodes it: None for
/// a length the width does not divide, an unpaired surrogate, or a UTF-32
/// unit that is no character.
fn decode(text: &[u8], wide: Wide) -> Option<String> {
    match wide {
        Wide::Utf32 { little } => {
            if !text.len().is_multiple_of(4) {
                return None;
            }
            text.chunks_exact(4)
                .map(|unit| {
                    let bytes = [unit[0], unit[1], unit[2], unit[3]];
                    let value = if little {
                        u32::from_le_bytes(bytes)
                    } else {
                        u32::from_be_bytes(bytes)
                    };
                    char::from_u32(value)
                })
                .collect()
        }
        Wide::Utf16 { little } => {
            if !text.len().is_multiple_of(2) {
                return None;
            }
            let units = text.chunks_exact(2).map(|unit| {
                let bytes = [unit[0], unit[1]];
                if little {
                    u16::from_le_bytes(bytes)
                } else {
                    u16::from_be_bytes(bytes)
                }
            });
            char::decode_utf16(units).collect::<Result<String, _>>().ok()
        }
    }
}

/// `source` as Python parses a Go file of these bytes.
pub fn grammar_bytes(source: Vec<u8>) -> Vec<u8> {
    let marks = [
        (UTF32_LE, Wide::Utf32 { little: true }),
        (UTF32_BE, Wide::Utf32 { little: false }),
        (UTF16_LE, Wide::Utf16 { little: true }),
        (UTF16_BE, Wide::Utf16 { little: false }),
    ];
    let Some((mark, wide)) = marks
        .into_iter()
        .find(|(mark, _)| source.starts_with(mark))
    else {
        return source;
    };
    match decode(&source[mark.len()..], wide) {
        Some(text) => text.into_bytes(),
        None => source,
    }
}
