//! What a Python string literal holds, as `ast.literal_eval` reads its text:
//! adjacent literals join and escapes decode, so `"_foo" "bar"` is `_foobar`
//! and `"\x5fapi"` is `_api`. `exports` reads the names `__all__` lists with
//! it (`_string_values` in `codebase_rag/parsers/export_detection.py`).
//!
//! A character escaped by its name (`\N{LOW LINE}`) is one the interpreter's
//! own Unicode tables name, so `Names` asks it.

/// Finds a character by the name Unicode gives it, as `\N{name}` does in the
/// interpreter that runs cgr; None for a name it does not know.
pub trait Names {
    fn character(&self, name: &str) -> Option<char>;
}

/// How a literal opens: its quote, whether it takes three, and whether its
/// escapes stay as they are written.
struct Opening {
    quote: char,
    triple: bool,
    raw: bool,
}

/// The text of a node that is a string or several side by side; None where
/// `ast.literal_eval` gives no `str`: bytes, an f-string or a t-string, an
/// escape Python refuses, or text that is no literal by itself (parts on
/// lines of their own, which only brackets around them join). None too for a
/// lone surrogate, which is no part of any name the source spells.
pub fn string_value(text: &str, names: &dyn Names) -> Option<String> {
    if text.contains('\0') {
        return None;
    }
    // Python reads every line end as a newline, inside a string too.
    let text = text.replace("\r\n", "\n").replace('\r', "\n");
    let mut value = String::new();
    let mut rest = past_blanks(&text);
    if rest.is_empty() {
        return None;
    }
    while !rest.is_empty() {
        let (opening, inside) = opened(rest)?;
        let (content, after) = closed(inside, &opening)?;
        if opening.raw {
            value.push_str(content);
        } else {
            unescape(content, names, &mut value)?;
        }
        rest = past_blanks(after);
    }
    Some(value)
}

/// `text` past the blanks and the line joins (a backslash before a newline)
/// it starts with.
fn past_blanks(text: &str) -> &str {
    let mut rest = text;
    loop {
        let next = rest.trim_start_matches([' ', '\t', '\x0c']);
        let next = next.strip_prefix("\\\n").unwrap_or(next);
        if next.len() == rest.len() {
            return rest;
        }
        rest = next;
    }
}

/// The literal `text` opens with and what follows its quotes; None for one
/// that holds no `str`.
fn opened(text: &str) -> Option<(Opening, &str)> {
    let at = text.find(['"', '\''])?;
    let raw = match &text[..at] {
        "" | "u" | "U" => false,
        "r" | "R" => true,
        _ => return None,
    };
    let rest = &text[at..];
    let quote = rest.chars().next()?;
    let triple = rest.starts_with(if quote == '"' { "\"\"\"" } else { "'''" });
    let opening = Opening { quote, triple, raw };
    Some((opening, &rest[if triple { 3 } else { 1 }..]))
}

/// What the literal holds, up to its closing quotes, and what follows them;
/// None where it does not close, or a line ends in one of a single line.
fn closed<'s>(text: &'s str, opening: &Opening) -> Option<(&'s str, &'s str)> {
    let mut chars = text.char_indices();
    while let Some((at, character)) = chars.next() {
        if character == '\\' {
            // What a backslash precedes never closes the string, not even
            // in a raw one.
            chars.next()?;
        } else if character == '\n' && !opening.triple {
            return None;
        } else if character == opening.quote {
            let after = &text[at..];
            let width = if opening.triple { 3 } else { 1 };
            if after.len() >= width
                && after
                    .bytes()
                    .take(width)
                    .all(|byte| byte == after.as_bytes()[0])
            {
                return Some((&text[..at], &after[width..]));
            }
        }
    }
    None
}

/// `content` with its escapes decoded, added to `value`; None for one Python
/// refuses.
fn unescape(content: &str, names: &dyn Names, value: &mut String) -> Option<()> {
    let mut rest = content;
    while let Some(at) = rest.find('\\') {
        value.push_str(&rest[..at]);
        let escaped = rest[at + 1..].chars().next()?;
        rest = &rest[at + 1 + escaped.len_utf8()..];
        match escaped {
            '\n' => {}
            '\\' | '\'' | '"' => value.push(escaped),
            'a' => value.push('\x07'),
            'b' => value.push('\x08'),
            'f' => value.push('\x0c'),
            'n' => value.push('\n'),
            'r' => value.push('\r'),
            't' => value.push('\t'),
            'v' => value.push('\x0b'),
            '0'..='7' => {
                let more = rest
                    .bytes()
                    .take(2)
                    .take_while(|byte| matches!(byte, b'0'..=b'7'))
                    .count();
                let code = rest[..more]
                    .chars()
                    .fold(escaped.to_digit(8)?, |code, digit| {
                        code * 8 + digit.to_digit(8).unwrap_or_default()
                    });
                value.push(char::from_u32(code)?);
                rest = &rest[more..];
            }
            'x' | 'u' | 'U' => {
                let width = match escaped {
                    'x' => 2,
                    'u' => 4,
                    _ => 8,
                };
                let digits = rest
                    .get(..width)
                    .filter(|digits| digits.bytes().all(|byte| byte.is_ascii_hexdigit()))?;
                value.push(char::from_u32(u32::from_str_radix(digits, 16).ok()?)?);
                rest = &rest[width..];
            }
            'N' => {
                let (name, after) = rest.strip_prefix('{')?.split_once('}')?;
                value.push(names.character(name)?);
                rest = after;
            }
            _ => {
                value.push('\\');
                value.push(escaped);
            }
        }
    }
    value.push_str(rest);
    Some(())
}

#[cfg(test)]
mod tests;
