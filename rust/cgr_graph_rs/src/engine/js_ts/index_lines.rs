//! The project index hand-off's JS/TS sections (`index.txt`, format
//! version 3; `codebase_rag/handoff.py`), written from the fold's index as
//! Python writes them from its registries: each JS/TS module, each
//! definition the JS/TS files registered with its label, each simple name
//! with the JS/TS definitions it finds, each JS/TS module's import map and
//! each JS/TS class's parents, then JS/TS's own tables: each exported name
//! (`js_export`), the sources of each module's `export *` statements in the
//! order its map holds them (`js_star_export`), the ESM default and the
//! CommonJS whole-module exports, and the start bytes of each TypeScript
//! module's folded overload signatures (`ts_overload`).
//!
//! Each line is `kind<TAB>key<TAB>value`, the value JSON as
//! `canonical_json` writes it (sorted keys, no ASCII escaping, no spaces),
//! every line sorted after the header, `\n` after each. With the run's
//! module resolution (`resolved_text`), what it read beside the source as
//! well: each workspace package's folder (`js_package`) and each tsconfig's
//! rules with its place in the order found (`js_tsconfig`).

use std::collections::BTreeSet;

use super::fold::Folded;
use super::resolve::{workspace, Resolver};
use super::tables::Exports;
use crate::engine::ignore::string_from_code_points;
use crate::engine::merge::ProjectIndex;
use crate::json_text::push_utf8_string;

/// The header: the file and its format version (`cs.HANDOFF_HEADER`,
/// `cs.HANDOFF_FORMAT_VERSIONS`).
pub const HEADER: &str = "# cgr handoff index.txt 3";
const TAB: char = '\t';
/// The first lone surrogate a str holds, U+D800.
const FIRST_SURROGATE: u32 = 0xD800;
const LINE_FEED: char = '\n';
/// What a module's `export *` sources are held under in its map
/// (`cs.IMPORTED_NAME_WILDCARD`).
const WILDCARD: char = '*';

/// The kinds of line written (`cs.HandoffKind`'s values).
const MODULE: &str = "module";
const DEFINITION: &str = "definition";
const SIMPLE_NAME: &str = "simple_name";
const IMPORTS: &str = "imports";
const INHERITS: &str = "inherits";
const JS_EXPORT: &str = "js_export";
const JS_STAR_EXPORT: &str = "js_star_export";
const JS_DEFAULT_EXPORT: &str = "js_default_export";
const JS_COMMONJS_EXPORT: &str = "js_commonjs_export";
const TS_OVERLOAD: &str = "ts_overload";
const JS_PACKAGE: &str = "js_package";
const JS_TSCONFIG: &str = "js_tsconfig";
/// The keys of a line's value (`cs.HANDOFF_KEY_*`).
const LANGUAGE: &str = "language";
const PATH: &str = "path";
const LABEL: &str = "label";
const BINDING: &str = "binding";
const KIND: &str = "kind";
const NAME: &str = "name";
const ORDER: &str = "order";
const PATHS: &str = "paths";
const BASE_URL: &str = "base_url";
const CUSTOM_CONDITIONS: &str = "custom_conditions";

/// Each kind of line, by its `cs.HandoffKind` member, and each key, by its
/// constant's name in `codebase_rag/constants`, as a test holds them to
/// Python's.
pub const KINDS: [(&str, &str); 12] = [
    ("MODULE", MODULE),
    ("DEFINITION", DEFINITION),
    ("SIMPLE_NAME", SIMPLE_NAME),
    ("IMPORTS", IMPORTS),
    ("INHERITS", INHERITS),
    ("JS_EXPORT", JS_EXPORT),
    ("JS_STAR_EXPORT", JS_STAR_EXPORT),
    ("JS_DEFAULT_EXPORT", JS_DEFAULT_EXPORT),
    ("JS_COMMONJS_EXPORT", JS_COMMONJS_EXPORT),
    ("TS_OVERLOAD", TS_OVERLOAD),
    ("JS_PACKAGE", JS_PACKAGE),
    ("JS_TSCONFIG", JS_TSCONFIG),
];
pub const KEYS: [(&str, &str); 10] = [
    ("HANDOFF_KEY_LANGUAGE", LANGUAGE),
    ("HANDOFF_KEY_PATH", PATH),
    ("HANDOFF_KEY_LABEL", LABEL),
    ("HANDOFF_KEY_BINDING", BINDING),
    ("HANDOFF_KEY_KIND", KIND),
    ("HANDOFF_KEY_NAME", NAME),
    ("HANDOFF_KEY_ORDER", ORDER),
    ("HANDOFF_KEY_PATHS", PATHS),
    ("HANDOFF_KEY_BASE_URL", BASE_URL),
    ("HANDOFF_KEY_CUSTOM_CONDITIONS", CUSTOM_CONDITIONS),
];

/// A JSON value as the lines hold them.
enum Json<'a> {
    Null,
    Bool(bool),
    Text(&'a str),
    Number(usize),
    List(Vec<Json<'a>>),
    /// An object, its keys sorted by the writer.
    Object(Vec<(&'a str, Json<'a>)>),
}

fn push(out: &mut String, value: &Json<'_>) {
    match value {
        Json::Null => out.push_str("null"),
        Json::Bool(value) => out.push_str(if *value { "true" } else { "false" }),
        Json::Text(text) => push_utf8_string(out, text),
        Json::Number(number) => out.push_str(&number.to_string()),
        Json::List(items) => {
            out.push('[');
            for (at, item) in items.iter().enumerate() {
                if at > 0 {
                    out.push(',');
                }
                push(out, item);
            }
            out.push(']');
        }
        Json::Object(entries) => {
            let mut sorted: Vec<&(&str, Json<'_>)> = entries.iter().collect();
            sorted.sort_by_key(|(key, _)| *key);
            out.push('{');
            for (at, (key, item)) in sorted.into_iter().enumerate() {
                if at > 0 {
                    out.push(',');
                }
                push_utf8_string(out, key);
                out.push(':');
                push(out, item);
            }
            out.push('}');
        }
    }
}

fn line(kind: &str, key: &str, value: &Json<'_>) -> String {
    let mut out = String::with_capacity(kind.len() + key.len() + 32);
    out.push_str(kind);
    out.push(TAB);
    out.push_str(key);
    out.push(TAB);
    push(&mut out, value);
    out
}

fn export_lines(module_qn: &str, exports: &Exports, lines: &mut Vec<String>) {
    for (name, export) in exports {
        lines.push(line(
            JS_EXPORT,
            module_qn,
            &Json::Object(vec![
                (BINDING, Json::Text(&export.target)),
                (KIND, Json::Text(export.kind.name())),
                (NAME, Json::Text(name)),
            ]),
        ));
    }
}

/// One JS/TS module's lines: its module, `mapping`, its import map as the
/// index holds it once stage 6 pointed it, `export *` sources and own tables.
fn module_lines(file: &Folded, mapping: &[(String, String)], lines: &mut Vec<String>) {
    lines.push(line(
        MODULE,
        &file.module_qn,
        &Json::Object(vec![
            (LANGUAGE, Json::Text(&file.language)),
            (PATH, Json::Text(&file.path)),
        ]),
    ));
    if !mapping.is_empty() {
        let entries = mapping
            .iter()
            .map(|(local, target)| (local.as_str(), Json::Text(target)))
            .collect();
        lines.push(line(IMPORTS, &file.module_qn, &Json::Object(entries)));
    }
    let stars: Vec<Json<'_>> = mapping
        .iter()
        .filter(|(local, _)| local.starts_with(WILDCARD))
        .map(|(_, source)| Json::Text(source))
        .collect();
    if !stars.is_empty() {
        lines.push(line(JS_STAR_EXPORT, &file.module_qn, &Json::List(stars)));
    }
    export_lines(&file.module_qn, &file.exports, lines);
    let extras = &file.extracted.extras;
    for (kind, target) in [
        (JS_DEFAULT_EXPORT, &extras.default_export),
        (JS_COMMONJS_EXPORT, &extras.direct_export),
    ] {
        if let Some(target) = target {
            lines.push(line(
                kind,
                &file.module_qn,
                &Json::Object(vec![(BINDING, Json::Text(target))]),
            ));
        }
    }
    if let Some(starts) = file
        .extracted
        .folded
        .as_ref()
        .filter(|starts| !starts.is_empty())
    {
        let starts = starts.iter().map(|start| Json::Number(*start)).collect();
        lines.push(line(TS_OVERLOAD, &file.module_qn, &Json::List(starts)));
    }
}

/// The JS/TS sections' lines, sorted.
pub fn lines(index: &ProjectIndex, files: &[Folded]) -> Vec<String> {
    let mut lines = Vec::new();
    for file in files {
        let mapping = index.imports.get(&file.module_qn);
        module_lines(file, mapping.map_or(&[], Vec::as_slice), &mut lines);
    }
    let registry = &index.registry;
    // A TypeScript type beside another language's value of its name is that
    // value's twin: the entry, and the name, are the other language's.
    let defined: BTreeSet<&str> = registry
        .registered()
        .iter()
        .map(|registered| registered.qualified_name.as_str())
        .filter(|qn| !registry.is_held(qn))
        .collect();
    for qualified_name in defined {
        if let Some(label) = registry.entry(qualified_name) {
            lines.push(line(
                DEFINITION,
                qualified_name,
                &Json::Object(vec![(LABEL, Json::Text(label.name()))]),
            ));
        }
    }
    for (name, found) in registry.simple_names() {
        let list: Vec<Json<'_>> = found
            .iter()
            .filter(|qn| !registry.is_held(qn))
            .map(|qn| Json::Text(qn))
            .collect();
        if !list.is_empty() {
            lines.push(line(SIMPLE_NAME, name, &Json::List(list)));
        }
    }
    for (class_qn, parents) in &index.parents {
        if !parents.is_empty() {
            let list = parents.iter().map(|qn| Json::Text(qn)).collect();
            lines.push(line(INHERITS, class_qn, &Json::List(list)));
        }
    }
    lines.sort();
    lines
}

/// The lines of what module resolution read beside the source
/// (`_js_resolution_lines`): each workspace package's folder from the root,
/// and each tsconfig's rules with its place in the order found, which
/// breaks ties between two files' aliases; a folder's `baseUrl` and
/// `customConditions` only on the file it takes them from. A lone
/// surrogate their JSON spells is written as its `\uXXXX` escape.
pub fn resolution_lines(resolver: &Resolver) -> Vec<String> {
    let mut lines: Vec<String> = workspace::folders(resolver.packages())
        .into_iter()
        .map(|(name, folder)| {
            line(
                JS_PACKAGE,
                name,
                &Json::Object(vec![(PATH, Json::Text(&folder))]),
            )
        })
        .collect();
    for (order, rules) in resolver.tsconfigs().iter().enumerate() {
        let paths = rules
            .aliases
            .iter()
            .map(|alias| {
                Json::List(vec![
                    Json::Text(&alias.prefix),
                    Json::Text(&alias.target),
                    Json::Bool(alias.wildcard),
                ])
            })
            .collect();
        let mut value = vec![(ORDER, Json::Number(order)), (PATHS, Json::List(paths))];
        if rules.governs {
            value.push((
                BASE_URL,
                rules.base_url.as_deref().map_or(Json::Null, Json::Text),
            ));
            value.push((
                CUSTOM_CONDITIONS,
                Json::List(
                    rules
                        .custom_conditions
                        .iter()
                        .map(|c| Json::Text(c))
                        .collect(),
                ),
            ));
        }
        lines.push(line(JS_TSCONFIG, &rules.path, &Json::Object(value)));
    }
    lines.iter().map(|text| surrogates_escaped(text)).collect()
}

/// `text` with each lone surrogate's stand-in
/// (`ignore::string_from_code_points`) as the surrogate's `\uXXXX` escape,
/// as `str.encode("utf-8", "backslashreplace")` writes it.
fn surrogates_escaped(text: &str) -> String {
    let first = string_from_code_points([FIRST_SURROGATE])
        .and_then(|stand_in| stand_in.chars().next())
        .unwrap_or(char::MAX);
    let mut out = String::with_capacity(text.len());
    for c in text.chars() {
        if c >= first {
            let surrogate = FIRST_SURROGATE + (u32::from(c) - u32::from(first));
            out.push_str(&format!("\\u{surrogate:04x}"));
        } else {
            out.push(c);
        }
    }
    out
}

/// The sections as the hand-off's text: the header, then each line.
pub fn text(index: &ProjectIndex, files: &[Folded]) -> String {
    written(lines(index, files))
}

/// `text`, with the lines of what `resolver` read (`resolution_lines`).
pub fn resolved_text(index: &ProjectIndex, files: &[Folded], resolver: &Resolver) -> String {
    let mut all = lines(index, files);
    all.extend(resolution_lines(resolver));
    all.sort();
    written(all)
}

fn written(lines: Vec<String>) -> String {
    let mut out = String::from(HEADER);
    out.push(LINE_FEED);
    for written in lines {
        out.push_str(&written);
        out.push(LINE_FEED);
    }
    out
}
