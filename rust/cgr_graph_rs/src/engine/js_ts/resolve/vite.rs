//! The aliases Vite configs set, and how they join the tsconfigs' rules
//! (`codebase_rag/parsers/js_ts/vite.py` and `_with_vite_aliases` in
//! `codebase_rag/parsers/import_processor.py`).
//!
//! - **Read, never run**: the object of `export default {...}` or `export
//!   default defineConfig({...})`, its `resolve.alias` pairs whose value is
//!   `fileURLToPath(new URL('./src', import.meta.url))` or
//!   `path.resolve(__dirname, './src')`.
//! - **One config a folder**, the first of `VITE_CONFIG_FILENAMES` it holds.
//! - **Looked up apart from the tsconfigs**: each folder's rules take the
//!   aliases of the Vite config nearest to it, after their own `paths`. A
//!   folder with only a Vite config gets rules of its own, over those of the
//!   tsconfig above it.

use std::collections::{BTreeSet, HashMap, HashSet};
use std::path::{Path, PathBuf};

use tree_sitter::{Node, Parser};

use super::files::Files;
use super::paths::{from_root, SLASH};
use super::tsconfig::{directory_prefix, Alias, Rules};
use crate::engine::go::extract::{named_children, text};
use crate::engine::js_ts::syntax as sx;
use crate::grammars::grammar;

/// `cs.VITE_CONFIG_FILENAMES`, in the order a folder is asked for them.
pub const VITE_CONFIG_FILENAMES: [&str; 6] = [
    "vite.config.js",
    "vite.config.mjs",
    "vite.config.ts",
    "vite.config.cjs",
    "vite.config.mts",
    "vite.config.cts",
];
/// `cs.VITE_DEFINE_CONFIG` and the keys read of the config's object.
pub const VITE_DEFINE_CONFIG: &str = "defineConfig";
pub const VITE_RESOLVE: &str = "resolve";
pub const VITE_ALIAS: &str = "alias";
/// `cs.JS_FILE_URL_TO_PATH` and what its argument is written with.
pub const JS_FILE_URL_TO_PATH: &str = "fileURLToPath";
pub const JS_URL_CONSTRUCTOR: &str = "URL";
pub const JS_IMPORT_META_URL: &str = "import.meta.url";
/// `cs.JS_PATH_RESOLVE`, sorted.
pub const JS_PATH_RESOLVE: [&str; 4] = ["join", "path.join", "path.resolve", "resolve"];
/// What `path.resolve`'s first argument is for a path from the config.
const DIRNAME: &str = "__dirname";
/// `cs.TS_EXTENSIONS`: a config ending so is parsed as TypeScript.
const TS_EXTENSIONS: [&str; 3] = [".ts", ".mts", ".cts"];
const QUOTES: [char; 2] = ['\'', '"'];

/// A folder's Vite config, by its path from the root, and its aliases.
struct Config {
    path: String,
    aliases: Vec<Alias>,
}

/// `_with_vite_aliases`: `configs` and the rules of the folders holding only
/// a Vite config, each governing one with the aliases of the nearest among
/// `found`, the Vite configs' files in the order found.
pub(super) fn with_aliases(configs: Vec<Rules>, found: &[PathBuf], files: &Files) -> Vec<Rules> {
    let mut folders: HashMap<String, Config> = HashMap::new();
    let mut order: Vec<String> = Vec::new();
    for path in found {
        let Some(directory) = directory_prefix(path, files.root()) else {
            continue;
        };
        if folders.contains_key(&directory) {
            continue;
        }
        let read = files.read_bytes(path).zip(from_root(path, files.root()));
        if let Some((source, relative)) = read {
            let aliases = aliases(&source, &relative, &directory);
            order.push(directory.clone());
            folders.insert(
                directory,
                Config {
                    path: relative,
                    aliases,
                },
            );
        }
    }
    if folders.values().all(|config| config.aliases.is_empty()) {
        return configs;
    }
    let own = own_rules(&configs, &order, &folders);
    configs
        .into_iter()
        .chain(own)
        .map(|mut rules| {
            if rules.governs {
                let nearest = nearest(&folders, &rules.directory);
                rules.aliases.extend(
                    nearest
                        .into_iter()
                        .flat_map(|config| config.aliases.clone()),
                );
            }
            rules
        })
        .collect()
}

/// The rules of each folder with a Vite config and no tsconfig: those of the
/// tsconfig above it.
fn own_rules(configs: &[Rules], order: &[String], folders: &HashMap<String, Config>) -> Vec<Rules> {
    let governing: HashMap<String, &Rules> = configs
        .iter()
        .filter(|rules| rules.governs)
        .map(|rules| (rules.directory.clone(), rules))
        .collect();
    let governed: HashSet<&String> = governing.keys().collect();
    order
        .iter()
        .filter(|directory| !governed.contains(directory))
        .map(|directory| {
            let above = nearest(&governing, directory);
            Rules {
                path: folders[directory].path.clone(),
                directory: directory.clone(),
                aliases: above.map_or_else(Vec::new, |rules| rules.aliases.clone()),
                governs: true,
                base_url: above.and_then(|rules| rules.base_url.clone()),
                custom_conditions: above
                    .map_or_else(BTreeSet::new, |rules| rules.custom_conditions.clone()),
            }
        })
        .collect()
}

/// `_nearest_config`: the entry of the nearest folder at or above
/// `directory`, a path prefix ending in `/`, empty at the root.
fn nearest<'m, T>(by_folder: &'m HashMap<String, T>, directory: &str) -> Option<&'m T> {
    let mut directory = directory;
    while !directory.is_empty() {
        if let Some(found) = by_folder.get(directory) {
            return Some(found);
        }
        let above = directory.trim_end_matches(SLASH);
        directory = &directory[..above.rfind(SLASH).map_or(0, |at| at + 1)];
    }
    by_folder.get("")
}

/// `vite_aliases`: the aliases the config at `path` sets, their targets from
/// the root; `base` is the config's own folder in it, ending in `/`.
fn aliases(source: &[u8], path: &str, base: &str) -> Vec<Alias> {
    let typescript = Path::new(path)
        .extension()
        .and_then(|ext| ext.to_str())
        .is_some_and(|ext| TS_EXTENSIONS.contains(&format!(".{ext}").as_str()));
    let name = if typescript {
        "typescript"
    } else {
        "javascript"
    };
    let mut parser = Parser::new();
    let ready = grammar(name).is_some_and(|found| parser.set_language(&found.language()).is_ok());
    let Some(tree) = ready.then(|| parser.parse(source, None)).flatten() else {
        return Vec::new();
    };
    exported_configs(tree.root_node(), source)
        .into_iter()
        .flat_map(|config| {
            let resolve = value_of(Some(config), VITE_RESOLVE, source);
            pairs(value_of(resolve, VITE_ALIAS, source), source)
        })
        .filter_map(|(name, target)| {
            relative_alias(target, source).map(|target| rules(&name, &format!("{base}{target}")))
        })
        .flatten()
        .collect()
}

/// `_exported_configs`.
fn exported_configs<'t>(root: Node<'t>, source: &[u8]) -> Vec<Node<'t>> {
    named_children(root)
        .into_iter()
        .filter(|node| node.kind() == sx::EXPORT_STATEMENT)
        .filter_map(|export| {
            let value = export.child_by_field_name(sx::FIELD_VALUE)?;
            if value.kind() != sx::CALL_EXPRESSION {
                return Some(value);
            }
            let callee = value.child_by_field_name(sx::FIELD_FUNCTION)?;
            (text(callee, source) == VITE_DEFINE_CONFIG)
                .then(|| arguments(value).into_iter().next())
                .flatten()
        })
        .collect()
}

/// `_pairs`: an object's pairs by their key, a key written twice its last
/// value, and none written before a spread, which may replace them.
fn pairs<'t>(node: Option<Node<'t>>, source: &[u8]) -> Vec<(String, Node<'t>)> {
    let mut found: Vec<(String, Node<'t>)> = Vec::new();
    let Some(object) = node.filter(|node| node.kind() == sx::OBJECT) else {
        return found;
    };
    for field in named_children(object) {
        if field.kind() == sx::SPREAD_ELEMENT {
            found.clear();
        }
        if field.kind() != sx::PAIR {
            continue;
        }
        let key = field
            .child_by_field_name(sx::FIELD_KEY)
            .filter(|key| [sx::STRING, sx::PROPERTY_IDENTIFIER].contains(&key.kind()))
            .map(|key| text(key, source))
            .filter(|name| !name.is_empty());
        let Some((key, value)) = key.zip(field.child_by_field_name(sx::FIELD_VALUE)) else {
            continue;
        };
        let name = key.trim_matches(QUOTES).to_owned();
        match found.iter_mut().find(|(known, _)| *known == name) {
            Some(known) => known.1 = value,
            None => found.push((name, value)),
        }
    }
    found
}

fn value_of<'t>(object: Option<Node<'t>>, key: &str, source: &[u8]) -> Option<Node<'t>> {
    pairs(object, source)
        .into_iter()
        .find(|(name, _)| name == key)
        .map(|(_, value)| value)
}

fn arguments(call: Node<'_>) -> Vec<Node<'_>> {
    call.child_by_field_name(sx::FIELD_ARGUMENTS)
        .map(named_children)
        .unwrap_or_default()
        .into_iter()
        .filter(|node| node.kind() != sx::COMMENT)
        .collect()
}

/// `_relative_alias`: the folder or file, from the config, an alias is set
/// to.
fn relative_alias(node: Node<'_>, source: &[u8]) -> Option<String> {
    let target = alias_target(node, source).filter(|node| node.kind() == sx::STRING)?;
    let written = text(target, source);
    let value: String = written
        .chars()
        .skip(1)
        .take(written.chars().count().saturating_sub(2))
        .collect();
    let absolute = value.starts_with(SLASH) || value.contains([':', '\\']);
    (!value.is_empty() && !absolute).then_some(value)
}

/// `_alias_target`.
fn alias_target<'t>(node: Node<'t>, source: &[u8]) -> Option<Node<'t>> {
    if node.kind() != sx::CALL_EXPRESSION {
        return None;
    }
    let callee = text(node.child_by_field_name(sx::FIELD_FUNCTION)?, source);
    let args = arguments(node);
    match args[..] {
        [url] if callee == JS_FILE_URL_TO_PATH => module_url_target(url, source),
        [folder, target]
            if JS_PATH_RESOLVE.contains(&callee.as_str()) && text(folder, source) == DIRNAME =>
        {
            Some(target)
        }
        _ => None,
    }
}

/// `_module_url_target`.
fn module_url_target<'t>(url: Node<'t>, source: &[u8]) -> Option<Node<'t>> {
    if url.kind() != sx::NEW_EXPRESSION
        || text(url.child_by_field_name(sx::FIELD_CONSTRUCTOR)?, source) != JS_URL_CONSTRUCTOR
    {
        return None;
    }
    match arguments(url)[..] {
        [target, module] if text(module, source) == JS_IMPORT_META_URL => Some(target),
        _ => None,
    }
}

/// `_alias_rules`: an alias matches as the whole specifier or before a `/`.
fn rules(name: &str, target: &str) -> [Alias; 2] {
    let (name, target) = (name.trim_end_matches(SLASH), target.trim_end_matches(SLASH));
    [
        Alias {
            prefix: name.to_owned(),
            target: target.to_owned(),
            wildcard: false,
        },
        Alias {
            prefix: format!("{name}{SLASH}"),
            target: format!("{target}{SLASH}"),
            wildcard: true,
        },
    ]
}
