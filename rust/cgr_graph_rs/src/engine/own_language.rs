//! Each import pointed at a module its own language can load
//! (`_own_language_target` and what it reads in
//! `codebase_rag/parsers/import_processor.py`), once every module of the run
//! is named and before stage 6 reads the import maps.
//!
//! An import is read as the name it spells, `proj.util` for JavaScript's
//! `./util` as for Python's `import util`, and other languages' files spell
//! names too:
//!
//! - `util.py` beside `util.js` leaves no `proj.util`, as each keeps its
//!   extension (#2586), so an import is pointed at its own language's;
//! - `pkg.py` beside `pkg/index.js` holds `proj.pkg`, so a JavaScript import
//!   is pointed at the folder's `proj.pkg.index`;
//! - a name only another language's module holds is one no file answers to
//!   (#2756), and the import is `unresolved`.
//!
//! The longest part of the name a module of the family holds decides. Any
//! other name stays as it is written.

use std::collections::{BTreeMap, HashMap};

use super::js_ts::resolve::COMPONENT_EXTENSIONS;
use super::merge::{Module, NamingInputs};

const DOT: char = '.';
/// What an import is pointed at when only other languages' modules hold its
/// name (`cs.IMPORT_TARGET_UNREACHABLE`).
pub const UNREACHABLE: &str = "unresolved";
/// The stems of the files that stand for their folder, sorted
/// (`cs.MODULE_INDEX_FILE_STEMS`).
pub const INDEX_STEMS: [&str; 4] = ["__init__", "index", "init", "mod"];

/// The languages that import one another (`language_family`).
#[derive(Clone, Copy)]
pub struct Family {
    /// Whether the file at a path is one of theirs by its extension.
    pub holds: fn(&NamingInputs<'_>, &str) -> bool,
    /// The stem a file of theirs must have to be its folder's entry point
    /// (`cs.DIRECTORY_MODULE_STEM_BY_EXT`), where its extension has one.
    pub entry_stem: fn(&str) -> Option<&'static str>,
}

/// The run's modules as the family's imports reach them.
pub struct OwnLanguage<'a> {
    modules: &'a BTreeMap<String, Module>,
    naming: &'a NamingInputs<'a>,
    family: Family,
    /// `stem_sibling_modules` for the family: the module whose files share a
    /// stem with another language's, by the stem's bare name.
    siblings: HashMap<String, &'a str>,
}

/// Whether a name is an import's source or may be a member of one.
#[derive(Clone, Copy, PartialEq, Eq)]
pub enum Names {
    Module,
    Either,
}

impl<'a> OwnLanguage<'a> {
    pub fn new(
        modules: &'a BTreeMap<String, Module>,
        naming: &'a NamingInputs<'a>,
        family: Family,
    ) -> OwnLanguage<'a> {
        // An implementation before a declaration, then the first by path.
        let mut found: HashMap<String, ((bool, &str), &str)> = HashMap::new();
        for (qn, module) in modules {
            if !(family.holds)(naming, &module.path) {
                continue;
            }
            let Some((base, declaration)) = naming.own_extension_base(qn, &module.path) else {
                continue;
            };
            let rank = (declaration, module.path.as_str());
            match found.get(&base) {
                Some((held, _)) if *held <= rank => {}
                _ => {
                    found.insert(base, (rank, qn));
                }
            }
        }
        OwnLanguage {
            modules,
            naming,
            family,
            siblings: found
                .into_iter()
                .map(|(base, (_, qn))| (base, qn))
                .collect(),
        }
    }

    /// Whether the file at `path` is the family's by its extension. The
    /// imports of any other stay as they are written: a script a shebang
    /// claims has no extension to read a family off.
    pub fn holds(&self, path: &str) -> bool {
        (self.family.holds)(self.naming, path)
    }

    /// Whether a module of the run is named `qualified_name`.
    pub fn has_module(&self, qualified_name: &str) -> bool {
        self.modules.contains_key(qualified_name)
    }

    /// `_own_language_target`: `name` under the module of the family its
    /// longest reachable part names; None when it stays as it is written.
    pub fn target(&self, name: &str, names: Names) -> Option<String> {
        let mut blocked = false;
        let mut through_index: Option<String> = None;
        for end in ends(name) {
            let prefix = &name[..end];
            let holder = self.modules.get(prefix);
            if holder.is_some_and(|module| self.reachable(&module.path)) {
                // A folder's index met on the way is an import's source. Any
                // other name may be what this module exports: `helper` of
                // `util.js` beside `util/helper/index.js`.
                return through_index.filter(|_| names == Names::Module);
            }
            let rest = &name[end..];
            if let Some(own) = self.siblings.get(prefix) {
                return Some(format!("{own}{rest}"));
            }
            // Not final: `util/helper.py` beside a `util.js` that exports
            // `helper` holds the whole name, and the shorter part reaches.
            blocked |= holder.is_some();
            if through_index.is_none() {
                through_index = self
                    .index_of(prefix, blocked)
                    .map(|index| format!("{index}{rest}"));
            }
        }
        through_index.or_else(|| blocked.then(|| UNREACHABLE.to_owned()))
    }

    /// `_own_language_index`: the family's index module in the folder
    /// `directory_qn` names; one under its bare name only when another
    /// language holds the folder's (`bare`), as every other import of it
    /// already names the index.
    fn index_of(&self, directory_qn: &str, bare: bool) -> Option<String> {
        INDEX_STEMS.iter().find_map(|stem| {
            let index = format!("{directory_qn}{DOT}{stem}");
            let own = match self.siblings.get(&index) {
                Some(own) => (*own).to_owned(),
                None if bare => index,
                None => return None,
            };
            let path = &self.modules.get(&own)?.path;
            // `pkg/init.js` is no entry point of `pkg`.
            let entry = !self.holds(path)
                || (self.family.entry_stem)(path).is_none_or(|entry| entry == *stem);
            (self.reachable(path) && entry).then_some(own)
        })
    }

    /// `_reachable_module`: a file of the family, or of no known language,
    /// which a component is not, though it names no module by its stem.
    fn reachable(&self, path: &str) -> bool {
        self.holds(path) || (self.naming.language_of(path).is_none() && !is_component(path))
    }
}

/// Whether a path is a component's (`Card.vue`), read as TSX under its whole
/// name.
pub fn is_component(path: &str) -> bool {
    COMPONENT_EXTENSIONS.iter().any(|ext| path.ends_with(ext))
}

/// Where each part of a dotted name ends, the whole name first, its first
/// part, the project's, left out.
fn ends(name: &str) -> impl Iterator<Item = usize> + '_ {
    let dots = name.match_indices(DOT).map(|(at, _)| at);
    let first = name.find(DOT);
    std::iter::once(name.len())
        .filter(move |_| first.is_some())
        .chain(dots.skip(1).collect::<Vec<_>>().into_iter().rev())
}
