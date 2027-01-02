//! The fold's JS/TS sections (docs/reports/PHASE4_JSTS.md, section 3,
//! "Stage 4: registration and the merge" and "Stage 6"): each JS/TS file's
//! definitions registered in the project's registry in pass 2's walk
//! order, under the module the frame's claims name it, as Python's one
//! registry registers them while pass 2 walks.
//!
//! - **Held names.** What other languages hold under a JS/TS module's name
//!   is held before any registration (`Registry::hold_labelled`), so a JS/TS
//!   definition asking for one takes the `@line` it takes in Python's
//!   registry, and a TypeScript type keeps the name of another language's
//!   value beside it.
//! - **Clashes across files.** A file read on the pool saw its own names
//!   only (`extract::Names`), and kept every name it asked about. When the
//!   registry held none of them before the file, its read is pass 2's and
//!   is replayed into the registry; when it held any, the file is parsed
//!   again (the pool keeps no tree), from the bytes the run holds of it or
//!   the disk's, and read again over the registry as the walk left it, so
//!   its names, its export checks (`qn in function_registry`, which Python
//!   asks of the whole project, other languages' names included) and its
//!   twins are the project's. Bytes that changed on the disk since the pool
//!   read them are read as an empty file, and the next run reads it again.
//! - **TypeScript's twins** register as Python's registry registers them
//!   (`Registry::register_js_ts`).
//! - **Parents.** Each class's `extends` and `implements` that the module's
//!   imports do not bind are named against the registry as it stood when
//!   the class pass read them (`bases::Search`). The `extends` replace what
//!   the class held, a TypeScript class and interface of one name
//!   appending; the prototype links append. Once every file is in, each
//!   `extends` and prototype link is named again against the whole registry,
//!   as stage 6's deferred links name it (`bases::Stage`).
//! - **JS/TS's tables**, keyed by module and filled in walk order: the
//!   import maps, the export tables, the default and CommonJS exports, the
//!   Symbol constants, the workspace package imports and the folded
//!   overloads.

use std::collections::{BTreeSet, HashMap, HashSet};
use std::path::Path;

use super::bases::{Deferred, Stage, BASE_LABELS};
use super::extract::{self, Extracted, Kind, Names, Registration};
use super::extras::Site;
use super::imports::{self, Imports, Request, Step, Target};
use super::own_language::OwnLanguage;
use super::parents::{ClassParents, ParentRef};
use super::prototypes::UTIL_MODULES;
use super::reexports::{Members, Tables};
use super::tables::{self, ExportStatement, Exports, Published, Symbols};
use super::{commonjs, read_source, Grammar, Parsers, Sources, WalkRules};
use crate::engine::base_search::{Others, Search};
use crate::engine::go::props::{Value, IS_EXPORTED, NAME};
use crate::engine::merge::registry::last_part;
use crate::engine::merge::{Held, Label, NamingInputs, ProjectIndex, Registry};

/// Between a qualified name's parts (`cs.SEPARATOR_DOT`).
const DOT: char = '.';

/// One JS/TS file the pool read and extracted for the fold: what it made
/// of the bytes, and their md5, but neither the bytes nor their tree.
pub struct Read {
    pub walk_index: usize,
    pub path: String,
    pub language: String,
    pub grammar: Grammar,
    pub module_qn: String,
    pub digest: String,
    pub steps: Vec<Step>,
    pub exports: Vec<ExportStatement>,
    pub commonjs: Option<Vec<Published>>,
    pub symbols: Symbols,
    pub extracted: Extracted,
}

/// A file's own part of the index, in walk order.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Folded {
    pub walk_index: usize,
    pub path: String,
    pub language: String,
    pub module_qn: String,
    /// The md5 of the bytes read, as lowercase hex; empty when the file
    /// changed between the pool's read and the fold's second one, and was
    /// read as an empty file: no md5 the run judged it by, so the next run
    /// reads it again (`GraphUpdater._note_reads_apart`).
    pub digest: String,
    pub extracted: Extracted,
    /// Each class's `extends` and `implements` as the class pass named
    /// them.
    pub parents: Vec<(Vec<String>, Vec<String>)>,
    /// The bases its prototype links name, as the class pass named them, in
    /// order.
    pub prototypes: Vec<PrototypeParent>,
    pub imports: Imports,
    pub exports: Exports,
    pub symbols: Symbols,
    /// Whether the file was read again over the registry, a name it asked
    /// about being taken before it.
    pub reread: bool,
}

/// A constructor's base as a prototype link names it
/// (`_process_prototype_inheritance_captures`): its place among the
/// constructor's parents, None where it is one of them already, and where the
/// base is written.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PrototypeParent {
    pub child: String,
    pub parent: String,
    pub base_index: Option<usize>,
    pub site: Site,
}

/// What the TypeScript compiler says each base names, by the file's path
/// from the root, then the base's line and byte column: the graph's
/// definitions, or none for one declared outside the project
/// (`TsBindings.links`).
pub type CompilerBases = HashMap<String, HashMap<(usize, usize), Vec<String>>>;

/// What the fold is handed besides the files: the root they are read
/// under, the resolver's answers, the names other languages hold, the
/// definitions of theirs a base may name, the modules whose import named a
/// missing file, what the modules were named under, the tree walks' rules
/// and the compiler's bases.
pub struct Inputs<'a> {
    pub root: &'a Path,
    /// The bytes the run read of its files itself, which stand in the
    /// disk's place.
    pub sources: &'a Sources,
    pub targets: &'a HashMap<(String, Request), Target>,
    pub held: Vec<(Held, Option<Label>)>,
    pub others: &'a Others,
    pub missing: &'a HashSet<String>,
    pub naming: &'a NamingInputs<'a>,
    pub rules: &'a WalkRules<'a>,
    pub compiler: &'a CompilerBases,
}

/// What the fold gathers across files for stage 6: the deferred bases, the
/// interfaces classes implement, and the definitions their modules do not
/// export.
#[derive(Default)]
struct Pending {
    deferred: Vec<Deferred>,
    implemented: Vec<Deferred>,
    private: HashSet<String>,
}

/// The project index the fold filled, each file's own part, and the
/// definitions the files' modules do not export.
pub type Filled = (ProjectIndex, Vec<Folded>, HashSet<String>);

/// Fold the read files, in walk order, into `index` (whose modules the
/// claims named), then name each deferred base against the whole registry.
pub fn fold(mut index: ProjectIndex, mut files: Vec<Read>, inputs: &Inputs<'_>) -> Filled {
    for (held, label) in inputs.held.iter().cloned() {
        index.registry.hold_labelled(held, label);
    }
    files.sort_by_key(|file| file.walk_index);
    let mut pending = Pending::default();
    let mut parsers = Parsers::default();
    let folded: Vec<Folded> = files
        .into_iter()
        .map(|file| fold_file(&mut index, file, inputs, &mut pending, &mut parsers))
        .collect();
    point_imports(&mut index, &folded, inputs);
    deferred_bases(&mut index, &folded, inputs, &pending);
    (index, folded, pending.private)
}

/// Stage 6's first step for the import maps: each binding pointed at a
/// module JS/TS can load (`own_language`). The files' own maps stay as pass 2
/// read them, which is what their export tables and IMPORTS entries hold.
fn point_imports(index: &mut ProjectIndex, folded: &[Folded], inputs: &Inputs<'_>) {
    let own = OwnLanguage::new(&index.modules, inputs.naming, inputs.missing);
    for file in folded {
        if let Some(mapping) = index.imports.get_mut(&file.module_qn) {
            own.point(&file.path, mapping, &file.imports.sites);
        }
    }
}

/// Whether the registry held any name the file asked about before it.
fn clashes(registry: &Registry, extracted: &Extracted) -> bool {
    extracted
        .read
        .iter()
        .any(|name| registry.contains(name) || registry.twin(name).is_some())
        || extracted
            .line_claims
            .iter()
            .any(|claim| registry.line_claim(claim).is_some())
}

/// One file folded: read again when the registry held a name it asked
/// about, its registrations replayed with each class's bases named where
/// the class pass named them, then its tables.
fn fold_file(
    index: &mut ProjectIndex,
    mut file: Read,
    inputs: &Inputs<'_>,
    pending: &mut Pending,
    parsers: &mut Parsers,
) -> Folded {
    let reread = clashes(&index.registry, &file.extracted);
    if reread {
        read_again(&mut file, &index.registry, inputs, parsers);
    }
    let Read {
        walk_index,
        path,
        language,
        grammar: _,
        module_qn,
        digest,
        steps,
        exports,
        commonjs,
        symbols,
        mut extracted,
    } = file;
    let resolve = |request: &Request| &inputs.targets[&(path.clone(), request.clone())];
    let imports = imports::build(&module_qn, &steps, resolve);
    super::parents::resolve(&mut extracted.classes, &imports.mapping);
    let at = Placed {
        module_qn: &module_qn,
        walk_index,
    };
    let parents = replay(index, &extracted, &at, inputs.others, pending);
    let compiler = inputs.compiler.get(&path);
    for (class, (extends, implements)) in extracted.classes.iter().zip(&parents) {
        let held = index
            .parents
            .entry(class.qualified_name.clone())
            .or_default();
        let offset = if class.append {
            held.len()
        } else {
            held.clear();
            0
        };
        let deferred = |(position, (parent, reference)): (usize, (&String, &ParentRef))| Deferred {
            child: class.qualified_name.clone(),
            module_qn: module_qn.clone(),
            parent: parent.clone(),
            written: reference.written.clone(),
            base_index: offset + position,
            compiler: compiler
                .and_then(|bases| bases.get(&(reference.site.0, reference.site.1)))
                .cloned(),
        };
        let extended = extends.iter().zip(&class.extends).enumerate();
        pending.deferred.extend(extended.map(deferred));
        let implemented = implements.iter().zip(&class.implements).enumerate();
        pending.implemented.extend(implemented.map(deferred));
        held.extend(extends.iter().cloned());
    }
    let prototypes = link_prototypes(index, pending, &extracted, &module_qn, &imports.mapping);
    index
        .imports
        .insert(module_qn.clone(), imports.mapping.clone());
    let table = tables::export_table(
        &module_qn,
        &exports,
        commonjs.as_deref(),
        &imports.mapping,
        &imports.members,
        resolve,
    );
    Folded {
        walk_index,
        path,
        language,
        module_qn,
        digest,
        extracted,
        parents,
        prototypes,
        imports,
        exports: table,
        symbols,
        reread,
    }
}

/// Each prototype link's base named as the module's imports bind it, else
/// under the module, and deferred with the classes' bases
/// (`_process_prototype_inheritance_captures`): a `require` can name a
/// module whose exported function is not registered yet.
fn link_prototypes(
    index: &mut ProjectIndex,
    pending: &mut Pending,
    extracted: &Extracted,
    module_qn: &str,
    mapping: &[(String, String)],
) -> Vec<PrototypeParent> {
    let links = &extracted.extras.prototype_links;
    let mut named = Vec::new();
    if links.is_empty() {
        return named;
    }
    let bound: HashMap<&str, &str> = mapping
        .iter()
        .filter(|(_, target)| !target.is_empty())
        .map(|(local, target)| (local.as_str(), target.as_str()))
        .collect();
    let imported = |name: &str| bound.get(name).copied();
    for link in links {
        let loads_util =
            |local: &String| imported(local).is_some_and(|m| UTIL_MODULES.contains(&m));
        if !link.util.as_ref().is_none_or(loads_util) {
            continue;
        }
        let written = link.written.as_str();
        let member = || {
            let (head, tail) = written.split_once(DOT)?;
            Some(format!("{}{DOT}{tail}", imported(head)?))
        };
        let parent = imported(written)
            .map(str::to_owned)
            .or_else(member)
            .unwrap_or_else(|| format!("{module_qn}{DOT}{written}"));
        if link.child == parent {
            continue;
        }
        let held = index.parents.entry(link.child.clone()).or_default();
        let base_index = (!held.contains(&parent)).then_some(held.len());
        named.push(PrototypeParent {
            child: link.child.clone(),
            parent: parent.clone(),
            base_index,
            site: link.site,
        });
        let Some(base_index) = base_index else {
            continue;
        };
        pending.deferred.push(Deferred {
            child: link.child.clone(),
            module_qn: module_qn.to_owned(),
            parent: parent.clone(),
            written: String::new(),
            base_index,
            compiler: None,
        });
        held.push(parent);
    }
    named
}

/// `file` read again, over the registry as the walk left it, from the bytes
/// the run holds of it, else from the disk.
/// The bytes the pool parsed parse again to the same tree, which lives only
/// while the file is read again. Bytes edited since, or gone, are read as
/// an empty file: the new bytes' definitions beside the first bytes'
/// imports could extend a base neither imports, so the file holds nothing
/// in the run's index, and its empty md5 has the next run read it again.
fn read_again(file: &mut Read, registry: &Registry, inputs: &Inputs<'_>, parsers: &mut Parsers) {
    let (mut source, digest) =
        read_source(inputs.root, &file.path, inputs.sources).unwrap_or_default();
    let changed = digest != file.digest;
    if changed {
        source.clear();
        file.digest.clear();
    }
    let Some(tree) = parsers
        .of(file.grammar)
        .and_then(|parser| parser.parse(&source, None))
    else {
        return;
    };
    let root = tree.root_node();
    if changed {
        file.steps = imports::read(root, file.grammar, &source);
        (file.exports, file.symbols) = tables::read(root, &source);
        file.commonjs = commonjs::published(root, &source);
    }
    file.extracted = extract::extract(
        root,
        &source,
        file.grammar,
        &file.path,
        &file.module_qn,
        inputs.rules,
        Names::over(registry),
    );
}

/// Where a file sits: its module and its place in the walk.
struct Placed<'a> {
    module_qn: &'a str,
    walk_index: usize,
}

/// The row of a registration, the one pass 2 wrote next.
fn row_text(
    extracted: &Extracted,
    at: usize,
    registration: &Registration,
    key: &str,
) -> Option<Value> {
    extracted
        .rows
        .get(at + 1)
        .filter(|row| row.qualified_name == registration.qualified_name)
        .and_then(|row| {
            row.properties
                .iter()
                .find(|(held, _)| *held == key)
                .map(|(_, value)| value.clone())
        })
}

/// The name a registration is found by besides its last dotted part: the
/// name its row carries.
pub fn simple_name(extracted: &Extracted, at: usize, registration: &Registration) -> String {
    match row_text(extracted, at, registration, NAME) {
        Some(Value::Text(name)) => name,
        _ => last_part(&registration.qualified_name).to_owned(),
    }
}

/// Whether pass 2 marks the registration its module's own
/// (`mark_js_ts_module_private`): a function, a class or an assigned
/// function not exported, as the function, class and assignment passes
/// register them (with their kind, unlike a member or another extra).
/// Pass 2 marks it as it registers it, so each function a direct
/// `module.exports = function f` exports, which the end of the file marks
/// exported (`_finalise_direct_module_exports`), stays marked, the last
/// one's as much as an earlier one's: no ES name of the module is `f`.
fn is_private(extracted: &Extracted, at: usize, registration: &Registration) -> bool {
    let registered_unexported = extracted
        .extras
        .registered_unexported
        .contains(&registration.qualified_name);
    registration.typed
        && registration.kind != Kind::Method
        && (registered_unexported
            || row_text(extracted, at, registration, IS_EXPORTED) == Some(Value::Bool(false)))
}

/// The file's registrations made in the registry, in order, each class's
/// bases named once the registrations made before the class pass read them
/// are in.
fn replay(
    index: &mut ProjectIndex,
    extracted: &Extracted,
    at: &Placed<'_>,
    others: &Others,
    pending: &mut Pending,
) -> Vec<(Vec<String>, Vec<String>)> {
    let mut parents = Vec::with_capacity(extracted.classes.len());
    let mut marks = extracted
        .class_marks
        .iter()
        .zip(&extracted.classes)
        .peekable();
    for (made, registration) in extracted.registrations.iter().enumerate() {
        while let Some((_, class)) = marks.next_if(|(mark, _)| **mark <= made) {
            parents.push(bases(&index.registry, class, at, others));
        }
        let name = simple_name(extracted, made, registration);
        let taken = index.registry.register_js_ts(
            registration.natural.clone(),
            name,
            registration.kind.registry_label(),
            registration.typed,
            (registration.line, registration.column),
        );
        debug_assert_eq!(taken, registration.qualified_name);
        if is_private(extracted, made, registration) {
            pending.private.insert(taken);
        }
    }
    for (_, class) in marks {
        parents.push(bases(&index.registry, class, at, others));
    }
    parents
}

/// A class's `extends` and `implements` as the class pass named them: what
/// the module's imports bind, else the registry's answer, else the name
/// under the module.
fn bases(
    registry: &Registry,
    class: &ClassParents,
    at: &Placed<'_>,
    others: &Others,
) -> (Vec<String>, Vec<String>) {
    let search = Search {
        registry,
        others,
        walk_index: at.walk_index,
        kinds: Some(&BASE_LABELS),
    };
    let named = |parents: &[ParentRef]| {
        parents
            .iter()
            .map(|parent| {
                parent.imported.clone().unwrap_or_else(|| {
                    search
                        .resolve(&parent.written, at.module_qn)
                        .unwrap_or_else(|| format!("{}{DOT}{}", at.module_qn, parent.written))
                })
            })
            .collect()
    };
    (named(&class.extends), named(&class.implements))
}

/// Stage 6: each deferred base of a registered class or constructor named
/// against the whole registry, in place of the name pass 2 gave it, and each
/// interface a registered class implements, beside that name
/// (`interface_implementers`). A lookup that gives up
/// (`reexports::WalkBudgetExceeded`) leaves its base the name pass 2 gave it.
fn deferred_bases(
    index: &mut ProjectIndex,
    folded: &[Folded],
    inputs: &Inputs<'_>,
    pending: &Pending,
) {
    let exports: HashMap<String, Exports> = folded
        .iter()
        .map(|file| (file.module_qn.clone(), file.exports.clone()))
        .collect();
    let members: Members<'_> = folded
        .iter()
        .map(|file| {
            let names = file.imports.members.iter().map(String::as_str);
            (file.module_qn.as_str(), names.collect())
        })
        .collect();
    let whole: Members<'_> = folded
        .iter()
        .map(|file| {
            let sites = file.imports.sites.iter();
            let names = sites
                .filter(|(_, site)| site.binds_whole_module())
                .map(|(local, _)| local.as_str());
            (file.module_qn.as_str(), names.collect())
        })
        .collect();
    let (named, implementers) = {
        let tables = Tables::new(
            &index.imports,
            &exports,
            &index.modules,
            &index.registry,
            &pending.private,
            &members,
            inputs.missing,
        );
        let stage = Stage {
            search: Search {
                registry: &index.registry,
                others: inputs.others,
                walk_index: usize::MAX,
                kinds: Some(&BASE_LABELS),
            },
            tables: &tables,
            whole: &whole,
            direct_exports: folded
                .iter()
                .filter_map(|file| {
                    let exported = file.extracted.extras.direct_export.as_deref()?;
                    Some((file.module_qn.as_str(), exported))
                })
                .collect(),
            project_name: inputs.naming.project_name,
        };
        let is_registered = |entry: &&Deferred| index.registry.entry(&entry.child).is_some();
        let mut resolved: Vec<(String, usize, String)> = Vec::new();
        for entry in pending.deferred.iter().filter(is_registered) {
            if let Ok(Some(parent)) = stage.resolve(entry) {
                resolved.push((entry.child.clone(), entry.base_index, parent));
            }
        }
        let mut implementers: HashMap<String, BTreeSet<String>> = HashMap::new();
        let mut implement = |interface: &str, class: &str| {
            implementers
                .entry(interface.to_owned())
                .or_default()
                .insert(class.to_owned());
        };
        for entry in &pending.implemented {
            implement(&entry.parent, &entry.child);
        }
        for entry in pending.implemented.iter().filter(is_registered) {
            for interface in stage.interfaces(entry).unwrap_or_default() {
                implement(&interface, &entry.child);
            }
        }
        (resolved, implementers)
    };
    index.implementers = implementers;
    for (child, base_index, parent) in named {
        if let Some(slot) = index
            .parents
            .get_mut(&child)
            .and_then(|held| held.get_mut(base_index))
        {
            *slot = parent;
        }
    }
}

/// The simple names a search for the files' bases asks for: each written
/// base, its last dotted part, and the last part of what an import binds
/// it to.
pub fn searched_names(files: &[Read]) -> BTreeSet<String> {
    let mut names = BTreeSet::new();
    for file in files {
        let classes = file.extracted.classes.iter();
        let written = classes
            .flat_map(|class| class.extends.iter().chain(&class.implements))
            .map(|parent| &parent.written);
        let links = file.extracted.extras.prototype_links.iter();
        for base in written.chain(links.map(|link| &link.written)) {
            names.insert(base.clone());
            names.insert(last_part(base).to_owned());
        }
        for step in &file.steps {
            if let Step::Import {
                clauses: Some(clauses),
                ..
            } = step
            {
                for clause in clauses {
                    if let imports::Clause::Named { imported, .. } = clause {
                        names.insert(imported.clone());
                    }
                }
            }
            if let Step::Require { bound, .. } = step {
                match bound {
                    imports::Required::Names(bound) => {
                        names.extend(bound.iter().map(|(_, imported)| imported.clone()));
                    }
                    imports::Required::Member { imported, .. } => {
                        names.insert(imported.clone());
                    }
                    imports::Required::Whole(_) | imports::Required::Nothing => {}
                }
            }
        }
    }
    names
}

#[cfg(test)]
pub(crate) mod tests;
