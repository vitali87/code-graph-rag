//! The Python face of `engine`: the `Engine`, `IgnoreRules`,
//! `ChangeBaseline` and `ModuleNaming` classes that
//! `codebase_rag/engine_frame.py` wraps. They are internal to cgr, not part
//! of its public surface.
//!
//! A row the frame builds for the ingestor crosses as the tuple
//! `(label, [(key, value), ...], start, rel_type, end)`: the node's label
//! and its properties in order, then the edge from what contains it, each
//! end a `(label, key, value)` node identifier.
//!
//! The Go engine's methods (`go_*`, `engine::go`), which nothing a user
//! runs calls yet: only a run under the preview asks for Go's index. A Go
//! build constraint crosses as `builds.Expr`'s fields in order, `(op, name,
//! parts, size, depth)`, each of `parts` the same. The type checker's facts
//! (`go_type_facts`) cross as `GoSemanticFacts`' fields in order, each a
//! list: call sites as `(file, line, col, name, target_file, target_line,
//! target_col)`, external sites as `(file, line, col, name)`, pairs as
//! `(file, line, col, interface_file, interface_line, interface_col)`, the
//! degraded and analysed anchors, the checked files and the compared types
//! as `(file, line, col)`; each event as `(template, level, {field: value})`.
//! `go_index` hands the index back with a `GoIndex`, which holds it until
//! stage 6 hands it to `go_link`, the type checker's join and the interface
//! link. Read with the tree walks' rules, the `GoIndex` also hands each Go
//! file's node properties back (`go_definition_props`), its node and
//! relationship rows (`go_definition_rows`), and what its pass 2 and its
//! receiver methods queue for after stage 6 (`go_definition_facts`).
//! `go_read` reads a run's Go files ahead of pass 2 into a `GoRead`, which
//! hands each file's definitions to pass 2 (`go_definitions`) and its reads
//! to `go_index`'s fold; the `GoIndex` then hands back what pass 2 records
//! of Go's definitions besides the registry (`go_records`).

use std::borrow::Cow;
use std::collections::{BTreeMap, BTreeSet, HashMap, HashSet};
use std::ffi::OsString;
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex};

use pyo3::exceptions::{PyIndexError, PyRuntimeError, PyTypeError, PyValueError};
use pyo3::prelude::*;
use pyo3::pybacked::PyBackedBytes;
use pyo3::types::{PyBytes, PyDict, PyList, PyString, PyTuple};

use super::base_search;
use super::discover;
use super::go::builds::Expr;
use super::go::facts::{self as go_facts, Groups, Pending, PendingFacts, PendingType, Span};
use super::go::flow_scan::FlowScan;
use super::go::gotypes::events::{Event, Field};
use super::go::gotypes::payload::{self as gotypes_payload, Facts, InRepoModules, Pair};
use super::go::gotypes::{self, Limits, Request};
use super::go::imports::ModulePath;
use super::go::link::{self, Property};
use super::go::props::{self as go_props, NodeRow, Value};
use super::go::rows::{self as go_rows, Endpoint, Relationship, RowInputs};
use super::go::{calls, changes, interfaces, syntax, GoRead, GO_LANGUAGE};
use super::ignore::{self, PatternError};
use super::js_ts::calls::accessors::AccessorUse;
use super::js_ts::calls::edges::CallEdges;
use super::js_ts::calls::flow::Flows;
use super::js_ts::calls::io as js_ts_io;
use super::js_ts::calls::judge::Callee;
use super::js_ts::calls::resolver::{Receiver, Resolved};
use super::js_ts::calls::spans::SpanBinding;
use super::js_ts::calls::view::{self as js_ts_view, CallPlace, ModuleTables, Place};
use super::js_ts::calls::{
    AccessorCaller, CallerNode, CallerTypes, CallsQuery, NameQuery, Written,
};
use super::js_ts::flow_scan::Asked as FlowSource;
use super::js_ts::{
    self, bases as js_ts_bases, component as js_ts_component, extract as js_ts_extract,
    facts as js_ts_facts, fold as js_ts_fold, imports as js_ts_imports,
    index_lines as js_ts_index_lines, parents as js_ts_parents, props as js_ts_props,
    queries as js_ts_queries, resolve as js_ts_resolve, rows as js_ts_rows, syntax as js_ts_syntax,
    tables as js_ts_tables, Claim, Grammar, JsTsFile, WalkRules,
};
use super::merge::{self, FileSummary, Held, NamingInputs};
use super::py::interpreter::{holds, Running};
use super::py::stdlib::Library;
use super::py::{self as python_engine, props as python_props, syntax as python_syntax};
use super::read::{self, PythonSource};
use super::rows::{self, ContainedRow, NodeId};
use super::state::{self, json, Entries};
use super::string_calls::{self, Callable, StringCalls};
use super::structure;
use crate::trees::python::{interface_rules_of, rules_from};
use crate::trees::{describe, Described};

#[pyclass(frozen, name = "Engine", module = "cgr_graph_rs")]
pub struct PyEngine {
    engine: super::Engine,
}

#[pymethods]
impl PyEngine {
    /// An engine on `threads` worker threads; 0, the default, means one per
    /// available core.
    #[new]
    #[pyo3(signature = (threads = 0))]
    fn new(threads: usize) -> PyResult<Self> {
        super::Engine::new(threads)
            .map(|engine| PyEngine { engine })
            .map_err(|error| PyRuntimeError::new_err(error.to_string()))
    }

    /// How many worker threads the engine runs.
    #[getter]
    fn threads(&self) -> usize {
        self.engine.threads()
    }

    /// The languages this build indexes, whole families only
    /// (`index_engine.rust_engine_languages()`, docs/reports/PHASE3_GO.md,
    /// section 6): Go, and JavaScript, TypeScript and TSX
    /// (docs/reports/PHASE4_JSTS.md, section 7).
    #[staticmethod]
    fn languages() -> Vec<&'static str> {
        std::iter::once(GO_LANGUAGE)
            .chain(Grammar::ALL.map(Grammar::name))
            .collect()
    }

    /// Each file's md5 as lowercase hex, in the order given, or `None` for a
    /// file that cannot be read. The interpreter lock is released while the
    /// files are read.
    fn md5_files(&self, py: Python<'_>, paths: Vec<PathBuf>) -> Vec<Option<String>> {
        py.detach(|| self.engine.md5_files(&paths))
    }

    /// `cs.CGR_STATE_FILENAMES` as the walk holds it.
    #[classattr]
    #[pyo3(name = "STATE_FILENAMES")]
    fn state_filenames() -> Vec<&'static str> {
        discover::STATE_FILENAMES.to_vec()
    }

    /// `cs.ROOT_DIR_KEY` as the walk holds it.
    #[classattr]
    #[pyo3(name = "ROOT_DIR_KEY")]
    fn root_dir_key() -> &'static str {
        discover::ROOT_DIR_KEY
    }

    /// `cs.TRACKED_SOURCE_DIR_NAMES` as the rescue holds it.
    #[classattr]
    #[pyo3(name = "TRACKED_SOURCE_DIR_NAMES")]
    fn tracked_source_dir_names() -> Vec<&'static str> {
        ignore::TRACKED_SOURCE_DIR_NAMES.to_vec()
    }

    /// The characters `cs.TRACKED_PATH_PATTERN_CHARS` finds, as one str.
    #[classattr]
    #[pyo3(name = "TRACKED_PATH_PATTERN_CHARS")]
    fn tracked_path_pattern_chars() -> String {
        ignore::TRACKED_PATH_PATTERN_CHARS.iter().collect()
    }

    /// `cs.GIT_RUN_NOTHING_ARGS` as the rescue holds it.
    #[classattr]
    #[pyo3(name = "GIT_RUN_NOTHING_ARGS")]
    fn git_run_nothing_args() -> Vec<&'static str> {
        ignore::GIT_RUN_NOTHING_ARGS.to_vec()
    }

    /// `cs.GIT_RUN_NOTHING_ENV`'s items as the rescue holds them.
    #[classattr]
    #[pyo3(name = "GIT_RUN_NOTHING_ENV")]
    fn git_run_nothing_env() -> Vec<(&'static str, &'static str)> {
        ignore::GIT_RUN_NOTHING_ENV.to_vec()
    }

    /// `cs.GIT_LS_FILES_TIMEOUT_S` as the rescue holds it.
    #[classattr]
    #[pyo3(name = "GIT_LS_FILES_TIMEOUT_S")]
    fn git_ls_files_timeout_s() -> u64 {
        ignore::GIT_LS_FILES_TIMEOUT.as_secs()
    }

    /// The repository's file plan: what `walk_eligible_files(root, exclude,
    /// unignore)` yields and reports, and each file's md5, as the tuple
    /// `(files, dirs, symlinks, special, undecodable, hashes)`. `files`
    /// holds `(dirpath, filename, rel_path)` in walk order, `dirs` what
    /// `on_dir` receives, in order, and each report list the path from the
    /// root of every entry reported, a name that is not UTF-8 spelled as
    /// Python spells it. Raises `ValueError` where Python's walk raises on
    /// a pattern pathspec refuses. The interpreter lock is released for the
    /// walk and the hashing.
    #[pyo3(signature = (root, exclude = None, unignore = None))]
    fn file_plan<'py>(
        &self,
        py: Python<'py>,
        root: PathBuf,
        exclude: Option<&Bound<'py, PyAny>>,
        unignore: Option<&Bound<'py, PyAny>>,
    ) -> PyResult<Bound<'py, PyTuple>> {
        let rules = ignore::IgnoreRules::new(strings(exclude)?, strings(unignore)?);
        let plan = py
            .detach(|| self.engine.file_plan(root.as_os_str(), &rules))
            .map_err(value_error)?;
        // One str per folder, shared by its files' tuples.
        let dirpaths: Vec<Bound<'py, PyString>> = plan
            .dirs
            .iter()
            .map(|dir| {
                let Ok(dirpath) = dir.dirpath.as_os_str().into_pyobject(py);
                dirpath
            })
            .collect();
        let files = PyList::new(
            py,
            plan.files.iter().map(|file| {
                (
                    dirpaths[file.dir].clone(),
                    file.name.as_str(),
                    file.rel_path.as_str(),
                )
            }),
        )?;
        let dirs = PyList::new(
            py,
            plan.dirs
                .iter()
                .zip(&dirpaths)
                .map(|(dir, dirpath)| (dir.key.as_str(), dirpath.clone())),
        )?;
        let reported = |paths: &[OsString]| PyList::new(py, paths.iter().map(OsString::as_os_str));
        PyTuple::new(
            py,
            [
                files.into_any(),
                dirs.into_any(),
                reported(&plan.links)?.into_any(),
                reported(&plan.special)?.into_any(),
                reported(&plan.undecodable)?.into_any(),
                PyList::new(py, plan.hashes)?.into_any(),
            ],
        )
    }

    /// `cs.HASH_CACHE_FILENAME`, `cs.DIR_MTIMES_FILENAME`,
    /// `cs.HASH_CACHE_UNREADABLE`, `cs.CGR_STATE_DIRNAME`,
    /// `cs.CGR_STATE_LOCK_FILENAMES`, `cs.EDIT_HISTORY_FILENAME`,
    /// `cs.PROJECT_NAME_DIGEST_MARKER` and `cs.PROJECT_NAME_DIGEST_LEN` as
    /// the state files hold them, and the digit limit the reader takes as
    /// `sys.get_int_max_str_digits()`.
    #[classattr]
    #[pyo3(name = "HASH_CACHE_FILENAME")]
    fn hash_cache_filename() -> &'static str {
        state::HASH_CACHE_FILENAME
    }

    #[classattr]
    #[pyo3(name = "DIR_MTIMES_FILENAME")]
    fn dir_mtimes_filename() -> &'static str {
        state::DIR_MTIMES_FILENAME
    }

    #[classattr]
    #[pyo3(name = "HASH_CACHE_UNREADABLE")]
    fn hash_cache_unreadable() -> &'static str {
        state::UNREADABLE
    }

    #[classattr]
    #[pyo3(name = "STATE_DIRNAME")]
    fn state_dirname() -> &'static str {
        state::STATE_DIRNAME
    }

    #[classattr]
    #[pyo3(name = "STATE_LOCK_FILENAMES")]
    fn state_lock_filenames() -> Vec<&'static str> {
        state::LOCK_FILENAMES.to_vec()
    }

    #[classattr]
    #[pyo3(name = "EDIT_HISTORY_FILENAME")]
    fn edit_history_filename() -> &'static str {
        state::EDIT_HISTORY_FILENAME
    }

    #[classattr]
    #[pyo3(name = "PROJECT_NAME_DIGEST_MARKER")]
    fn project_name_digest_marker() -> &'static str {
        state::DIGEST_MARKER
    }

    #[classattr]
    #[pyo3(name = "PROJECT_NAME_DIGEST_LEN")]
    fn project_name_digest_len() -> usize {
        state::DIGEST_LEN
    }

    #[classattr]
    #[pyo3(name = "INT_MAX_STR_DIGITS")]
    fn int_max_str_digits() -> usize {
        json::INT_MAX_STR_DIGITS
    }

    /// The checkout's state folder, `state_dir(repo)` under `cgr_home`
    /// (CGR_HOME, its `~` expanded), or None for a path Python cannot name.
    /// Nothing is created.
    fn state_dir(&self, py: Python<'_>, cgr_home: PathBuf, repo: PathBuf) -> Option<OsString> {
        py.detach(|| state::state_dir(&cgr_home, &repo).map(PathBuf::into_os_string))
    }

    /// `prepare_state_dir(repo)` under `cgr_home`, but for the edit
    /// history, which stays Python's: `(dir, adopted, failed,
    /// unavailable)`, the names moved in, each name left in the checkout
    /// with why, and why the folder could not be created. None for a path
    /// Python cannot name.
    #[allow(clippy::type_complexity)]
    fn prepare_state_dir(
        &self,
        py: Python<'_>,
        cgr_home: PathBuf,
        repo: PathBuf,
    ) -> Option<(OsString, Vec<String>, Vec<(String, String)>, Option<String>)> {
        let prepared = py.detach(|| state::prepare_state_dir(&cgr_home, &repo))?;
        Some((
            prepared.dir.into_os_string(),
            prepared.adopted,
            prepared
                .failed
                .into_iter()
                .map(|(name, error)| (name, error.to_string()))
                .collect(),
            prepared.unavailable.map(|error| error.to_string()),
        ))
    }

    /// The hash cache at `path` as `_load_hash_cache` reads it: `(entries,
    /// error)`, each `(name, hash)` in the file's order, and why a file
    /// that is there could not be used.
    fn read_hash_cache(
        &self,
        py: Python<'_>,
        path: PathBuf,
    ) -> (Vec<(String, String)>, Option<String>) {
        let read = py.detach(|| state::read_hash_cache(&path));
        (read.entries.into_items(), read.error)
    }

    /// The folder times at `path` as `_load_dir_mtimes` reads them.
    fn read_dir_mtimes(&self, py: Python<'_>, path: PathBuf) -> Vec<(String, f64)> {
        py.detach(|| state::read_dir_mtimes(&path)).into_items()
    }

    /// `json.dumps(dict(entries), indent=2)`, as the frame writes the cache.
    fn hash_cache_text(&self, entries: Vec<(String, String)>) -> String {
        state::hash_cache_text(&entries.into_iter().collect())
    }

    /// `json.dumps(dict(entries))`, as the frame writes the folder times.
    fn dir_mtimes_text(&self, entries: Vec<(String, f64)>) -> String {
        state::dir_mtimes_text(&entries.into_iter().collect())
    }

    /// `_publish_hash_cache(path, dict(entries), stamp)`: written to a
    /// temporary file, stamped, forced to disk and renamed. Raises OSError,
    /// the previous cache left as it was.
    fn publish_hash_cache(
        &self,
        py: Python<'_>,
        path: PathBuf,
        entries: Vec<(String, String)>,
        stamp: f64,
    ) -> PyResult<()> {
        let entries: Entries<String> = entries.into_iter().collect();
        Ok(py.detach(|| state::publish_hash_cache(&path, &entries, stamp))?)
    }

    /// `_save_dir_mtimes(path, dict(entries))`. Raises OSError.
    fn save_dir_mtimes(
        &self,
        py: Python<'_>,
        path: PathBuf,
        entries: Vec<(String, f64)>,
    ) -> PyResult<()> {
        let entries: Entries<f64> = entries.into_iter().collect();
        Ok(py.detach(|| state::save_dir_mtimes(&path, &entries))?)
    }

    /// `_is_already_in_sync`'s file half for the repository whose hash
    /// cache and folder times are at these paths, under these sets;
    /// `discard_cache` for a run that ignores the cache. Raises
    /// `ValueError` where Python raises on a pattern pathspec refuses. The
    /// interpreter lock is released meanwhile.
    #[pyo3(signature = (repo, cache_path, dir_mtimes_path, discard_cache, exclude = None, unignore = None))]
    #[allow(clippy::too_many_arguments)]
    fn in_sync<'py>(
        &self,
        py: Python<'py>,
        repo: PathBuf,
        cache_path: PathBuf,
        dir_mtimes_path: PathBuf,
        discard_cache: bool,
        exclude: Option<&Bound<'py, PyAny>>,
        unignore: Option<&Bound<'py, PyAny>>,
    ) -> PyResult<bool> {
        let rules = ignore::IgnoreRules::new(strings(exclude)?, strings(unignore)?);
        let inputs = state::SyncInputs {
            repo: repo.as_os_str(),
            cache_path: &cache_path,
            dir_mtimes_path: &dir_mtimes_path,
            discard_cache,
        };
        py.detach(|| self.engine.in_sync(&inputs, &rules))
            .map_err(value_error)
    }

    /// A run's baseline, read as `_hash_baseline` reads it, before the run
    /// writes its placeholder cache: the hash cache at `cache_path` unless
    /// the run is forced (`force`), ignores it (`cache_dead`) or the cache
    /// is another project's (`project_mismatch`), less `stale_keys`, every
    /// file forced when `parser_changed`.
    #[allow(clippy::too_many_arguments)]
    fn change_baseline(
        &self,
        py: Python<'_>,
        cache_path: PathBuf,
        force: bool,
        single: bool,
        cache_dead: bool,
        project_mismatch: bool,
        parser_changed: bool,
        stale_keys: &Bound<'_, PyAny>,
    ) -> PyResult<PyChangeBaseline> {
        let stale: BTreeSet<String> = strings(Some(stale_keys))?.into_iter().collect();
        let baseline = py.detach(|| {
            state::baseline(state::BaselineInputs {
                cache_path: &cache_path,
                force,
                single,
                cache_dead,
                project_mismatch,
                parser_changed,
                stale,
            })
        });
        Ok(PyChangeBaseline { baseline })
    }

    /// A run's change detection from `baseline`: the repository walked under
    /// these sets, or for a single-file run its target (`single_key` None
    /// when the rules leave it out), with the graph's module paths when the
    /// run asked the graph (None when it could not answer): what
    /// `engine_frame.FileChanges` holds but the state folder, in its order,
    /// the cache to publish and the folder times as the text the frame
    /// would write. Raises
    /// `ValueError` where Python's walk raises on a pattern. The
    /// interpreter lock is released for the walk and the hashing.
    #[pyo3(signature = (baseline, repo, exclude = None, unignore = None, single_path = None, single_key = None, graph_paths = None))]
    #[allow(clippy::too_many_arguments)]
    fn changes<'py>(
        &self,
        py: Python<'py>,
        baseline: &PyChangeBaseline,
        repo: PathBuf,
        exclude: Option<&Bound<'py, PyAny>>,
        unignore: Option<&Bound<'py, PyAny>>,
        single_path: Option<PathBuf>,
        single_key: Option<String>,
        graph_paths: Option<&Bound<'py, PyAny>>,
    ) -> PyResult<Bound<'py, PyTuple>> {
        let rules = ignore::IgnoreRules::new(strings(exclude)?, strings(unignore)?);
        let graph_paths: Option<HashSet<String>> = match graph_paths {
            Some(paths) if !paths.is_none() => Some(strings(Some(paths))?.into_iter().collect()),
            _ => None,
        };
        let inputs = state::ChangeInputs {
            repo: repo.as_os_str(),
            single: single_path.map(|path| state::SingleTarget {
                path,
                key: single_key,
            }),
            graph_paths,
        };
        let changes = py
            .detach(|| self.engine.changes(&baseline.baseline, inputs, &rules))
            .map_err(value_error)?;
        let baseline = &baseline.baseline;
        let fields: [Bound<'py, PyAny>; 15] = [
            baseline.cache_mtime.into_pyobject(py)?.into_any(),
            baseline.full_build.into_pyobject(py)?.to_owned().into_any(),
            sorted(py, &baseline.forced)?,
            PyList::new(py, changes.hashes.iter())?.into_any(),
            sorted(py, &changes.unreadable)?,
            sorted(py, &changes.current)?,
            PyList::new(py, changes.changed)?.into_any(),
            changes.gone.into_pyobject(py)?.into_any(),
            PyList::new(py, changes.deleted_first)?.into_any(),
            sorted(py, &changes.deleted)?,
            changes
                .merge_base
                .map(Entries::into_items)
                .into_pyobject(py)?
                .into_any(),
            changes.stamp.into_pyobject(py)?.into_any(),
            changes
                .mtimes
                .as_ref()
                .map(|mtimes| mtimes.iter().map(|(k, &v)| (k, v)).collect::<Vec<_>>())
                .into_pyobject(py)?
                .into_any(),
            changes
                .prepared
                .as_ref()
                .map(state::hash_cache_text)
                .into_pyobject(py)?
                .into_any(),
            changes
                .mtimes
                .as_ref()
                .map(state::dir_mtimes_text)
                .into_pyobject(py)?
                .into_any(),
        ];
        PyTuple::new(py, fields)
    }

    /// The graph schema's names the frame's rows carry, as it holds them:
    /// `cs.NodeLabel`'s, the property keys and `cs.RelationshipType`'s.
    #[classattr]
    #[pyo3(name = "NODE_LABELS")]
    fn node_labels() -> Vec<&'static str> {
        rows::NODE_LABELS.to_vec()
    }

    #[classattr]
    #[pyo3(name = "PROPERTY_KEYS")]
    fn property_keys() -> Vec<&'static str> {
        rows::PROPERTY_KEYS.to_vec()
    }

    #[classattr]
    #[pyo3(name = "RELATIONSHIP_TYPES")]
    fn relationship_types() -> Vec<&'static str> {
        rows::RELATIONSHIP_TYPES.to_vec()
    }

    /// The structure pass over the repository at `root`, for the project
    /// `project_name`, a folder holding a file named as any of `markers` a
    /// package: `(elements, rows)`, the `structural_elements` map as
    /// `(path from the root, qualified name or None)` pairs in Python's
    /// order, and the Package and Folder rows in the order Python writes
    /// them. `case_table`, `str.lower`'s table of each character it
    /// changes as `(character, lowered)` pairs, is given where Python's
    /// paths compare without case, and folders are then compared as their
    /// lowered names. Raises `ValueError` where Python's walk raises on a
    /// pattern. The interpreter lock is released for the walk.
    #[pyo3(signature = (root, project_name, markers, exclude = None, unignore = None, case_table = None))]
    #[allow(clippy::too_many_arguments)]
    fn structure<'py>(
        &self,
        py: Python<'py>,
        root: PathBuf,
        project_name: String,
        markers: &Bound<'py, PyAny>,
        exclude: Option<&Bound<'py, PyAny>>,
        unignore: Option<&Bound<'py, PyAny>>,
        case_table: Option<Vec<(char, String)>>,
    ) -> PyResult<Bound<'py, PyTuple>> {
        let rules = ignore::IgnoreRules::new(strings(exclude)?, strings(unignore)?);
        let markers = strings(Some(markers))?;
        let paths = structure::PathRules {
            case: case_table.map(structure::CaseTable::new),
            ..structure::PathRules::default()
        };
        let found = py
            .detach(|| {
                self.engine
                    .structure(root.as_os_str(), &project_name, &markers, &rules, &paths)
            })
            .map_err(value_error)?;
        let rows = found
            .rows
            .iter()
            .map(|row| row_tuple(py, row))
            .collect::<PyResult<Vec<_>>>()?;
        (found.elements, rows).into_pyobject(py)
    }

    /// The File row of each of `paths`, in order, as `process_generic_file`
    /// writes it for a repository at `root` whose structure map is
    /// `elements`; None for a path not under `root`, or one whose folder
    /// `Path.resolve()` raises on. The running Python's rules: whether a
    /// name ending in a dot has a suffix (`dot_suffix`), whether resolving
    /// a loop of links raises (`loop_raises`), and `case_table`, as
    /// `structure` takes it. The interpreter lock is released meanwhile.
    #[pyo3(signature = (root, project_name, elements, paths, dot_suffix, loop_raises = false, case_table = None))]
    #[allow(clippy::too_many_arguments)]
    fn file_rows<'py>(
        &self,
        py: Python<'py>,
        root: PathBuf,
        project_name: String,
        elements: Vec<(String, Option<String>)>,
        paths: Vec<PathBuf>,
        dot_suffix: bool,
        loop_raises: bool,
        case_table: Option<Vec<(char, String)>>,
    ) -> PyResult<Bound<'py, PyList>> {
        let rules = structure::PathRules {
            case: case_table.map(structure::CaseTable::new),
            dot_suffix,
            loop_raises,
        };
        let found = py.detach(|| {
            self.engine
                .file_rows(&root, &project_name, &elements, &paths, &rules)
        });
        let rows = found
            .iter()
            .map(|row| row.as_ref().map(|row| row_tuple(py, row)).transpose())
            .collect::<PyResult<Vec<_>>>()?;
        PyList::new(py, rows)
    }

    /// The module-name plan for the files a run parsed into the module map,
    /// each claim `(walk_index, path from the root, language)`: the modules
    /// as `(qualified name, path, language)`, by name, as the frame's merge
    /// folds them in walk order under `naming`. `dot_suffix` is whether the
    /// running Python gives a name ending in a dot a suffix. Raises
    /// `ValueError` where Python raises on a pattern pathspec refuses. The
    /// interpreter lock is released for the folders' listings and the fold.
    #[pyo3(signature = (root, project_name, naming, claims, dot_suffix, exclude = None, unignore = None))]
    #[allow(clippy::too_many_arguments)]
    fn module_plan<'py>(
        &self,
        py: Python<'py>,
        root: PathBuf,
        project_name: String,
        naming: &PyModuleNaming,
        claims: Vec<(usize, String, String)>,
        dot_suffix: bool,
        exclude: Option<&Bound<'py, PyAny>>,
        unignore: Option<&Bound<'py, PyAny>>,
    ) -> PyResult<Vec<(String, String, String)>> {
        let rules = ignore::IgnoreRules::new(strings(exclude)?, strings(unignore)?);
        let summaries = claims
            .into_iter()
            .map(|(walk_index, path, language)| FileSummary::new(walk_index, path, language))
            .collect();
        let inputs = NamingInputs {
            root: &root,
            project_name: &project_name,
            rules: &rules,
            naming: &naming.naming,
            dot_suffix,
        };
        let index = py
            .detach(|| self.engine.merge(summaries, &inputs))
            .map_err(value_error)?;
        Ok(index
            .modules
            .into_iter()
            .map(|(qn, module)| (qn, module.path, module.language))
            .collect())
    }

    /// `keys`, folders' paths from `root` as `as_posix()` spells them (`.`
    /// for the root), in the order the structure pass writes them, compared
    /// as `case_table` says (see `structure`). The order alone, for a test
    /// to hold to `sorted()` over each flavour of path on any system.
    #[staticmethod]
    #[pyo3(signature = (root, keys, case_table = None))]
    fn folder_order(
        root: PathBuf,
        keys: Vec<String>,
        case_table: Option<Vec<(char, String)>>,
    ) -> Vec<String> {
        let case = case_table.map(structure::CaseTable::new);
        super::Engine::folder_order(&root, &keys, case.as_ref())
            .into_iter()
            .map(str::to_owned)
            .collect()
    }

    /// The Go grammar's node kinds, tokens and field names the Go engine
    /// reads (`engine::go::syntax`), each checked against the grammar.
    #[classattr]
    #[pyo3(name = "GO_NODE_KINDS")]
    fn go_node_kinds() -> Vec<&'static str> {
        syntax::NODE_KINDS.to_vec()
    }

    #[classattr]
    #[pyo3(name = "GO_TOKENS")]
    fn go_tokens() -> Vec<&'static str> {
        syntax::TOKENS.to_vec()
    }

    #[classattr]
    #[pyo3(name = "GO_FIELDS")]
    fn go_fields() -> Vec<&'static str> {
        syntax::FIELDS.to_vec()
    }

    /// The graph's names the interface link's rows carry, each as `(name in
    /// codebase_rag/constants, value)` (`engine::go::link::NAMES`).
    #[classattr]
    #[pyo3(name = "GO_LINK_NAMES")]
    fn go_link_names() -> Vec<(&'static str, &'static str)> {
        link::NAMES.to_vec()
    }

    /// The graph's names and constants the call pass's rows carry, each as
    /// `(name in codebase_rag/constants, value)` (`engine::go::calls::NAMES`).
    #[classattr]
    #[pyo3(name = "GO_CALL_NAMES")]
    fn go_call_names() -> Vec<(&'static str, &'static str)> {
        calls::NAMES.to_vec()
    }

    /// The graph's names the definitions' node rows carry, each as `(name
    /// in codebase_rag/constants, value)` (`engine::go::props::NAMES`), and
    /// the keywords that are never a modifier (`cs.EXCLUDED_KEYWORDS`).
    #[classattr]
    #[pyo3(name = "GO_DEFINITION_NAMES")]
    fn go_definition_names() -> (Vec<(&'static str, &'static str)>, Vec<&'static str>) {
        (
            go_props::NAMES.to_vec(),
            go_props::EXCLUDED_KEYWORDS.to_vec(),
        )
    }

    /// The JavaScript, TypeScript and TSX grammars' node kinds, tokens and
    /// field names the JS/TS engine reads (`engine::js_ts::syntax`), each
    /// checked against the grammars that hold it.
    #[classattr]
    #[pyo3(name = "JS_TS_NODE_KINDS")]
    fn js_ts_node_kinds() -> Vec<&'static str> {
        [
            js_ts_syntax::NODE_KINDS,
            js_ts_syntax::TYPESCRIPT_NODE_KINDS,
            js_ts_syntax::JSX_NODE_KINDS,
            js_ts_syntax::JAVASCRIPT_ONLY_NODE_KINDS,
            js_ts_syntax::TYPESCRIPT_ONLY_NODE_KINDS,
        ]
        .concat()
    }

    #[classattr]
    #[pyo3(name = "JS_TS_TOKENS")]
    fn js_ts_tokens() -> Vec<&'static str> {
        [js_ts_syntax::TOKENS, js_ts_syntax::TYPESCRIPT_TOKENS].concat()
    }

    #[classattr]
    #[pyo3(name = "JS_TS_FIELDS")]
    fn js_ts_fields() -> Vec<&'static str> {
        [
            js_ts_syntax::FIELDS,
            js_ts_syntax::TYPESCRIPT_FIELDS,
            js_ts_syntax::JSX_FIELDS,
        ]
        .concat()
    }

    /// The graph's names the JS/TS rows carry beyond Go's, each as `(name in
    /// codebase_rag/constants, value)` (`engine::js_ts::props::NAMES`), and
    /// the highlights query each language's modifiers are read with, by
    /// language (`engine::js_ts::props::highlights_text`).
    #[classattr]
    #[pyo3(name = "JS_TS_DEFINITION_NAMES")]
    fn js_ts_definition_names() -> JsTsDefinitionNames {
        (
            js_ts_props::NAMES.to_vec(),
            Grammar::ALL
                .into_iter()
                .map(|grammar| (grammar.name(), js_ts_props::highlights_text(grammar)))
                .collect(),
        )
    }

    /// The graph's names the JS/TS definitions' rows carry beyond Go's,
    /// each as `(name in codebase_rag/constants, value)`
    /// (`engine::js_ts::rows::NAMES`).
    #[classattr]
    #[pyo3(name = "JS_TS_DEFINITION_ROW_NAMES")]
    fn js_ts_definition_row_names() -> Vec<(&'static str, &'static str)> {
        js_ts_rows::NAMES.to_vec()
    }

    /// The project index hand-off's JS/TS sections as the fold writes them
    /// (`engine::js_ts::index_lines`): its header, each kind of line by its
    /// `cs.HandoffKind` member, each key of a line's value by its constant's
    /// name in codebase_rag/constants, and each kind of export by its
    /// `cs.JsExportKind` member.
    #[classattr]
    #[pyo3(name = "JS_TS_INDEX_NAMES")]
    fn js_ts_index_names() -> JsTsIndexNames {
        (
            js_ts_index_lines::HEADER,
            js_ts_index_lines::KINDS.to_vec(),
            js_ts_index_lines::KEYS.to_vec(),
            js_ts_tables::ExportKind::ALL
                .iter()
                .map(|(member, kind)| (*member, kind.name()))
                .collect(),
        )
    }

    /// What the fold names a JS/TS base by (`engine::js_ts::bases`): the
    /// global classes a base found nowhere is one of, the labels a base can
    /// have, and the prefix a global class is held under.
    #[classattr]
    #[pyo3(name = "JS_TS_BASE_NAMES")]
    fn js_ts_base_names() -> (Vec<&'static str>, Vec<&'static str>, &'static str) {
        (
            js_ts_bases::GLOBAL_CLASSES.to_vec(),
            js_ts_bases::BASE_LABELS.to_vec(),
            js_ts_bases::BUILTIN,
        )
    }

    /// The queries the JS/TS engine runs, each as `(name of the constant
    /// in codebase_rag/constants/ast_js.py, text)`
    /// (`engine::js_ts::queries::TEXTS`); `imports` is the parser loader's
    /// imports query.
    #[classattr]
    #[pyo3(name = "JS_TS_QUERIES")]
    fn js_ts_queries() -> Vec<(&'static str, &'static str)> {
        js_ts_queries::TEXTS.to_vec()
    }

    /// Stage 4 for the JS/TS files of a run (`engine::js_ts`): each of
    /// `claims`, `(path from the root, language, module name)`, read whole
    /// under `root` once on the pool and summarised as pass 2 registers it
    /// up to its module extras. `rules` are the tree walks' rules as
    /// `native_trees.rules()` gives them. In the order of `claims`: for each
    /// file it read, its path, the md5 of the bytes read and its rows, each
    /// `(label, qualified name, properties)`, the Module's first; None for a
    /// file it could not read or parse. With `project_name`, the project's
    /// module resolution (`engine::js_ts::resolve`) resolves each file's
    /// specifiers from its own folder, and each file carries its import
    /// tables. The interpreter lock is released meanwhile.
    #[pyo3(signature = (root, claims, rules, project_name=None))]
    fn js_ts_read<'py>(
        &self,
        py: Python<'py>,
        root: PathBuf,
        claims: Vec<(String, String, String)>,
        rules: &Bound<'py, PyDict>,
        project_name: Option<String>,
    ) -> PyResult<Vec<Option<JsTsFileTuple<'py>>>> {
        let trees = rules_from(rules)?;
        let (interface, scopes) = interface_rules_of(rules)?;
        let claims: Vec<Claim> = claims
            .into_iter()
            .map(|(path, language, module_qn)| Claim {
                path,
                language,
                module_qn,
            })
            .collect();
        let walk_rules = WalkRules {
            trees: &trees,
            interface: Some((&interface, &scopes)),
            groups: js_ts_facts::Groups::default(),
        };
        let (read, targets) = py.detach(|| {
            let read = self.engine.js_ts_read(&root, &claims, &walk_rules);
            let targets = project_name.map(|project_name| {
                let resolver = js_ts_resolve::Resolver::load(&root, &project_name);
                self.engine.js_ts_read_targets(&resolver, &read)
            });
            (read, targets)
        });
        claims
            .iter()
            .zip(read)
            .map(|(claim, file)| {
                file.map(|file| {
                    let mut file = file;
                    let imports = targets.as_ref().map(|targets| {
                        js_ts_imports::build(&claim.module_qn, &file.imports, |request| {
                            &targets[&(file.path.clone(), request.clone())]
                        })
                    });
                    if let Some(imports) = &imports {
                        js_ts_parents::resolve(&mut file.classes, &imports.mapping);
                    }
                    js_ts_file_tuple(py, file, imports)
                })
                .transpose()
            })
            .collect()
    }

    /// The Python grammar's node kinds, tokens and field names the Python
    /// engine reads (`engine::py::syntax`), each checked against the grammar.
    #[classattr]
    #[pyo3(name = "PYTHON_NODE_KINDS")]
    fn python_node_kinds() -> Vec<&'static str> {
        python_syntax::NODE_KINDS.to_vec()
    }

    #[classattr]
    #[pyo3(name = "PYTHON_TOKENS")]
    fn python_tokens() -> Vec<&'static str> {
        python_syntax::TOKENS.to_vec()
    }

    #[classattr]
    #[pyo3(name = "PYTHON_FIELDS")]
    fn python_fields() -> Vec<&'static str> {
        python_syntax::FIELDS.to_vec()
    }

    /// The graph's names the Python rows carry beyond Go's and JS/TS's, each
    /// as `(name in codebase_rag/constants, value)`
    /// (`engine::py::props::NAMES`), and the highlights query their modifiers
    /// are read with.
    #[classattr]
    #[pyo3(name = "PYTHON_DEFINITION_NAMES")]
    fn python_definition_names() -> (Vec<(&'static str, &'static str)>, Option<String>) {
        (
            python_props::NAMES.to_vec(),
            python_props::highlights_text(),
        )
    }

    /// What a decorator outside the project that makes a property is named
    /// (`engine::py::methods::PROPERTY_DECORATORS`).
    #[classattr]
    #[pyo3(name = "PYTHON_PROPERTY_DECORATORS")]
    fn python_property_decorators() -> Vec<&'static str> {
        python_engine::methods::PROPERTY_DECORATORS.to_vec()
    }

    /// The names an enum's members are told by, and the node kinds masking an
    /// annotation reads that no Python tree holds: the classes whose
    /// subclasses are enums, the calls that make no member, and the kinds
    /// (`engine::py::facts`).
    #[classattr]
    #[pyo3(name = "PYTHON_FACT_NAMES")]
    fn python_fact_names() -> (Vec<&'static str>, Vec<&'static str>, Vec<&'static str>) {
        (
            python_engine::facts::ENUM_BASES.to_vec(),
            python_engine::facts::NON_MEMBER_CALLEES.to_vec(),
            python_engine::facts::OTHER_LANGUAGES_KINDS.to_vec(),
        )
    }

    /// Stage 4 for the Python files of a run (`engine::py`): each of `claims`,
    /// `(path from the root, module name, whether it is a notebook)`, read
    /// whole under `root` once on the pool and summarised as pass 2 registers
    /// it. `rules` are the tree walks' rules as `native_trees.rules()` gives
    /// them, and `decode`, `(path from the root, bytes) -> bytes`, Python's
    /// own reader of a source, called for one in an encoding the engine has no
    /// table of. `project` is the project's name and where it keeps its
    /// packages (`PythonLayoutTuple`). In the order of `claims`: for each file
    /// it read, its path, its module's name, the md5 of the bytes read, its
    /// rows, each `(label, qualified name, properties)`, the Module's first,
    /// its definitions named among its own alone, the names its `__all__`
    /// lists, None where it sets none or does not spell them out, its imports
    /// as written (`PythonImportTuple`) and what they bind
    /// (`PythonBindingsTuple`), and what its names hold once it has run
    /// (`PythonRuntimeTuple`; None where its statements nest too deep); None
    /// for a file it could not read or parse. `groups` are the capture groups
    /// whose members it reads (`PythonGroups`), and each file holds those and
    /// what its pass 2 queues for after stage 6. The interpreter lock is
    /// released meanwhile.
    #[pyo3(signature = (root, claims, rules, decode, project, groups=(false, false, false, None)))]
    fn python_read<'py>(
        &self,
        py: Python<'py>,
        root: PathBuf,
        claims: Vec<(String, String, bool)>,
        rules: &Bound<'py, PyDict>,
        decode: Py<PyAny>,
        project: (String, PythonLayoutTuple),
        groups: PythonGroups,
    ) -> PyResult<Vec<Option<PythonFileTuple<'py>>>> {
        let (name, (package, named, roots)) = project;
        let layout = python_engine::resolve::Layout {
            package,
            named,
            roots,
        };
        let trees = rules_from(rules)?;
        let (interface, scopes) = interface_rules_of(rules)?;
        let claims: Vec<python_engine::Claim> = claims
            .into_iter()
            .map(|(path, module_qn, notebook)| python_engine::Claim {
                path,
                module_qn,
                notebook,
            })
            .collect();
        let walk_rules = python_engine::WalkRules {
            trees: &trees,
            interface: Some((&interface, &scopes)),
            library: Library::default(),
            no_local_methods: false,
            groups: python_groups(groups),
        };
        let interpreter = Running::new(decode);
        let read = py.detach(|| {
            let project = python_engine::resolve::Project {
                name: &name,
                layout: &layout,
                files: &js_ts_resolve::files::Files::new(&root),
            };
            self.engine
                .python_read(&project, &claims, &walk_rules, &interpreter)
        });
        interpreter.raised()?;
        read.into_iter()
            .map(|file| {
                file.map(|file| python_file(py, file, Vec::new()))
                    .transpose()
            })
            .collect()
    }

    /// Stage 4 and the merge for the Python files of a run
    /// (`engine::py::fold`): every Python file of `claims`, `(place in the
    /// walk, path from the root, language)` of each file of the run that names
    /// a module, read as `python_read` reads one, under the module name
    /// `naming`, `dot_suffix`, `exclude` and `unignore` give it, and its
    /// definitions registered in the walk's order around the names `held`,
    /// `(qualified name, natural name, line, column, origin, label, whether it
    /// is a type)`, which are not Python's. `rules`, `decode` and `layout` are
    /// as there, and `library` is the text of the standard library's table.
    /// `elements` is the run's structure map and `case_table` the paths'
    /// (`js_ts_index`), and with `no_local_methods` the methods of a class a
    /// function declares are left out. `groups` are as in `python_read`.
    /// With `read`, a `PythonRead` of the same root, layout and groups
    /// (`python_read_ahead`), the files it holds are folded as it read them,
    /// but for one the claims now give another module name, which is read
    /// again.
    /// Returns each module and its file; each Python file read, in the walk's
    /// order, as `python_read` returns one but with its imports pointed at the
    /// modules Python loads, its methods that are properties or override the
    /// standard library's marked, and with the relationship rows that contain
    /// its Module and its definitions; each definition, `(qualified name,
    /// natural name, label, name, line, column)`, in the order registered;
    /// each class's bases in that order, `(class, place among its bases, name
    /// as pass 2 gives it, (name as stage 6 gives it, whether it is outside
    /// the project) or None, site)`; the files it could not read; and a
    /// `PythonLinked`, which says where a name leads. Raises `ValueError`
    /// where Python raises on a pattern. The interpreter lock is released
    /// meanwhile.
    #[allow(clippy::too_many_arguments)]
    #[pyo3(signature = (root, project_name, naming, claims, dot_suffix, exclude, unignore, held, rules, decode, layout, library, elements, case_table=None, no_local_methods=false, groups=(false, false, false, None), read=None))]
    fn python_index<'py>(
        &self,
        py: Python<'py>,
        root: PathBuf,
        project_name: String,
        naming: &PyModuleNaming,
        claims: Vec<(usize, String, String)>,
        dot_suffix: bool,
        exclude: Option<&Bound<'py, PyAny>>,
        unignore: Option<&Bound<'py, PyAny>>,
        held: Vec<PythonHeldName>,
        rules: &Bound<'py, PyDict>,
        decode: Py<PyAny>,
        layout: PythonLayoutTuple,
        library: String,
        elements: Vec<(String, Option<String>)>,
        case_table: Option<Vec<(char, String)>>,
        no_local_methods: bool,
        groups: PythonGroups,
        read: Option<&PyPythonRead>,
    ) -> PyResult<PythonIndexTuple<'py>> {
        let (package, named, roots) = layout;
        let layout = python_engine::resolve::Layout {
            package,
            named,
            roots,
        };
        let groups = python_groups(groups);
        let wanted = PythonReadFor {
            root: root.clone(),
            project_name: project_name.clone(),
            layout: layout.clone(),
            no_local_methods,
            groups,
        };
        if read.is_some_and(|read| read.of != wanted) {
            return Err(PyValueError::new_err(PYTHON_READ_NOT_COVERED));
        }
        let sources = read.map(|read| read.sources.clone()).unwrap_or_default();
        let ahead = read.and_then(PyPythonRead::taken);
        let trees = rules_from(rules)?;
        let (interface, scopes) = interface_rules_of(rules)?;
        let walk_rules = python_engine::WalkRules {
            trees: &trees,
            interface: Some((&interface, &scopes)),
            library: Library::read(&library),
            no_local_methods,
            groups,
        };
        let ignore_rules = ignore::IgnoreRules::new(strings(exclude)?, strings(unignore)?);
        let inputs = NamingInputs {
            root: &root,
            project_name: &project_name,
            rules: &ignore_rules,
            naming: &naming.naming,
            dot_suffix,
        };
        let held = held
            .into_iter()
            .map(
                |(qualified_name, natural, line, column, origin, label, is_type)| {
                    let held = Held {
                        qualified_name,
                        natural,
                        line,
                        column,
                        origin,
                    };
                    python_engine::fold::Foreign {
                        held,
                        label,
                        is_type,
                    }
                },
            )
            .collect();
        let case = case_table.map(structure::CaseTable::new);
        let interpreter = Running::new(decode.clone_ref(py));
        let folded = py.detach(|| {
            let project = python_engine::resolve::Project {
                name: &project_name,
                layout: &layout,
                files: &js_ts_resolve::files::Files::new(&root),
            };
            let reads = python_engine::fold::Reads {
                project: &project,
                sources: &sources,
                rules: &walk_rules,
                interpreter: &interpreter,
            };
            let engine = &self.engine;
            let prepared = engine.python_prepare(&claims, &inputs, &reads, ahead);
            prepared.map(|prepared| {
                let fold = engine.python_fold(prepared, &inputs, held, &walk_rules.library);
                let rows = js_ts_rows::RowInputs {
                    root: &root,
                    project_name: &project_name,
                    elements: &elements,
                    held: &fold.foreign,
                    case: case.as_ref(),
                };
                let rows =
                    python_engine::rows::relationships(&fold.index.registry, &fold.files, &rows);
                (fold, rows)
            })
        });
        interpreter.raised()?;
        let (fold, relationships) = folded.map_err(value_error)?;
        let unreadable = fold.unreadable.clone();
        let bases = fold.bases.clone();
        let run = python_engine::linked::Run {
            root: root.clone(),
            project_name: project_name.clone(),
            layout: layout.clone(),
            sources: sources.clone(),
            library: library.clone(),
        };
        let is_notebook = |path: &str| inputs.is_notebook(path);
        let (linked, files) = python_engine::linked::Linked::new(run, fold, is_notebook);
        let index = &linked.index;
        let modules = index.modules.iter();
        let modules = modules.map(|(name, module)| (name.clone(), module.path.clone()));
        let modules = modules.collect();
        let definitions = index.registry.registered().to_vec();
        let linked = PyPythonLinked { linked, decode };
        Ok((
            modules,
            files
                .into_iter()
                .zip(relationships)
                .map(|(file, rows)| python_file(py, file, rows))
                .collect::<PyResult<_>>()?,
            definitions
                .into_iter()
                .map(|held| {
                    let label = held.label.name();
                    let natural = held.natural;
                    (
                        held.qualified_name,
                        natural,
                        label,
                        held.name,
                        held.line,
                        held.column,
                    )
                })
                .collect(),
            bases.into_iter().map(python_base).collect(),
            unreadable,
            Py::new(py, linked)?,
        ))
    }

    /// The Python files of a run's walk read before its pass 2, held for
    /// `python_index` to fold (`read`). `claims` are the walk's, named by
    /// `naming` as there; `sources` the bytes the run read of the files it
    /// re-parses, by their path from the root, read in the disk's place now
    /// and by the fold; the rest as there. Returns the handle and, of each
    /// file of `sources` that was read, `(path, md5 of the bytes read, module
    /// qn, [(name asked for, name, label, line, column, place of its class)],
    /// [(name kept for a class, (line, column))], cut names)`: its definitions
    /// in the order pass 2 registers them, each asking for a name below its
    /// class's for a method, else below the module's, and the names an invalid
    /// byte cut short. Raises `ValueError` where Python raises on a pattern.
    /// The interpreter lock is released meanwhile.
    #[allow(clippy::too_many_arguments)]
    #[pyo3(signature = (root, project_name, naming, claims, dot_suffix, exclude, unignore, rules, decode, layout, sources, no_local_methods=false, groups=(false, false, false, None)))]
    fn python_read_ahead(
        &self,
        py: Python<'_>,
        root: PathBuf,
        project_name: String,
        naming: &PyModuleNaming,
        claims: Vec<(usize, String, String)>,
        dot_suffix: bool,
        exclude: Option<&Bound<'_, PyAny>>,
        unignore: Option<&Bound<'_, PyAny>>,
        rules: &Bound<'_, PyDict>,
        decode: Py<PyAny>,
        layout: PythonLayoutTuple,
        sources: HashMap<String, PyBackedBytes>,
        no_local_methods: bool,
        groups: PythonGroups,
    ) -> PyResult<(PyPythonRead, Vec<PythonSlots>)> {
        let (package, named, roots) = layout;
        let of = PythonReadFor {
            root,
            project_name,
            layout: python_engine::resolve::Layout {
                package,
                named,
                roots,
            },
            no_local_methods,
            groups: python_groups(groups),
        };
        let trees = rules_from(rules)?;
        let (interface, scopes) = interface_rules_of(rules)?;
        let walk_rules = python_engine::WalkRules {
            trees: &trees,
            interface: Some((&interface, &scopes)),
            library: Library::default(),
            no_local_methods,
            groups: of.groups,
        };
        let ignore_rules = ignore::IgnoreRules::new(strings(exclude)?, strings(unignore)?);
        let inputs = NamingInputs {
            root: &of.root,
            project_name: &of.project_name,
            rules: &ignore_rules,
            naming: &naming.naming,
            dot_suffix,
        };
        let sources = held_sources(sources);
        let interpreter = Running::new(decode);
        let prepared = py.detach(|| {
            let project = python_engine::resolve::Project {
                name: &of.project_name,
                layout: &of.layout,
                files: &js_ts_resolve::files::Files::new(&of.root),
            };
            let reads = python_engine::fold::Reads {
                project: &project,
                sources: &sources,
                rules: &walk_rules,
                interpreter: &interpreter,
            };
            self.engine.python_prepare(&claims, &inputs, &reads, None)
        });
        interpreter.raised()?;
        let prepared = prepared.map_err(value_error)?;
        let slots = prepared
            .files
            .iter()
            .filter(|read| sources.contains_key(&read.file.path))
            .map(python_slots)
            .collect();
        let read = PyPythonRead {
            of,
            sources: Arc::new(sources),
            held: Mutex::new(Some(prepared)),
        };
        Ok((read, slots))
    }

    /// The JS/TS files of a run's walk read before its pass 2, held for
    /// `js_ts_index` to fold (`read`). `claims` are the walk's, named by
    /// `naming` as there; `sources` the bytes the run read of the files it
    /// re-parses, by their path from the root, read in the disk's place now
    /// and by every later pass of the engine; the rest as there. Returns the
    /// handle and, of each file of `rows_paths` that was read, `(path, md5 of
    /// the bytes read, module qn, [(natural name, qualified name, name, label,
    /// typed, line, column)], locations, cut names)`: its definitions in the
    /// order pass 2 registers them, each named among its own file's alone,
    /// `typed` where pass 2 says its kind and `name` what it is found by
    /// besides its last part, its functions and methods where `js_ts_tables`
    /// places them, and the names an invalid byte cut short.
    /// The files' specifiers are asked of the disk here too, and the fold
    /// takes the answers. Raises `ValueError` where Python raises on a
    /// pattern. The interpreter lock is released meanwhile.
    #[allow(clippy::too_many_arguments)]
    #[pyo3(signature = (root, project_name, naming, claims, dot_suffix, exclude, unignore, rules, sources, rows_paths, parameters=false, fields=false, variants=false, constant_limit=None))]
    fn js_ts_read_ahead(
        &self,
        py: Python<'_>,
        root: PathBuf,
        project_name: String,
        naming: &PyModuleNaming,
        claims: Vec<(usize, String, String)>,
        dot_suffix: bool,
        exclude: Option<&Bound<'_, PyAny>>,
        unignore: Option<&Bound<'_, PyAny>>,
        rules: &Bound<'_, PyDict>,
        sources: HashMap<String, PyBackedBytes>,
        rows_paths: Vec<String>,
        parameters: bool,
        fields: bool,
        variants: bool,
        constant_limit: Option<usize>,
    ) -> PyResult<(PyJsTsRead, Vec<JsTsSlots>)> {
        let trees = rules_from(rules)?;
        let (interface, scopes) = interface_rules_of(rules)?;
        let groups = js_ts_facts::Groups {
            parameters,
            fields,
            variants,
            constants: constant_limit,
        };
        let walk_rules = WalkRules {
            trees: &trees,
            interface: Some((&interface, &scopes)),
            groups,
        };
        let ignore_rules = ignore::IgnoreRules::new(strings(exclude)?, strings(unignore)?);
        let inputs = NamingInputs {
            root: &root,
            project_name: &project_name,
            rules: &ignore_rules,
            naming: &naming.naming,
            dot_suffix,
        };
        let sources = held_sources(sources);
        let (prepared, resolver, slots) = py
            .detach(|| {
                let prepared =
                    self.engine
                        .js_ts_prepare(claims, &inputs, &walk_rules, &sources, None)?;
                // Asked here for what the disk says of each specifier now,
                // which the resolver keeps: a file made or deleted while the
                // run goes on is the next run's to see.
                let resolver = js_ts_resolve::Resolver::load(&root, &project_name);
                self.engine.js_ts_fold_targets(
                    &resolver,
                    &prepared.files,
                    &js_ts_resolve::Answered::new(),
                );
                let wanted: HashSet<String> = rows_paths.into_iter().collect();
                let slots = prepared
                    .files
                    .iter()
                    .filter(|file| wanted.contains(&file.path))
                    .map(js_ts_slots)
                    .collect();
                Ok((prepared, resolver, slots))
            })
            .map_err(value_error)?;
        let read = PyJsTsRead {
            root,
            project_name,
            groups,
            sources: Arc::new(sources),
            resolver: Arc::new(resolver),
            held: Mutex::new(Some(prepared)),
        };
        Ok((read, slots))
    }

    /// Stage 4 and the fold for the JS/TS files of a run
    /// (`engine::js_ts::fold`): `claims` are every file the run parses,
    /// `(walk index, path from the root, language)` in walk order, named as
    /// `module_plan` names them; each JS/TS one is read whole under `root`
    /// once on the pool, extracted under its module's name, and folded into
    /// the project's registry in walk order around `held`, the names other
    /// languages hold under a JS/TS module's name, each `(name, natural,
    /// line, column, origin, label)`. The files' specifiers are resolved by
    /// the project's module resolution (`engine::js_ts::resolve`), its
    /// manifests and tsconfigs read now, or with `read` when the files were.
    /// `others` is handed the simple names
    /// the files' bases are searched by and answers with the definitions of
    /// other languages each finds, `(name, label, walk index of its file,
    /// [simple names])`.
    ///
    /// With `rows_paths`, the files a run re-parsed (from the root), each
    /// of those the fold read also gets its definitions' rows
    /// (`engine::js_ts::rows`), with `elements` the run's structure map,
    /// `(folder from the root, package qn or None)`, `.` for the root, and
    /// `case_table` as `Engine.structure` takes it; with `parameters`,
    /// `fields` and `variants`, the capture groups the run writes, the rows
    /// hold each definition's members of those groups, and with
    /// `constant_limit`, the longest value kept in characters, each module's
    /// constants (`engine::js_ts::facts`). With `index`, the simple names, the
    /// parents and the index text come back too, which the comparisons with
    /// Python's run read and no run does.
    ///
    /// Returns `(modules, files, definitions, simple names, parents, index
    /// text, unreadable, rows)`: each module named, `(qn, path, language)`;
    /// each JS/TS file folded, in walk order, as `(module, file as
    /// js_ts_read gives it, [(extends, implements)], [(name, binding,
    /// kind)], [Symbol constant], folded overload starts or None, read
    /// again, [(constructor, base, its place among the parents or None,
    /// site)] of its prototype links, registrations, language)`; each registration, in order, `(qn, natural, label, name,
    /// line, column, its entry's label)`, None for a name another language
    /// holds; each simple name with the JS/TS definitions it finds; each
    /// class's parents; the project index hand-off's JS/TS sections as
    /// text, the resolution's `js_package` and `js_tsconfig` lines among
    /// them; the JS/TS files that could not be
    /// read; with `rows_paths`, each such file's rows as `(path, nodes,
    /// updates, relationships, pending)`, the nodes and updates as
    /// `go_definition_props` hands rows and the relationships as
    /// `go_definition_rows` does, else None; and each manifest and tsconfig
    /// resolution read, `(path from the root, md5 of the bytes read or
    /// None)`. `pending` is what the file's pass 2 queues for after stage
    /// 6, `(language, module qn, type facts, parameter types, field types,
    /// imports)`, the facts and types as `go_definition_facts` hands them
    /// and each import as `(target, site or None)`, a site `((line, col,
    /// end_line, end_col), alias or None, imported name or None)`. With
    /// `calls`, a `JsTsLinked` follows, holding
    /// what the call pass reads (`js_ts_local_types`). `compiler` is what the
    /// TypeScript compiler answered, which stands before what the fold finds:
    /// each import, `(path from the root, specifier, require, module or
    /// external name, whether a package)`, and each base, `(path, line, byte
    /// column, [definition])`, no definition for one outside the project. With
    /// `read`, a `JsTsRead` of the same root and member groups
    /// (`ValueError` for another), the files it read are folded as it read
    /// them, and any file read here is read from the bytes it holds first.
    /// Raises `ValueError` where Python raises on a pattern. The interpreter
    /// lock is released but for the call of `others`.
    #[allow(clippy::too_many_arguments)]
    #[pyo3(signature = (root, project_name, naming, claims, dot_suffix, exclude, unignore, held, rules, others, rows_paths=None, elements=None, case_table=None, parameters=false, fields=false, variants=false, index=false, calls=false, compiler=None, constant_limit=None, read=None))]
    fn js_ts_index<'py>(
        &self,
        py: Python<'py>,
        root: PathBuf,
        project_name: String,
        naming: &PyModuleNaming,
        claims: Vec<(usize, String, String)>,
        dot_suffix: bool,
        exclude: Option<&Bound<'py, PyAny>>,
        unignore: Option<&Bound<'py, PyAny>>,
        held: Vec<JsTsHeldName>,
        rules: &Bound<'py, PyDict>,
        others: &Bound<'py, PyAny>,
        rows_paths: Option<Vec<String>>,
        elements: Option<Vec<(String, Option<String>)>>,
        case_table: Option<Vec<(char, String)>>,
        parameters: bool,
        fields: bool,
        variants: bool,
        index: bool,
        calls: bool,
        compiler: Option<JsTsCompilerLinks>,
        constant_limit: Option<usize>,
        read: Option<&PyJsTsRead>,
    ) -> PyResult<Bound<'py, PyTuple>> {
        let (answered, compiler_bases) = compiler_links(compiler.unwrap_or_default());
        let trees = rules_from(rules)?;
        let (interface, scopes) = interface_rules_of(rules)?;
        let groups = js_ts_facts::Groups {
            parameters,
            fields,
            variants,
            constants: constant_limit,
        };
        // What the files read ahead were read for: the rows of a group they
        // were not would be missing from them.
        if read.is_some_and(|read| !read.covers(&root, &project_name, &groups)) {
            return Err(PyValueError::new_err(JS_TS_READ_NOT_COVERED));
        }
        let sources = read.map(|read| read.sources.clone()).unwrap_or_default();
        let ahead = read.and_then(PyJsTsRead::taken);
        let resolver = read.map(|read| read.resolver.clone());
        let walk_rules = WalkRules {
            trees: &trees,
            interface: Some((&interface, &scopes)),
            groups,
        };
        let ignore_rules = ignore::IgnoreRules::new(strings(exclude)?, strings(unignore)?);
        let inputs = NamingInputs {
            root: &root,
            project_name: &project_name,
            rules: &ignore_rules,
            naming: &naming.naming,
            dot_suffix,
        };
        let (prepared, resolver, resolved) = py
            .detach(|| {
                let prepared =
                    self.engine
                        .js_ts_prepare(claims, &inputs, &walk_rules, &sources, ahead)?;
                let resolver = resolver.unwrap_or_else(|| {
                    Arc::new(js_ts_resolve::Resolver::load(&root, &project_name))
                });
                let resolved =
                    self.engine
                        .js_ts_fold_targets(&resolver, &prepared.files, &answered);
                Ok((prepared, resolver, resolved))
            })
            .map_err(value_error)?;
        let searched: Vec<String> = js_ts_fold::searched_names(&prepared.files)
            .into_iter()
            .collect();
        let found: Vec<(String, String, usize, Vec<String>)> =
            others.call1((searched,))?.extract()?;
        let others = base_search::Others::new(
            found
                .into_iter()
                .map(
                    |(qualified_name, label, walk_index, names)| base_search::Other {
                        qualified_name,
                        label,
                        walk_index,
                        names,
                    },
                )
                .collect(),
        );
        let held_labels: HashMap<String, String> = held
            .iter()
            .filter_map(|(qualified_name, .., label)| {
                Some((qualified_name.clone(), label.clone()?))
            })
            .collect();
        let held = held
            .into_iter()
            .map(|(qualified_name, natural, line, column, origin, label)| {
                let label = label.as_deref().and_then(registry_label);
                (
                    Held {
                        qualified_name,
                        natural,
                        line,
                        column,
                        origin,
                    },
                    label,
                )
            })
            .collect();
        let unreadable = prepared.unreadable;
        let case = case_table.map(structure::CaseTable::new);
        let elements = elements.unwrap_or_default();
        let with_index = index;
        let (index, files, text, rows, private) = py.detach(|| {
            let fold_inputs = js_ts_fold::Inputs {
                root: &root,
                sources: &sources,
                targets: &resolved.targets,
                held,
                others: &others,
                missing: &resolved.missing,
                naming: &inputs,
                rules: &walk_rules,
                compiler: &compiler_bases,
            };
            let (index, files, private) =
                js_ts_fold::fold(prepared.index, prepared.files, &fold_inputs);
            let text =
                with_index.then(|| js_ts_index_lines::resolved_text(&index, &files, &resolver));
            let rows = rows_paths.map(|paths| {
                let inputs = js_ts_rows::RowInputs {
                    root: &root,
                    project_name: &project_name,
                    elements: &elements,
                    held: &held_labels,
                    case: case.as_ref(),
                };
                js_ts_rows::rows(&index, &files, &inputs, &paths.into_iter().collect())
            });
            (index, files, text, rows, private)
        });
        let modules = calls.then(|| ModuleTables::of(&files));
        let parts = js_ts_index_tuple(py, &index, files, text, unreadable, rows, resolver.reads())?;
        let Some(modules) = modules else {
            return Ok(parts);
        };
        let linked = PyJsTsLinked {
            linked: js_ts_view::Linked {
                root,
                sources,
                project_name,
                index,
                modules,
                private,
                missing: resolved.missing,
            },
        };
        parts
            .add((Bound::new(py, linked)?,))?
            .cast_into::<PyTuple>()
            .map_err(PyErr::from)
    }

    /// The types of the variables of Python callers, as Python's call pass
    /// reads them (`engine::py::types`): each `(module, [(start byte, end
    /// byte, node kind, the class whose method it is)])` of `callers`
    /// answered, in order, with each caller's `{variable: type}`, or None for
    /// one its module's file does not hold. The interpreter lock is released
    /// meanwhile.
    fn python_local_types(
        &self,
        py: Python<'_>,
        linked: &PyPythonLinked,
        callers: Vec<(String, Vec<python_engine::types::Caller>)>,
    ) -> PyResult<Vec<Vec<Option<python_engine::types::Types>>>> {
        let interpreter = Running::new(linked.decode.clone_ref(py));
        let linked = &linked.linked;
        let found = py.detach(|| {
            let library = Library::read(&linked.library);
            let view = python_engine::types::view::View::new(linked, &library, &interpreter);
            self.engine.python_local_types(&view, &callers)
        });
        interpreter.raised()?;
        Ok(found)
    }

    /// What names mean where they stand in Python modules
    /// (`engine::py::visible`): for each `(module, name, the definition it is
    /// in, byte, whether that binds it)` of `asked`, in order, `(kind, target)` as
    /// `_py_scope_visible_import` has it, the definitions it may be where that
    /// is not one import for sure, what an import binds it to there, the class
    /// it names there, and whether a call of it means different things in
    /// different places. And for each of `imported`, a name some import has,
    /// the definition it leads to. The interpreter lock is released meanwhile.
    fn python_imports(
        &self,
        py: Python<'_>,
        linked: &PyPythonLinked,
        asked: Vec<PythonNameTuple>,
        imported: Vec<String>,
    ) -> PyResult<(Vec<PythonMeaningTuple>, Vec<Option<String>>)> {
        let interpreter = Running::new(linked.decode.clone_ref(py));
        let linked = &linked.linked;
        let asked: Vec<python_engine::visible::Asked> = asked
            .into_iter()
            .map(
                |(module_qn, name, caller, point, is_local)| python_engine::visible::Asked {
                    module_qn,
                    name,
                    caller,
                    point,
                    is_local,
                },
            )
            .collect();
        let found = py.detach(|| {
            let library = Library::read(&linked.library);
            let view = python_engine::types::view::View::new(linked, &library, &interpreter);
            let imports = python_engine::visible::Imports::new(&view);
            let meanings = self.engine.python_imports(&imports, &asked);
            let meanings = meanings.into_iter().map(python_meaning).collect();
            (
                meanings,
                self.engine.python_direct_targets(&imports, &imported),
            )
        });
        interpreter.raised()?;
        Ok(found)
    }

    /// What the names of the calls in Python modules lead to
    /// (`engine::py::calls`): each `(module, [(the caller, the class it is
    /// in, its node as (start byte, end byte, kind), its variables' types,
    /// [(name, byte, whether it makes an instance, what it is made on,
    /// whether only what its receiver is bound to counts)])])` of `asked`
    /// answered, in order: None for a caller its module's file does not hold,
    /// else for each call the definition's `(label, qualified name)` or None,
    /// how sure that is, and for the nearest of several definitions of the
    /// name which it was and of how many. `foreign_bases`: the classes that
    /// each class of another language extends. The interpreter lock is
    /// released meanwhile.
    fn python_callees(
        &self,
        py: Python<'_>,
        linked: &PyPythonLinked,
        foreign_bases: python_engine::calls::ForeignBases,
        asked: Vec<(String, Vec<PythonCallerTuple>)>,
    ) -> PyResult<Vec<Vec<Option<Vec<PythonCalleeTuple>>>>> {
        let interpreter = Running::new(linked.decode.clone_ref(py));
        let asked = python_callers(asked, python_call);
        let found = py.detach(|| {
            let linked = &linked.linked;
            let library = Library::read(&linked.library);
            let view = python_engine::types::view::View::new(linked, &library, &interpreter);
            let found = self.engine.python_callees(&view, &foreign_bases, &asked);
            python_answers(found, python_callee)
        });
        interpreter.raised()?;
        Ok(found)
    }

    /// Which definitions the calls in Python modules can reach
    /// (`engine::py::calls::reached`): asked as in `python_callees`, but each
    /// call by its `(start byte, end byte, what a type checker says of it)`,
    /// the last a definition's qualified name, an empty one for a call that
    /// leaves the project, and None where it says nothing. Answered for each
    /// call with the name it is read as, its definitions as above, the class
    /// of its receiver by each view of the variables that has no definition of
    /// the member, with whether there may be more, and the function whose
    /// result is called, with whether that is sure; None for a call the file
    /// does not hold, or that calls no name.
    fn python_reached(
        &self,
        py: Python<'_>,
        linked: &PyPythonLinked,
        foreign_bases: python_engine::calls::ForeignBases,
        asked: Vec<(String, Vec<PythonCallerTuple<PythonPlacedTuple>>)>,
    ) -> PyResult<Vec<Vec<Option<Vec<Option<PythonReachTuple>>>>>> {
        let interpreter = Running::new(linked.decode.clone_ref(py));
        let asked = python_callers(asked, python_placed);
        let found = py.detach(|| {
            let linked = &linked.linked;
            let library = Library::read(&linked.library);
            let view = python_engine::types::view::View::new(linked, &library, &interpreter);
            let found = self.engine.python_reached(&view, &foreign_bases, &asked);
            python_answers(found, |reach| reach.map(python_reach))
        });
        interpreter.raised()?;
        Ok(found)
    }

    /// The edges that each caller writes, those of its properties and
    /// operators, of the functions it hands on, of its calls and of its `with`
    /// statements, asked and answered as `python_reached` is: the edge's type,
    /// the label and the name of what it leads to, and its properties.
    fn python_edges<'py>(
        &self,
        py: Python<'py>,
        linked: &PyPythonLinked,
        foreign_bases: python_engine::calls::ForeignBases,
        asked: Vec<(String, Vec<PythonCallerTuple<PythonPlacedTuple>>)>,
    ) -> PyResult<Vec<Vec<Option<Vec<PythonEdgeTuple<'py>>>>>> {
        let interpreter = Running::new(linked.decode.clone_ref(py));
        let asked = python_callers(asked, python_placed);
        let found = py.detach(|| {
            let linked = &linked.linked;
            let library = Library::read(&linked.library);
            let view = python_engine::types::view::View::new(linked, &library, &interpreter);
            self.engine.python_edges(&view, &foreign_bases, &asked)
        });
        interpreter.raised()?;
        let written = |edges: Vec<python_engine::calls::Edge>| {
            let edges = edges.into_iter().map(|edge| python_edge(py, edge));
            edges.collect::<PyResult<Vec<_>>>()
        };
        found
            .into_iter()
            .map(|callers| {
                let callers = callers
                    .into_iter()
                    .map(|edges| edges.map(written).transpose());
                callers.collect::<PyResult<Vec<_>>>()
            })
            .collect()
    }

    /// What the call pass writes of whole Python files
    /// (`engine::py::calls::file`): for each `(module, [(start byte, end byte,
    /// what a type checker says)])` of `asked`, the callers of its file in the
    /// pass's order, each with its label, its qualified name and its edges as
    /// above. None for a module that cannot be read any more. The interpreter
    /// lock is released meanwhile.
    fn python_files<'py>(
        &self,
        py: Python<'py>,
        linked: &PyPythonLinked,
        foreign_bases: python_engine::calls::ForeignBases,
        asked: Vec<(String, Vec<(usize, usize, String)>)>,
    ) -> PyResult<Vec<Option<Vec<PythonWrittenTuple<'py>>>>> {
        let interpreter = Running::new(linked.decode.clone_ref(py));
        let asked: Vec<(String, python_engine::calls::FileAnswers)> = asked
            .into_iter()
            .map(|(module_qn, told)| {
                let told = told.into_iter();
                let told = told.map(|(start, end, name)| ((start, end), python_told(name)));
                (module_qn, told.collect())
            })
            .collect();
        let found = py.detach(|| {
            let linked = &linked.linked;
            let library = Library::read(&linked.library);
            let view = python_engine::types::view::View::new(linked, &library, &interpreter);
            self.engine.python_files(&view, &foreign_bases, &asked)
        });
        interpreter.raised()?;
        let written = |written: python_engine::calls::Written| {
            let edges = written.edges.into_iter().map(|edge| python_edge(py, edge));
            let edges = edges.collect::<PyResult<Vec<_>>>()?;
            Ok((written.label, written.qualified_name, edges))
        };
        let files = found.into_iter().map(|callers| {
            let callers = callers.map(|callers| callers.into_iter().map(written).collect());
            callers.transpose()
        });
        files.collect()
    }

    /// The types of the variables of JS/TS callers, as Python's call pass
    /// reads them (`engine::js_ts::calls`): each `(module, [(start byte, end
    /// byte, node kind)])` of `callers` answered, in order, with each
    /// caller's `({variable: type}, [(start byte, end byte, variable,
    /// type)])`, or None for one its module's file does not hold.
    /// `expression_types` is the TypeScript compiler's class of each
    /// expression by `(path from the root, line, byte column)`. The
    /// interpreter lock is released meanwhile.
    fn js_ts_local_types(
        &self,
        py: Python<'_>,
        linked: &PyJsTsLinked,
        expression_types: HashMap<Place, String>,
        callers: Vec<(String, Vec<CallerNode>)>,
    ) -> Vec<Vec<Option<JsTsLocalTypes>>> {
        let facts = js_ts_view::Facts::of_expressions(expression_types);
        py.detach(|| {
            self.engine
                .js_ts_local_types(&linked.linked, &facts, &callers)
                .into_iter()
                .map(|found| {
                    let crossing = |found: CallerTypes| (found.types, found.spans);
                    found.into_iter().map(|one| one.map(crossing)).collect()
                })
                .collect()
        })
    }

    /// The getters and setters JS/TS callers run, as Python's call pass
    /// references them (`engine::js_ts::calls::accessors`): each `(module,
    /// [(start byte, end byte, node kind, qualified name, class or None,
    /// read the node itself, typed)])` of `callers` answered, in order, with
    /// each caller's `[(start byte, end byte, label, qualified name, is one of
    /// several)]`, or None as in `js_ts_local_types`. `typed`: the types that
    /// answers count for the caller too.
    fn js_ts_accessor_uses(
        &self,
        py: Python<'_>,
        linked: &PyJsTsLinked,
        expression_types: HashMap<Place, String>,
        callers: Vec<(String, Vec<RawAccessorCaller>)>,
    ) -> Vec<Vec<Option<Vec<JsTsAccessorUse>>>> {
        let facts = js_ts_view::Facts::of_expressions(expression_types);
        let callers: Vec<(String, Vec<AccessorCaller>)> = callers
            .into_iter()
            .map(|(module_qn, callers)| {
                (
                    module_qn,
                    callers.into_iter().map(accessor_caller).collect(),
                )
            })
            .collect();
        py.detach(|| {
            self.engine
                .js_ts_accessor_uses(&linked.linked, &facts, &callers)
                .into_iter()
                .map(|found| {
                    let crossing = |found: Vec<AccessorUse>| {
                        found
                            .into_iter()
                            .map(|one| {
                                (
                                    one.start,
                                    one.end,
                                    one.label.name(),
                                    one.target,
                                    one.is_overload,
                                )
                            })
                            .collect()
                    };
                    found.into_iter().map(|one| one.map(crossing)).collect()
                })
                .collect()
        })
    }

    /// What the names of JS/TS calls resolve to, as Python's resolver
    /// answers them (`engine::js_ts::calls::resolver`): each `(module,
    /// [name])` of `asked` answered, in order, a name with what is known
    /// where it is called (`RawNameQuery`), and answered with its
    /// `((label, qualified name) or None, verdict, the winner of several with
    /// their number or None, the definition a binding named or None)`, or
    /// None for one whose lookup gave up or as in `js_ts_local_types`.
    fn js_ts_resolved_names(
        &self,
        py: Python<'_>,
        linked: &PyJsTsLinked,
        expression_types: HashMap<Place, String>,
        asked: Vec<(String, Vec<RawNameQuery>)>,
    ) -> Vec<Vec<Option<JsTsResolvedName>>> {
        let facts = js_ts_view::Facts::of_expressions(expression_types);
        let asked: Vec<(String, Vec<NameQuery>)> = asked
            .into_iter()
            .map(|(module_qn, names)| (module_qn, names.into_iter().map(name_query).collect()))
            .collect();
        py.detach(|| {
            self.engine
                .js_ts_resolved_names(&linked.linked, &facts, &asked)
                .into_iter()
                .map(|found| {
                    found
                        .into_iter()
                        .map(|one| one.map(resolved_name))
                        .collect()
                })
                .collect()
        })
    }

    /// What JS/TS callers call, as Python's call pass resolves it
    /// (`engine::js_ts::calls::judge`): each `(module, [caller])` of `asked`
    /// answered, in order, a caller with the calls it writes
    /// (`RawCallsQuery`), and answered with each call's `(the name it is
    /// written by or None, (label, qualified name) or None, verdict, the
    /// winner of several with their number or None, the definition a binding
    /// named or None)`, None for a call whose lookup gave up, or as in
    /// `js_ts_local_types`.
    fn js_ts_callees(
        &self,
        py: Python<'_>,
        linked: &PyJsTsLinked,
        expression_types: HashMap<Place, String>,
        asked: Vec<(String, Vec<RawCallsQuery>)>,
    ) -> Vec<Vec<Option<Vec<Option<JsTsCallee>>>>> {
        let facts = js_ts_view::Facts::of_expressions(expression_types);
        let asked: Vec<(String, Vec<CallsQuery>)> = asked
            .into_iter()
            .map(|(module_qn, callers)| (module_qn, callers.into_iter().map(calls_query).collect()))
            .collect();
        py.detach(|| {
            let crossing = |found: Vec<Option<Callee>>| -> Vec<Option<JsTsCallee>> {
                found.into_iter().map(|one| one.map(js_ts_callee)).collect()
            };
            self.engine
                .js_ts_callees(&linked.linked, &facts, &asked)
                .into_iter()
                .map(|callers| {
                    callers
                        .into_iter()
                        .map(|found| found.map(crossing))
                        .collect()
                })
                .collect()
        })
    }

    /// The edges the calls of the callers asked for write from them, as
    /// `js_ts_callees` is asked, in the order they are written: each call's
    /// `([(type, label, qualified name, {property: value})], [name])`, the
    /// names those a file may define later. `compiler` is what the
    /// TypeScript compiler says: the class of each expression as
    /// `js_ts_local_types` has it, the `(label, qualified name)` each call
    /// reaches or None for one outside the project, and those the member it
    /// reads holds, by `(path from the root, line, byte column, name)`.
    fn js_ts_call_edges<'py>(
        &self,
        py: Python<'py>,
        linked: &PyJsTsLinked,
        compiler: RawCompilerCalls,
        asked: Vec<(String, Vec<RawCallsQuery>)>,
    ) -> PyResult<Vec<Vec<Option<JsTsWritten<'py>>>>> {
        let facts = compiler_facts(compiler);
        let asked: Vec<(String, Vec<CallsQuery>)> = asked
            .into_iter()
            .map(|(module_qn, callers)| (module_qn, callers.into_iter().map(calls_query).collect()))
            .collect();
        let found = py.detach(|| self.engine.js_ts_call_edges(&linked.linked, &facts, &asked));
        let crossing = |calls: Option<Written>| {
            calls
                .map(|calls| {
                    calls
                        .into_iter()
                        .map(|call| call.map(|call| js_ts_call_edges(py, call)).transpose())
                        .collect()
                })
                .transpose()
        };
        found
            .into_iter()
            .map(|callers| callers.into_iter().map(crossing).collect())
            .collect()
    }

    /// What each JS/TS file of `modules` writes of its calls and of what it
    /// refers to (`engine::js_ts::calls::walk`), as `js_ts_call_edges` is
    /// told what the compiler says: `([(start label, start name, type, end
    /// label, end name, [(property, value)])], [name])`, in the order Python
    /// writes them, the names those a file may define later. A module that
    /// is no JS/TS file of the run writes nothing. With them come the rows
    /// that take every file, to the functions one hands to another
    /// (`engine::callable_flow`). `strings` is what `go_calls` takes: the
    /// project's dispatchers, and the functions their strings can name.
    /// `before` is what the last call left of the files `modules` leaves
    /// out, and the last item returned what this one leaves. With `io`, each
    /// file's rows and names are followed by its callers as the I/O group's
    /// walks read them (`engine::js_ts::calls::io`), `[(node kind, start
    /// byte, end byte, name, label, [((start byte, end byte) of a call,
    /// (label, name) or None)])]`; and always by the md5 of the bytes read,
    /// None for a file that could not be.
    #[pyo3(signature = (linked, compiler, modules, strings=None, before=None, io=false))]
    #[allow(clippy::too_many_arguments)]
    fn js_ts_file_edges<'py>(
        &self,
        py: Python<'py>,
        linked: &PyJsTsLinked,
        compiler: RawCompilerCalls,
        modules: Vec<String>,
        strings: Option<RawStringCalls>,
        before: Option<&PyJsTsFlows>,
        io: bool,
    ) -> PyResult<JsTsRunEdges<'py>> {
        let facts = js_ts_view::Facts {
            strings: strings.map(string_calls_of).unwrap_or_default(),
            ..compiler_facts(compiler)
        };
        let nothing = Flows::default();
        let before = before.map_or(&nothing, |held| &held.flows);
        let (files, followed, flows) = py.detach(|| {
            self.engine
                .js_ts_file_edges(&linked.linked, &facts, &modules, before, io)
        });
        let rows_of = |rows: &[calls::Row]| -> PyResult<Vec<CallRow<'py>>> {
            rows.iter().map(|row| call_row(py, row)).collect()
        };
        let files = files
            .into_iter()
            .map(|file| {
                let callers = file.io.iter().map(|caller| js_ts_io_caller(py, caller));
                Ok((
                    rows_of(&file.rows)?,
                    file.unresolved,
                    callers.collect::<PyResult<_>>()?,
                    file.digest,
                ))
            })
            .collect::<PyResult<Vec<_>>>()?;
        Ok((files, rows_of(&followed)?, PyJsTsFlows { flows }))
    }

    /// Module resolution on the engine (`engine::js_ts::resolve`), the
    /// manifests and tsconfigs under `root` read now: each `(importer's path
    /// from the root, specifier, require)` of `requests` answered, in order,
    /// with `(module or external name, is a package, names no file, names a
    /// folder holding only an index)`; then the project index hand-off's
    /// `js_package` and `js_tsconfig` lines, sorted; then each file read,
    /// `(path from the root, md5 of the bytes read or None)`. The
    /// interpreter lock is released meanwhile.
    fn js_ts_resolve(
        &self,
        py: Python<'_>,
        root: PathBuf,
        project_name: String,
        requests: Vec<(String, String, bool)>,
    ) -> JsTsResolution {
        py.detach(|| {
            let resolver = js_ts_resolve::Resolver::load(&root, &project_name);
            let answers = self
                .engine
                .map_ordered(&requests, |(importer, specifier, require)| {
                    let found = resolver.resolve(importer, specifier, *require);
                    (
                        found.target.module_qn,
                        found.target.is_package,
                        found.target.unresolved,
                        found.missing.unwrap_or(false),
                    )
                });
            let mut lines = js_ts_index_lines::resolution_lines(&resolver);
            lines.sort();
            (answers, lines, resolver.reads())
        })
    }

    /// What the tsconfig, jsconfig and Vite configs under `root` say of
    /// resolution (`engine::js_ts::resolve::tsconfig::read`), following
    /// `budget` `extends` entries at most: each config's rules in the order
    /// found, `(path, folder, aliases, governs its folder, baseUrl,
    /// customConditions)`, then the digests of the files the chains name and
    /// of the configs read, those that could not be read, whether part of a
    /// chain is unknown, and what to warn of, `(what, path, digest)`. The
    /// interpreter lock is released meanwhile.
    #[staticmethod]
    fn js_ts_configs(py: Python<'_>, root: PathBuf, budget: usize) -> JsTsConfigs {
        py.detach(|| {
            let files = js_ts_resolve::files::Files::new(&root);
            let (rules, learnt) = js_ts_resolve::tsconfig::read(&files, budget);
            let rules = rules
                .into_iter()
                .map(|config| {
                    (
                        config.path,
                        config.directory,
                        config
                            .aliases
                            .into_iter()
                            .map(|alias| {
                                (
                                    HeldText(alias.prefix),
                                    HeldText(alias.target),
                                    alias.wildcard,
                                )
                            })
                            .collect(),
                        config.governs,
                        config.base_url.map(HeldText),
                        config.custom_conditions.into_iter().map(HeldText).collect(),
                    )
                })
                .collect();
            let warnings = learnt
                .warnings
                .into_iter()
                .map(|(kind, path, digest)| (kind.name(), path, digest))
                .collect();
            (
                rules,
                learnt.extended,
                learnt.observed,
                learnt.unread.into_iter().collect(),
                learnt.cut,
                warnings,
            )
        })
    }

    /// Every config TypeScript reads for `configs`: they themselves, the
    /// projects they reference, and what the `extends` chains of both name, a
    /// file there or not (`engine::js_ts::resolve::tsconfig::inputs`).
    #[staticmethod]
    fn js_ts_config_inputs(
        py: Python<'_>,
        root: PathBuf,
        budget: usize,
        configs: Vec<PathBuf>,
    ) -> Vec<PathBuf> {
        py.detach(|| {
            let files = js_ts_resolve::files::Files::new(&root);
            js_ts_resolve::tsconfig::inputs(&files, budget, configs)
                .into_iter()
                .collect()
        })
    }

    /// A component's source as the TSX grammar reads it, `suffix` one of
    /// `cs.COMPONENT_EXTENSIONS` (`engine::js_ts::component`), for a test to
    /// hold to Python's `component_source`.
    #[staticmethod]
    fn js_ts_component_source<'py>(
        py: Python<'py>,
        source: &[u8],
        suffix: &str,
    ) -> Bound<'py, PyBytes> {
        PyBytes::new(py, &js_ts_component::component_source(source, suffix))
    }

    /// The routine a dispatcher's argument, written `written`, names
    /// (`engine::string_calls`), for a test to hold to Python's
    /// `literal_target`.
    #[staticmethod]
    fn string_call_target(written: &str) -> Option<String> {
        string_calls::literal_target(written)
    }

    /// Python's constants module resolution holds a copy of, each `(name in
    /// codebase_rag/constants, its values)`, a set's sorted
    /// (`engine::js_ts::resolve::names`).
    #[classattr]
    #[pyo3(name = "JS_TS_RESOLUTION_NAMES")]
    fn js_ts_resolution_names() -> Vec<(&'static str, Vec<&'static str>)> {
        js_ts_resolve::names()
    }

    /// The graph's names the JS/TS members and pending facts carry beyond
    /// Go's, each as `(name in codebase_rag/constants, value)`
    /// (`engine::js_ts::facts::NAMES`); the node kinds an annotation's
    /// masking names that no JS/TS tree holds (`OTHER_LANGUAGES_KINDS`); and
    /// how a quoted enum member's escapes read: the letters that name a
    /// code point in hex, each letter's character, and what a line
    /// continuation's backslash precedes.
    #[classattr]
    #[pyo3(name = "JS_TS_DEFINITION_FACT_NAMES")]
    fn js_ts_definition_fact_names() -> JsTsFactNames {
        (
            js_ts_facts::NAMES.to_vec(),
            js_ts_facts::OTHER_LANGUAGES_KINDS.to_vec(),
            js_ts_facts::HEX_ESCAPE_PREFIXES.to_vec(),
            js_ts_facts::CHAR_ESCAPES.to_vec(),
            js_ts_facts::LINE_CONTINUATIONS.to_vec(),
        )
    }

    /// The graph's names the definitions' relationship rows carry, each as
    /// `(name in codebase_rag/constants, value)` (`engine::go::rows::NAMES`).
    #[classattr]
    #[pyo3(name = "GO_DEFINITION_ROW_NAMES")]
    fn go_definition_row_names() -> Vec<(&'static str, &'static str)> {
        go_rows::NAMES.to_vec()
    }

    /// The graph's names the parameters' and fields' rows and the pending
    /// facts carry, each as `(name in codebase_rag/constants, value)`
    /// (`engine::go::facts::NAMES`), and the node kinds of other languages'
    /// annotations that no Go tree holds (`OTHER_LANGUAGES_KINDS`).
    #[classattr]
    #[pyo3(name = "GO_DEFINITION_FACT_NAMES")]
    fn go_definition_fact_names() -> (Vec<(&'static str, &'static str)>, Vec<&'static str>) {
        (
            go_facts::NAMES.to_vec(),
            go_facts::OTHER_LANGUAGES_KINDS.to_vec(),
        )
    }

    /// The limits the call pass shares with Python's, each as `(name in
    /// codebase_rag/constants, value)` (`engine::go::calls::LIMITS`).
    #[classattr]
    #[pyo3(name = "GO_CALL_LIMITS")]
    fn go_call_limits() -> Vec<(&'static str, usize)> {
        calls::LIMITS.to_vec()
    }

    /// Go's predeclared types, its predeclared aliases with the types they
    /// stand for, and its predeclared interfaces with their methods'
    /// `(name, params, results)`, as the link holds them
    /// (`engine::go::interfaces`).
    #[classattr]
    #[pyo3(name = "GO_PREDECLARED")]
    #[allow(clippy::type_complexity)]
    fn go_predeclared() -> (
        Vec<&'static str>,
        Vec<(&'static str, &'static str)>,
        Vec<(&'static str, Vec<interfaces::BuiltinMethod>)>,
    ) {
        (
            interfaces::PREDECLARED_TYPES.to_vec(),
            interfaces::PREDECLARED_ALIASES.to_vec(),
            interfaces::BUILTIN_INTERFACES
                .iter()
                .map(|(name, methods)| (*name, methods.to_vec()))
                .collect(),
        )
    }

    /// Each Go file of `paths` read and parsed on the pool, one parser per
    /// worker, with the Go grammar compiled in: its tree as
    /// `Grammar.describe` reports one, or None for a file that cannot be
    /// read. The interpreter lock is released meanwhile.
    fn go_parse(&self, py: Python<'_>, paths: Vec<PathBuf>) -> Vec<Option<Vec<Described>>> {
        py.detach(|| {
            self.engine.go_parse_map(&paths, |file| {
                file.map(|file| describe(file.tree.root_node()))
            })
        })
    }

    /// `GoBuilds(root).constraint(rel_path)` for each of `rel_paths`, in
    /// order (see the module's doc for its form). The interpreter lock is
    /// released while the files are read.
    fn go_build_constraints<'py>(
        &self,
        py: Python<'py>,
        root: PathBuf,
        rel_paths: Vec<String>,
    ) -> PyResult<Vec<Bound<'py, PyTuple>>> {
        let found = py.detach(|| self.engine.go_build_constraints(&root, &rel_paths));
        found
            .iter()
            .map(|constraint| constraint_tuple(py, constraint))
            .collect()
    }

    /// For each group of paths from `root`, whether one build compiles every
    /// file in it: True where `GoBuilds(root).together(group)`, False where
    /// `apart(group)`, None where neither, in order. What
    /// `editing/rename.py` asks of two declarations of one name. The
    /// interpreter lock is released meanwhile.
    fn go_build_decisions(
        &self,
        py: Python<'_>,
        root: PathBuf,
        groups: Vec<Vec<String>>,
    ) -> Vec<Option<bool>> {
        py.detach(|| self.engine.go_build_decisions(&root, &groups))
    }

    /// The Go files of `paths` (from `root`, in walk order) read and
    /// extracted on the pool, for `go_index` to fold at stage 6 (`read`):
    /// with `rules`, as `go_index` takes them, each file of `rows_paths`
    /// (every one when it is None) read for its rows too, and with
    /// `members`, `(parameters, fields)`, for its callables' parameters and
    /// its structs' fields. What each file registers
    /// is known from the read meanwhile (`GoRead.go_definitions`). The
    /// interpreter lock is released meanwhile.
    #[pyo3(signature = (root, paths, rules = None, rows_paths = None, members = (false, false), constant_limit = None))]
    fn go_read(
        &self,
        py: Python<'_>,
        root: PathBuf,
        paths: Vec<String>,
        rules: Option<&Bound<'_, PyDict>>,
        rows_paths: Option<Vec<String>>,
        members: (bool, bool),
        constant_limit: Option<usize>,
    ) -> PyResult<PyGoRead> {
        let tree_rules = rules.map(rules_from).transpose()?;
        let (parameters, fields) = members;
        let groups = Groups {
            parameters,
            fields,
            constant_limit,
        };
        let only: Option<BTreeSet<String>> = rows_paths.map(|paths| paths.into_iter().collect());
        let read = py.detach(|| {
            self.engine
                .go_read(&root, &paths, tree_rules.as_ref(), only.as_ref(), groups)
        });
        Ok(PyGoRead { read })
    }

    /// The project's index with Go's part filled, for the files a run
    /// parses (`claims`, each `(walk_index, path from the root, language)`,
    /// as `module_plan` takes them), Go's imports mapped through
    /// `module_paths` (`(module path, dotted folder, folder)`, as the module
    /// discovery found them). Go's part crosses as `GoIndexParts`' fields
    /// (`codebase_rag/go_engine.py`): the Go modules, the registrations in
    /// order, each class's parents, each Go module's imports, the package
    /// clauses, the method signatures, the first results, each Go file's
    /// build constraint and each interface's declaration `(qn, embeds,
    /// package, file)`, and the Go files it could not read; then the
    /// `GoIndex` that holds the index for `go_link`. `held` are the names other languages' definitions hold,
    /// each `(qualified name, natural name, line, column, file)` as
    /// `merge::Held` reads them. With `rules`, the tree walks' rules as
    /// `native_trees.rules()` gives them, each Go file is also read for the
    /// properties pass 2 writes on its nodes, which the `GoIndex` hands back
    /// (`go_definition_props`, `go_definition_rows`); with `rows_paths` too,
    /// only the Go files of those paths from the root are. Those files are
    /// read for what pass 2 queues for after stage 6 as well
    /// (`go_definition_facts`), and with `members`, `(parameters, fields)`
    /// as the capture groups are on, for the rows of each callable's
    /// parameters and each struct's fields. Raises `ValueError` where Python
    /// raises on a pattern pathspec refuses. With `read`, a `GoRead`
    /// `go_read` made, its files are folded, read once, and the read is left
    /// as it was: it must be of `root`, read with the same rules where they
    /// are given, for the same `rows_paths` and `members`, or `ValueError`
    /// is raised.
    /// The interpreter lock is released meanwhile.
    #[pyo3(signature = (root, project_name, naming, claims, dot_suffix, module_paths, exclude = None, unignore = None, held = None, rules = None, rows_paths = None, members = (false, false), read = None))]
    #[allow(clippy::too_many_arguments)]
    fn go_index<'py>(
        &self,
        py: Python<'py>,
        root: PathBuf,
        project_name: String,
        naming: &PyModuleNaming,
        claims: Vec<(usize, String, String)>,
        dot_suffix: bool,
        module_paths: Vec<(String, String, PathBuf)>,
        exclude: Option<&Bound<'py, PyAny>>,
        unignore: Option<&Bound<'py, PyAny>>,
        held: Option<HeldNames>,
        rules: Option<&Bound<'py, PyDict>>,
        rows_paths: Option<Vec<String>>,
        members: (bool, bool),
        read: Option<&PyGoRead>,
    ) -> PyResult<Bound<'py, PyTuple>> {
        let tree_rules = rules.map(rules_from).transpose()?;
        // One folder for the read's check, the fold and every stage after it
        // on the handle: a relative root resolved again once the interpreter
        // lock is released would follow another thread's move to another
        // working folder, and fold that checkout's files under a read the
        // check accepted for this one.
        let root = std::path::absolute(&root).unwrap_or(root);
        let (parameters, fields) = members;
        // Pass 2 already took the constants from this read. Keep the
        // same extraction options when folding the held files.
        let groups = Groups {
            parameters,
            fields,
            constant_limit: read.and_then(|r| r.read.constant_limit()),
        };
        let only: Option<BTreeSet<String>> = rows_paths.map(|paths| paths.into_iter().collect());
        let ignore_rules = ignore::IgnoreRules::new(strings(exclude)?, strings(unignore)?);
        let inputs = NamingInputs {
            root: &root,
            project_name: &project_name,
            rules: &ignore_rules,
            naming: &naming.naming,
            dot_suffix,
        };
        let module_paths: Vec<ModulePath> = module_paths
            .into_iter()
            .map(|(module_path, dotted, anchor)| ModulePath {
                module_path,
                dotted,
                anchor,
            })
            .collect();
        let held: Vec<Held> = held
            .unwrap_or_default()
            .into_iter()
            .map(|(qualified_name, natural, line, column, origin)| Held {
                qualified_name,
                natural,
                line,
                column,
                origin,
            })
            .collect();
        // Borrowed, not taken: a fold that stops before the run holds its
        // index folds the same read again. One that does not cover this fold
        // is refused.
        let unread = GoRead::default();
        let read = match read {
            Some(held)
                if !held
                    .read
                    .covers(&root, tree_rules.as_ref(), only.as_ref(), groups) =>
            {
                return Err(PyValueError::new_err(GO_READ_NOT_COVERED));
            }
            Some(held) => &held.read,
            None => &unread,
        };
        let index = py
            .detach(|| {
                self.engine.go_index_read(
                    read,
                    claims,
                    &inputs,
                    &module_paths,
                    held,
                    (tree_rules.as_ref(), only.as_ref(), groups),
                )
            })
            .map_err(value_error)?;
        let parts = go_index_tuple(py, &index)?;
        let handle = Bound::new(
            py,
            PyGoIndex {
                index,
                root,
                project_name,
                linked: std::sync::Mutex::new(None),
            },
        )?;
        let mut items: Vec<Bound<'py, PyAny>> = parts.iter().collect();
        items.push(handle.into_any());
        PyTuple::new(py, items)
    }

    /// Stages 5 and 6 for Go over `index`, the one `go_index` handed back:
    /// the type checker's proven pairs joined by position and the interface
    /// link (`engine::go::link`). `imports` are each Go module's import map
    /// as the run holds it at stage 6, `others` every definition directly
    /// under a Go module's name in the run's registry then, each `(qualified
    /// name, label)` (`link::Others` keeps other languages'), `implements`
    /// each proven pair as two `(file, line, column)` positions (the
    /// implementer's, the interface's), `analysed` the module roots the type
    /// checker analysed, `checked` the files it type-checked and `compared`
    /// the declarations it compared. Crosses as `GoLinkParts`' fields (`go_engine.py`): the
    /// relationship rows `(start label, start qn, rel_type, end label, end
    /// qn, properties or None)` and the node rows `(label, properties)`, in
    /// the order Python writes them, then the proven and guessed pairs, each
    /// interface's bases, the builds of each pair, the predeclared names each
    /// package declares, the build variants' methods and the interfaces
    /// declared per build. The interpreter lock is released meanwhile.
    #[allow(clippy::too_many_arguments, clippy::type_complexity)]
    fn go_link<'py>(
        &self,
        py: Python<'py>,
        index: &PyGoIndex,
        imports: Vec<(String, Vec<(String, String)>)>,
        others: Vec<(String, String)>,
        implements: Vec<((String, usize, usize), (String, usize, usize))>,
        analysed: Vec<String>,
        checked: Vec<String>,
        compared: Vec<(String, usize, usize)>,
        refuted: Vec<((String, usize, usize), (String, usize, usize))>,
    ) -> PyResult<Bound<'py, PyTuple>> {
        let imports: HashMap<String, HashMap<String, String>> = imports
            .into_iter()
            .map(|(module_qn, mapping)| (module_qn, mapping.into_iter().collect()))
            .collect();
        let facts = link::Facts {
            implements,
            analysed_roots: analysed.into_iter().collect(),
            checked_files: checked.into_iter().collect(),
            compared,
            refuted,
        };
        let (found, others) = py.detach(|| {
            let others = link::Others::new(&index.index, others);
            let found = link::link(
                &index.index,
                &index.root,
                &index.project_name,
                &imports,
                &others,
                &facts,
            );
            (found, others)
        });
        let tuple = go_link_tuple(py, &found)?;
        if let Ok(mut held) = index.linked.lock() {
            *held = Some(std::sync::Arc::new(Linked {
                link: found,
                imports,
                others,
            }));
        }
        Ok(tuple)
    }

    /// Stage 7 for Go over `index`, after `go_link` ran on it: each Go file
    /// of `paths` (from the root, in walk order) parsed again and its calls
    /// walked against the index and the link (`engine::go::calls`).
    /// `calls` are the type checker's exact sites as `(file, line, col,
    /// name, target_file, target_line, target_col)`, `externals` its
    /// external sites as `(file, line, col, name)`, `checked` the files it
    /// type-checked. Crosses as one `(path, module_qn, rows, unresolved,
    /// callers, digest)` per file read, `digest` the md5 of the bytes the
    /// walk read, then the rows the callable flow's finalize
    /// writes, each row `(start label, start qn, rel_type, end label, end
    /// qn, [(key, value), ...])` in the order Python emits them, then the
    /// paths that could not be read again, then those read again as other
    /// bytes than the index was read from, whose calls and callable flow
    /// are left out (`calls::Calls::apart`). With `io`, `callers` lists each
    /// caller as the I/O group's walks read it (`engine::go::calls::io`), as
    /// `(kind, start byte, end byte, qn, label, class context, [(name,
    /// type), ...], ([slot, ...], variadic), [((line, col, name), (label,
    /// qn) or None, verdict), ...])`; without it, nothing.
    /// `strings` are the dispatchers the repository declares, each `(name,
    /// argument)`, and what each simple name finds, `(name, [(qualified name,
    /// is a method), ...])` (`engine::string_calls`); none without it.
    /// The interpreter lock is released meanwhile. Raises `RuntimeError`
    /// before `go_link` has run on the index.
    #[allow(clippy::type_complexity, clippy::too_many_arguments)]
    #[pyo3(signature = (index, paths, calls, externals, checked, io = false, strings = None))]
    fn go_calls<'py>(
        &self,
        py: Python<'py>,
        index: &PyGoIndex,
        paths: Vec<String>,
        calls: Vec<(String, usize, usize, String, String, usize, usize)>,
        externals: Vec<(String, usize, usize, String)>,
        checked: Vec<String>,
        io: bool,
        strings: Option<RawStringCalls>,
    ) -> PyResult<Bound<'py, PyTuple>> {
        let linked = index
            .linked
            .lock()
            .ok()
            .and_then(|held| held.clone())
            .ok_or_else(|| PyRuntimeError::new_err(GO_CALLS_BEFORE_LINK))?;
        let facts = calls::view::SiteFacts {
            calls: calls
                .into_iter()
                .map(
                    |(file, line, col, name, target_file, target_line, target_col)| {
                        (
                            (file, line, col, name),
                            (target_file, target_line, target_col),
                        )
                    },
                )
                .collect(),
            externals: externals.into_iter().collect(),
        };
        let checked: BTreeSet<String> = checked.into_iter().collect();
        let strings = strings.map(string_calls_of).unwrap_or_default();
        let found = py.detach(|| {
            let inputs = calls::CallInputs {
                index: &index.index,
                link: &linked.link,
                root: &index.root,
                project: &index.project_name,
                imports: &linked.imports,
                others: &linked.others,
                facts: &facts,
                checked_files: &checked,
                strings: &strings,
                io,
            };
            self.engine.go_calls(&inputs, &paths)
        });
        let files = PyList::empty(py);
        for file in found.files {
            let unresolved: Vec<&String> = file.unresolved.iter().collect();
            let callers = file
                .callers
                .iter()
                .map(|caller| io_caller_tuple(py, caller))
                .collect::<PyResult<Vec<_>>>()?;
            files.append((
                file.path.as_str(),
                file.module_qn.as_str(),
                PyGoRows(GoRows::Calls(file.rows)),
                unresolved,
                callers,
                file.digest.as_deref(),
            ))?;
        }
        (
            files,
            PyGoRows(GoRows::Calls(found.flow_rows)),
            found.unreadable,
            found.apart,
        )
            .into_pyobject(py)
    }

    /// Go's same-folder rule (`engine::go::changes`): the walked files a
    /// sync re-parses as dependents beside its Go files, sorted. A Go file
    /// of `changed`, the keys whose source changed, the new ones and the
    /// deleted ones, brings every walked Go file of its folder; a Go file of
    /// `reparsed`, the keys the sync re-parses, brings the owner of each of
    /// its `(member, owner)` pairs in `owners`, the files declaring the types
    /// its methods hang off, which Python reads from the graph. `walked` are
    /// the run's files, each by its path from the root.
    #[staticmethod]
    fn go_package_siblings(
        changed: Vec<String>,
        reparsed: Vec<String>,
        owners: Vec<(String, String)>,
        walked: Vec<String>,
    ) -> Vec<String> {
        changes::package_siblings(&changed, &reparsed, &owners, &walked)
    }

    /// `read_package_clause(path)` for each Go file of `paths`, in order.
    /// The interpreter lock is released while the files are read.
    fn go_package_clauses(&self, py: Python<'_>, paths: Vec<PathBuf>) -> Vec<Option<String>> {
        py.detach(|| self.engine.go_package_clauses(&paths))
    }

    /// What the callable-flow closure reads of each Go file of `sources`
    /// (`engine::go::flow_scan`), in order; None for a parse that did not
    /// finish. The interpreter lock is released while the files are read.
    fn go_flow_scans(&self, py: Python<'_>, sources: Vec<Vec<u8>>) -> Vec<Option<FlowScanTuple>> {
        py.detach(|| self.engine.go_flow_scans(&sources))
            .into_iter()
            .map(|found| found.map(flow_scan_tuple))
            .collect()
    }

    /// `go_flow_scans` for JS/TS (`engine::js_ts::flow_scan`): each source is
    /// `(path, language, bytes)`.
    fn js_ts_flow_scans(
        &self,
        py: Python<'_>,
        sources: Vec<FlowSource>,
    ) -> Vec<Option<FlowScanTuple>> {
        py.detach(|| self.engine.js_ts_flow_scans(&sources))
            .into_iter()
            .map(|found| found.map(flow_scan_tuple))
            .collect()
    }

    /// The type checker driver's bounds (`engine::go::gotypes::Limits`), by
    /// the names `go_type_facts` takes them under: seconds, entries and
    /// tries.
    #[classattr]
    #[pyo3(name = "GO_TYPES_LIMITS")]
    fn go_types_limits(py: Python<'_>) -> PyResult<Py<PyDict>> {
        let limits = Limits::default();
        let found = PyDict::new(py);
        found.set_item(LIMIT_PROBE, limits.probe.as_secs_f64())?;
        found.set_item(LIMIT_BUILD, limits.build.as_secs_f64())?;
        found.set_item(LIMIT_RUN, limits.run.as_secs_f64())?;
        found.set_item(LIMIT_QUERY, limits.query.as_secs_f64())?;
        found.set_item(LIMIT_LISTING, limits.listing)?;
        found.set_item(LIMIT_FAILURE_TTL, limits.failure_ttl)?;
        found.set_item(LIMIT_LOCK_TRIES, limits.lock_tries)?;
        found.set_item(LIMIT_LOCK_POLL, limits.lock_poll.as_secs_f64())?;
        Ok(found.unbind())
    }

    /// The `logs.py` templates the driver's events name.
    #[classattr]
    #[pyo3(name = "GO_TYPES_EVENTS")]
    fn go_types_events() -> Vec<&'static str> {
        gotypes::events::KEYS.to_vec()
    }

    /// `run_go_frontend(repo, ignored_dirs)` once Python has found `go`:
    /// the helper in `helper` built under `cgr_home` (or reused), run on
    /// each module anchor of `module_paths` (`discover_go_module_paths`'s
    /// `(module, dotted, folder)`), and its answers read, as `(facts,
    /// events)` (see the module's doc). `limits` overrides any of
    /// `GO_TYPES_LIMITS`. The interpreter lock is released meanwhile.
    #[pyo3(signature = (repo, module_paths, go, helper, cgr_home, ignored_dirs, limits = None))]
    #[allow(clippy::too_many_arguments)]
    fn go_type_facts<'py>(
        &self,
        py: Python<'py>,
        repo: PathBuf,
        module_paths: Vec<(String, String, PathBuf)>,
        go: PathBuf,
        helper: PathBuf,
        cgr_home: PathBuf,
        ignored_dirs: Vec<String>,
        limits: Option<&Bound<'py, PyDict>>,
    ) -> PyResult<Bound<'py, PyTuple>> {
        let limits = limits_from(limits)?;
        let modules: Vec<(String, PathBuf)> = module_paths
            .into_iter()
            .map(|(module, _, anchor)| (module, anchor))
            .collect();
        let request = Request {
            repo: &repo,
            modules: &modules,
            go: &go,
            helper: &helper,
            cgr_home: &cgr_home,
            ignored_dirs: &ignored_dirs,
            limits,
        };
        let outcome = py.detach(|| gotypes::type_facts(&request));
        (
            facts_tuple(py, &outcome.facts)?,
            events_list(py, &outcome.events.0)?,
        )
            .into_pyobject(py)
    }

    /// What `_run_tool_once` makes of the raw output of a run that exited
    /// 0, the UTF-8 check and then `_parse_payload(stdout, stderr,
    /// in_repo_modules)`, each in-repo module mapped to its resolved
    /// folders: `(facts, events)`, `facts` None where the answer is refused.
    fn go_types_payload<'py>(
        &self,
        py: Python<'py>,
        stdout: &[u8],
        stderr: &[u8],
        in_repo_modules: Vec<(String, Vec<PathBuf>)>,
    ) -> PyResult<Bound<'py, PyTuple>> {
        let in_repo: InRepoModules = in_repo_modules
            .into_iter()
            .map(|(module, folders)| (module, folders.into_iter().collect()))
            .collect();
        let mut events = gotypes::events::Events::default();
        let facts = gotypes_payload::read_output(stdout, stderr, &in_repo, &mut events);
        let facts = facts.map(|facts| facts_tuple(py, &facts)).transpose()?;
        (facts, events_list(py, &events.0)?).into_pyobject(py)
    }

    /// `load_ignore_patterns(root)` as the frame reads the ignore files
    /// and runs the tracked-source rescue: `(exclude, unignore,
    /// refused_lines, unreadable, tracked_dirs)`, the sets sorted,
    /// `refused_lines` each `(file name, line number)` Python warns of,
    /// `unreadable` each file name it warns of, and `tracked_dirs` the
    /// folders it logs. The interpreter lock is released meanwhile.
    fn ignore_patterns<'py>(
        &self,
        py: Python<'py>,
        root: PathBuf,
    ) -> PyResult<Bound<'py, PyTuple>> {
        let found = py.detach(|| ignore::load_ignore_patterns(&root));
        (
            found.exclude.into_iter().collect::<Vec<_>>(),
            found.unignore.into_iter().collect::<Vec<_>>(),
            found.refused_lines,
            found.unreadable,
            found.tracked_dirs.into_iter().collect::<Vec<_>>(),
        )
            .into_pyobject(py)
    }
}

/// The names `GO_TYPES_LIMITS` and `go_type_facts`' `limits` use.
const LIMIT_PROBE: &str = "probe_timeout";
const LIMIT_BUILD: &str = "build_timeout";
const LIMIT_RUN: &str = "run_timeout";
const LIMIT_QUERY: &str = "query_timeout";
const LIMIT_LISTING: &str = "listing_limit";
const LIMIT_FAILURE_TTL: &str = "failure_ttl";
const LIMIT_LOCK_TRIES: &str = "lock_tries";
const LIMIT_LOCK_POLL: &str = "lock_poll";

fn seconds(value: &Bound<'_, PyAny>) -> PyResult<std::time::Duration> {
    let seconds: f64 = value.extract()?;
    std::time::Duration::try_from_secs_f64(seconds)
        .map_err(|error| PyValueError::new_err(error.to_string()))
}

/// The default bounds with `overrides` applied; `ValueError` for a name
/// `GO_TYPES_LIMITS` lacks.
fn limits_from(overrides: Option<&Bound<'_, PyDict>>) -> PyResult<Limits> {
    let mut limits = Limits::default();
    let Some(overrides) = overrides else {
        return Ok(limits);
    };
    for (name, value) in overrides.iter() {
        let name: String = name.extract()?;
        match name.as_str() {
            LIMIT_PROBE => limits.probe = seconds(&value)?,
            LIMIT_BUILD => limits.build = seconds(&value)?,
            LIMIT_RUN => limits.run = seconds(&value)?,
            LIMIT_QUERY => limits.query = seconds(&value)?,
            LIMIT_LISTING => limits.listing = value.extract()?,
            LIMIT_FAILURE_TTL => limits.failure_ttl = value.extract()?,
            LIMIT_LOCK_TRIES => limits.lock_tries = value.extract()?,
            LIMIT_LOCK_POLL => limits.lock_poll = seconds(&value)?,
            _ => return Err(PyValueError::new_err(format!("no limit named {name}"))),
        }
    }
    Ok(limits)
}

fn pair_row(pair: &Pair) -> (&str, i64, i64, &str, i64, i64) {
    (
        pair.implementer.file.as_str(),
        pair.implementer.line,
        pair.implementer.col,
        pair.interface.file.as_str(),
        pair.interface.line,
        pair.interface.col,
    )
}

/// The type checker's facts as they cross to Python (see the module's doc).
fn facts_tuple<'py>(py: Python<'py>, facts: &Facts) -> PyResult<Bound<'py, PyTuple>> {
    let calls: Vec<_> = facts
        .call_sites
        .iter()
        .map(|(site, callee)| {
            (
                site.file.as_str(),
                site.line,
                site.col,
                site.name.as_str(),
                callee.file.as_str(),
                callee.line,
                callee.col,
            )
        })
        .collect();
    let externals: Vec<_> = facts
        .external_sites
        .iter()
        .map(|site| (site.file.as_str(), site.line, site.col, site.name.as_str()))
        .collect();
    let implements: Vec<_> = facts.implements.iter().map(pair_row).collect();
    let refuted: Vec<_> = facts.refuted.iter().map(pair_row).collect();
    let compared: Vec<_> = facts
        .compared_types
        .iter()
        .map(|at| (at.file.as_str(), at.line, at.col))
        .collect();
    let checked: Vec<&str> = facts.checked_files.iter().map(String::as_str).collect();
    (
        calls,
        externals,
        implements,
        &facts.degraded_modules,
        &facts.analysed_modules,
        checked,
        compared,
        refuted,
    )
        .into_pyobject(py)
}

/// The driver's events as they cross to Python (see the module's doc).
fn events_list<'py>(py: Python<'py>, events: &[Event]) -> PyResult<Bound<'py, PyList>> {
    let rows = events
        .iter()
        .map(|event| {
            let fields = PyDict::new(py);
            for (name, value) in &event.fields {
                match value {
                    Field::Text(text) => fields.set_item(name, text)?,
                    Field::Int(number) => fields.set_item(name, number)?,
                    Field::Float(number) => fields.set_item(name, number)?,
                    Field::Path(path) => fields.set_item(name, path.as_os_str())?,
                    Field::Optional(text) => fields.set_item(name, text)?,
                }
            }
            (event.key, event.level.name(), fields).into_pyobject(py)
        })
        .collect::<PyResult<Vec<_>>>()?;
    PyList::new(py, rows)
}

/// A Go build constraint as it crosses to Python (see the module's doc).
/// Its nesting is capped (`builds::MAX_EXPR_DEPTH`), which bounds the
/// recursion.
fn constraint_tuple<'py>(py: Python<'py>, constraint: &Expr) -> PyResult<Bound<'py, PyTuple>> {
    let parts = constraint
        .parts()
        .iter()
        .map(|part| constraint_tuple(py, part))
        .collect::<PyResult<Vec<_>>>()?;
    (
        constraint.op().name(),
        constraint.name(),
        PyTuple::new(py, parts)?,
        constraint.size(),
        constraint.depth(),
    )
        .into_pyobject(py)
}

/// A run's Go files `go_read` read, held for `go_index` to fold at stage 6.
#[pyclass(frozen, name = "GoRead", module = "cgr_graph_rs")]
pub struct PyGoRead {
    read: GoRead,
}

/// A definition as `GoRead.go_definitions` hands it over.
type DefinitionTuple = (
    String,
    Vec<String>,
    &'static str,
    usize,
    usize,
    Option<usize>,
    bool,
);

type ConstantTuple = (
    String,
    usize,
    usize,
    Option<String>,
    Option<String>,
    Option<String>,
);

#[pymethods]
impl PyGoRead {
    /// The constants of one file, in source order, when captured.
    fn go_constants(&self, path: &str) -> Vec<ConstantTuple> {
        self.read
            .constants(path)
            .iter()
            .map(|c| {
                (
                    c.name.clone(),
                    c.line,
                    c.column,
                    c.type_name.clone(),
                    c.value.clone(),
                    c.docstring.clone(),
                )
            })
            .collect()
    }

    /// Each Go file of `paths` (from the root) with its definitions in the
    /// order pass 2 registers them, each `(name, scope parts, label, line,
    /// column, container, per file)` as `merge::Definition` holds it (its
    /// container the place of an earlier definition of the file, or None
    /// for the module); None for a file the read could not read or parse,
    /// or does not hold.
    fn go_definitions(&self, paths: Vec<String>) -> Vec<Option<Vec<DefinitionTuple>>> {
        paths
            .iter()
            .map(|path| {
                let found = self.read.definitions(path)?;
                Some(
                    found
                        .iter()
                        .map(|definition| {
                            (
                                definition.name.clone(),
                                definition.scope.clone(),
                                definition.label.name(),
                                definition.line,
                                definition.column,
                                definition.container,
                                definition.per_file,
                            )
                        })
                        .collect(),
                )
            })
            .collect()
    }

    /// The names of each Go file of `paths` (from the root) that an invalid
    /// byte cut short (`engine::cut_names`), for the run to warn of; none
    /// for a file the read does not hold.
    fn go_cut_names(&self, paths: Vec<String>) -> Vec<Vec<String>> {
        paths
            .iter()
            .map(|path| self.read.cut_names(path).to_vec())
            .collect()
    }

    /// The md5 of the bytes the read read of each Go file of `paths` (from
    /// the root), as the hash cache records one; None for a file it could
    /// not read, or does not hold.
    fn go_digests(&self, paths: Vec<String>) -> Vec<Option<String>> {
        paths
            .iter()
            .map(|path| self.read.digest(path).map(str::to_owned))
            .collect()
    }
}

/// A Go project index `go_index` read, held for `go_link` at stage 6: the
/// index, the repository's root and its project.
#[pyclass(frozen, name = "GoIndex", module = "cgr_graph_rs")]
pub struct PyGoIndex {
    index: merge::ProjectIndex,
    root: PathBuf,
    project_name: String,
    /// The link `go_link` ran on the index, with the import maps it was
    /// given, held for `go_calls` at stage 7.
    linked: std::sync::Mutex<Option<std::sync::Arc<Linked>>>,
}

impl PyGoIndex {
    /// The node rows of the file at `path`: its definitions', then its
    /// members'.
    fn node_rows(&self, path: &str) -> (&[NodeRow], &[go_facts::Member]) {
        let go = &self.index.go;
        (
            go.definition_rows.get(path).map_or(&[], Vec::as_slice),
            go.containment
                .get(path)
                .map_or(&[], |contained| contained.members.as_slice()),
        )
    }
}

/// Rows of one Go file, or the callable flow's, each made Python's when it is
/// read and not before. As Python objects a row takes several times what it
/// does here, and an answer holds a whole repository's.
#[pyclass(frozen, sequence, name = "GoRows", module = "cgr_graph_rs")]
pub struct PyGoRows(GoRows);

enum GoRows {
    Calls(Vec<calls::Row>),
    Links(Vec<Relationship>),
    /// The index's own, of the file at this path.
    Nodes(Py<PyGoIndex>, String),
}

#[pymethods]
impl PyGoRows {
    fn __len__(&self) -> usize {
        match &self.0 {
            GoRows::Calls(rows) => rows.len(),
            GoRows::Links(rows) => rows.len(),
            GoRows::Nodes(index, path) => {
                let (definitions, members) = index.get().node_rows(path);
                definitions.len() + members.len()
            }
        }
    }

    fn __getitem__<'py>(&self, py: Python<'py>, at: isize) -> PyResult<Bound<'py, PyTuple>> {
        let past_the_end = || PyIndexError::new_err(at);
        let from_the_end = if at < 0 { self.__len__() } else { 0 };
        let at = from_the_end
            .checked_add_signed(at)
            .ok_or_else(past_the_end)?;
        match &self.0 {
            GoRows::Calls(rows) => {
                call_row(py, rows.get(at).ok_or_else(past_the_end)?)?.into_pyobject(py)
            }
            GoRows::Links(rows) => {
                relationship_tuple(py, rows.get(at).ok_or_else(past_the_end)?)?.into_pyobject(py)
            }
            GoRows::Nodes(index, path) => {
                let (definitions, members) = index.get().node_rows(path);
                let row = definitions
                    .get(at)
                    .or_else(|| Some(&members.get(at - definitions.len())?.row))
                    .ok_or_else(past_the_end)?;
                node_row(py, row)?.into_pyobject(py)
            }
        }
    }

    fn __eq__(&self, other: &Self) -> bool {
        match (&self.0, &other.0) {
            (GoRows::Calls(own), GoRows::Calls(others)) => own == others,
            (GoRows::Links(own), GoRows::Links(others)) => own == others,
            (GoRows::Nodes(own, path), GoRows::Nodes(other, other_path)) => {
                own.get().node_rows(path) == other.get().node_rows(other_path)
            }
            _ => false,
        }
    }
}

/// What stage 6 hands stage 7: the link, the run's Go import maps and what
/// other languages hold under the Go modules' names.
struct Linked {
    link: link::Link,
    imports: HashMap<String, HashMap<String, String>>,
    others: link::Others,
}

/// What `go_index` says of a read of another root, or one read with other
/// rules or for other rows or members than the fold asks for.
const GO_READ_NOT_COVERED: &str =
    "go_index was handed a read of another root, or one read with other rules or for other rows or members";

/// The dispatchers and the names `go_calls` takes for them.
type RawStringCalls = (Vec<(String, usize)>, Vec<(String, Vec<(String, bool)>)>);

fn string_calls_of((specs, named): RawStringCalls) -> StringCalls {
    StringCalls::new(
        specs,
        named.into_iter().map(|(name, found)| {
            let found = found
                .into_iter()
                .map(|(qualified_name, is_method)| Callable {
                    qualified_name,
                    is_method,
                })
                .collect();
            (name, found)
        }),
    )
}

/// What `go_calls` says when stage 6 has not run on the index.
const GO_CALLS_BEFORE_LINK: &str = "go_calls needs the link go_link runs on the index first";
/// What `go_definition_props`, `go_definition_rows` and
/// `go_definition_facts` say of an index read without the rules.
const GO_PROPS_NOT_READ: &str =
    "go_definition_props, go_definition_rows and go_definition_facts need an index go_index read with the rules";

#[pymethods]
impl PyGoIndex {
    /// Each Go file of `paths` (from the root) with its node rows, as
    /// `(path, [(label, qualified name, [(key, value), ...]), ...])`: its
    /// Module's, its definitions' in registration order, then its receiver
    /// methods' as stage 6 placed them, each with the properties pass 2
    /// writes on that node but the file's path; none for a file the index
    /// did not read. Raises `RuntimeError` on an index `go_index` read
    /// without the rules.
    #[allow(clippy::type_complexity)]
    fn go_definition_props<'py>(
        &self,
        py: Python<'py>,
        paths: Vec<String>,
    ) -> PyResult<
        Vec<(
            String,
            Vec<(&'static str, String, Vec<(&'static str, Bound<'py, PyAny>)>)>,
        )>,
    > {
        if !self.index.go.props_read {
            return Err(PyRuntimeError::new_err(GO_PROPS_NOT_READ));
        }
        paths
            .into_iter()
            .map(|path| {
                let rows = self
                    .index
                    .go
                    .definition_rows
                    .get(&path)
                    .map_or(&[][..], Vec::as_slice)
                    .iter()
                    .map(|row| node_row(py, row))
                    .collect::<PyResult<Vec<_>>>()?;
                Ok((path, rows))
            })
            .collect()
    }

    /// The md5 of the bytes each Go file of `paths` (from the root) held
    /// when the index read it, as lowercase hex, in order; None for a file
    /// it did not read.
    fn go_read_digests(&self, paths: Vec<String>) -> Vec<Option<String>> {
        paths
            .iter()
            .map(|path| self.index.go.read_digests.get(path).cloned())
            .collect()
    }

    /// Each Go file of `paths` (from the root) with its rows, as `(path,
    /// nodes, relationships)`: its node rows as `go_definition_props` hands
    /// them, then its parameters' and fields' (`engine::go::facts`); then
    /// what contains its Module and each of its definitions, in that order,
    /// and what declares each member, as `(start, rel_type, end,
    /// properties)` with each end a `(label, key, value)` node identifier
    /// and `properties` None or `[(key, value), ...]`, as Python passes
    /// them (`engine::go::rows`). `elements` is the
    /// run's structure map, `(folder from the root, package qn or None)`,
    /// `.` for the root; `others` what other languages hold in the run's
    /// registry under a Go module's name, `(qualified name, label)`;
    /// `case_table` as `Engine.structure` takes it. None for a file the
    /// index did not read. Raises `RuntimeError` on an index `go_index`
    /// read without the rules.
    #[pyo3(signature = (paths, elements, others, case_table = None))]
    fn go_definition_rows(
        slf: &Bound<'_, Self>,
        paths: Vec<String>,
        elements: Vec<(String, Option<String>)>,
        others: Vec<(String, String)>,
        case_table: Option<Vec<(char, String)>>,
    ) -> PyResult<Vec<(String, PyGoRows, PyGoRows)>> {
        let held = slf.get();
        if !held.index.go.props_read {
            return Err(PyRuntimeError::new_err(GO_PROPS_NOT_READ));
        }
        let case = case_table.map(structure::CaseTable::new);
        let relationships = slf.py().detach(|| {
            let inputs = RowInputs {
                root: &held.root,
                project_name: &held.project_name,
                elements: &elements,
                others: &others,
                case: case.as_ref(),
            };
            go_rows::relationships(&held.index, &inputs, &paths)
        });
        Ok(paths
            .into_iter()
            .zip(relationships)
            .map(|(path, links)| {
                let nodes = GoRows::Nodes(slf.clone().unbind(), path.clone());
                (path, PyGoRows(nodes), PyGoRows(GoRows::Links(links)))
            })
            .collect())
    }

    /// Each Go file of `paths` (from the root) with what its pass 2 queues
    /// for after stage 6, and what its receiver methods queue at stage 6, as
    /// `(path, (type_facts, parameter_types, field_types, imports),
    /// (type_facts, parameter_types))`, each list in the order Python queues
    /// it (`engine::go::facts`): a type fact as `(label, qualified name,
    /// module qn, path, return type or None, parameter types or None, the
    /// return's span or None, each parameter's span or None)`, a span as
    /// `(text, row, column)`; a parameter's or field's type as `(qualified
    /// name, module qn, type, path)`; an import as `(module qn, target,
    /// (line, col, end_line, end_col), alias or None)`. Empty for a file the
    /// index did not read. Raises `RuntimeError` on an index `go_index`
    /// read without the rules.
    fn go_definition_facts<'py>(
        &self,
        py: Python<'py>,
        paths: Vec<String>,
    ) -> PyResult<Vec<Bound<'py, PyTuple>>> {
        if !self.index.go.props_read {
            return Err(PyRuntimeError::new_err(GO_PROPS_NOT_READ));
        }
        let none = Pending::default();
        paths
            .into_iter()
            .map(|path| {
                let contained = self.index.go.containment.get(&path);
                let pending = contained.map_or(&none, |contained| &contained.pending);
                let receivers = contained.map_or(&none, |contained| &contained.receivers);
                let imports = pending
                    .imports
                    .iter()
                    .map(|import| {
                        (
                            import.module_qn.as_str(),
                            import.full_name.as_str(),
                            import.site,
                            import.alias.as_deref(),
                        )
                    })
                    .collect::<Vec<_>>();
                let file = (
                    pending_facts(py, &pending.type_facts)?,
                    pending_types(&pending.parameter_types),
                    pending_types(&pending.field_types),
                    imports,
                )
                    .into_pyobject(py)?;
                let placed = (
                    pending_facts(py, &receivers.type_facts)?,
                    pending_types(&receivers.parameter_types),
                )
                    .into_pyobject(py)?;
                (path, file, placed).into_pyobject(py)
            })
            .collect()
    }

    /// What pass 2 and stage 6 record of Go's definitions besides the
    /// registry, as the index holds them: each function's and method's
    /// location by `(module, line, column)` as `(label, qualified name,
    /// container or None)` (`function_locations`), each single result's
    /// type name under the name it asked for (`method_return_types`), each
    /// struct's fields, types and embeddings, and each
    /// callable's parameters its body calls, with their places
    /// (`mark_callable_params`); each sorted.
    #[allow(clippy::type_complexity)]
    fn go_records(
        &self,
    ) -> (
        Vec<((&str, usize, usize), (&'static str, &str, Option<&str>))>,
        Vec<(&str, &str)>,
        Vec<(&str, Vec<(&str, &str)>)>,
        Vec<(&str, Vec<(&str, usize)>)>,
        Vec<(&str, Vec<&str>)>,
    ) {
        let go = &self.index.go;
        let mut locations: Vec<_> = go
            .locations
            .iter()
            .map(|((module, line, column), location)| {
                (
                    (module.as_str(), *line, *column),
                    (
                        location.label.name(),
                        location.qualified_name.as_str(),
                        location.container.as_deref(),
                    ),
                )
            })
            .collect();
        locations.sort_unstable();
        let returns = go
            .chain_returns
            .iter()
            .map(|(qn, name)| (qn.as_str(), name.as_str()))
            .collect();
        let fields = go
            .field_types
            .iter()
            .map(|(qn, found)| {
                (
                    qn.as_str(),
                    found
                        .iter()
                        .map(|(name, kind)| (name.as_str(), kind.as_str()))
                        .collect(),
                )
            })
            .collect();
        let params = go
            .callable_params
            .iter()
            .map(|(qn, found)| {
                (
                    qn.as_str(),
                    found
                        .iter()
                        .map(|(name, at)| (name.as_str(), *at))
                        .collect(),
                )
            })
            .collect();
        let struct_embeds = go
            .struct_embeds
            .iter()
            .map(|(qn, types)| (qn.as_str(), types.iter().map(String::as_str).collect()))
            .collect();
        (locations, returns, fields, params, struct_embeds)
    }
}

/// Each type fact as `go_definition_facts` hands it over.
fn pending_facts<'py>(
    py: Python<'py>,
    found: &[PendingFacts],
) -> PyResult<Vec<Bound<'py, PyTuple>>> {
    fn span(span: &Span) -> (&str, usize, usize) {
        (span.text.as_str(), span.row, span.column)
    }
    found
        .iter()
        .map(|pending| {
            let facts = &pending.facts;
            (
                pending.label.name(),
                pending.qualified_name.as_str(),
                pending.module_qn.as_str(),
                pending.path.as_str(),
                facts.return_type.as_deref(),
                facts.param_types.as_deref(),
                facts.return_span.as_ref().map(span),
                facts.param_spans.as_ref().map(|spans| {
                    spans
                        .iter()
                        .map(|found| found.as_ref().map(span))
                        .collect::<Vec<_>>()
                }),
            )
                .into_pyobject(py)
        })
        .collect()
}

/// Each parameter's or field's type as `go_definition_facts` hands it over.
fn pending_types(found: &[PendingType]) -> Vec<(&str, &str, &str, &str)> {
    found
        .iter()
        .map(|pending| {
            (
                pending.qualified_name.as_str(),
                pending.module_qn.as_str(),
                pending.type_name.as_str(),
                pending.path.as_str(),
            )
        })
        .collect()
}

/// A relationship row as it crosses to Python: `(start, rel_type, end,
/// properties)`, each end a `(label, key, value)` node identifier and the
/// properties None or `[(key, value), ...]`.
type RelationshipTuple<'py> = (
    (String, &'static str, OsString),
    &'static str,
    (String, &'static str, OsString),
    Option<Vec<(&'static str, Bound<'py, PyAny>)>>,
);

fn relationship_tuple<'py>(
    py: Python<'py>,
    row: &Relationship,
) -> PyResult<RelationshipTuple<'py>> {
    let identifier = |end: &Endpoint| (end.label.clone(), end.key, end.value.clone());
    let properties = row
        .properties
        .as_ref()
        .map(|properties| {
            properties
                .iter()
                .map(|(key, value)| Ok((*key, definition_value(py, value)?)))
                .collect::<PyResult<Vec<_>>>()
        })
        .transpose()?;
    Ok((
        identifier(&row.start),
        row.rel_type,
        identifier(&row.end),
        properties,
    ))
}

/// A node row as `go_definition_props` hands it over.
#[allow(clippy::type_complexity)]
fn node_row<'py>(
    py: Python<'py>,
    row: &NodeRow,
) -> PyResult<(&'static str, String, Vec<(&'static str, Bound<'py, PyAny>)>)> {
    let properties = row
        .properties
        .iter()
        .map(|(key, value)| Ok((*key, definition_value(py, value)?)))
        .collect::<PyResult<Vec<_>>>()?;
    Ok((row.label, row.qualified_name.clone(), properties))
}

/// A definition's property value as Python's dict holds it.
fn definition_value<'py>(py: Python<'py>, value: &Value) -> PyResult<Bound<'py, PyAny>> {
    Ok(match value {
        Value::Text(text) => PyString::new(py, text).into_any(),
        Value::Number(number) => number.into_pyobject(py)?.into_any(),
        Value::Bool(flag) => flag.into_pyobject(py)?.to_owned().into_any(),
        Value::Null => py.None().into_bound(py),
        Value::List(items) => PyList::new(py, items)?.into_any(),
    })
}

/// A call row's property value as Python's dict holds it.
fn call_property<'py>(py: Python<'py>, value: &calls::Property) -> PyResult<Bound<'py, PyAny>> {
    Ok(match value {
        calls::Property::Number(number) => number.into_pyobject(py)?.into_any(),
        calls::Property::Text(text) => PyString::new(py, text).into_any(),
        calls::Property::Bool(flag) => flag.into_pyobject(py)?.to_owned().into_any(),
        calls::Property::List(items) => PyList::new(py, items)?.into_any(),
    })
}

/// A relationship row of `go_calls` and `js_ts_file_edges`: its ends' labels
/// and names around its type, then its properties in order.
type CallRow<'py> = (
    &'static str,
    String,
    &'static str,
    &'static str,
    String,
    Vec<(&'static str, Bound<'py, PyAny>)>,
);

/// What a file writes, and its callers (see `js_ts_file_edges`).
type JsTsFileEdges<'py> = (
    Vec<CallRow<'py>>,
    Vec<String>,
    Vec<Bound<'py, PyTuple>>,
    Option<String>,
);
/// What each file writes, the rows that take all of them, and what the next
/// run's take.
type JsTsRunEdges<'py> = (Vec<JsTsFileEdges<'py>>, Vec<CallRow<'py>>, PyJsTsFlows);

fn call_row<'py>(py: Python<'py>, row: &calls::Row) -> PyResult<CallRow<'py>> {
    let properties = row
        .properties
        .iter()
        .map(|(key, value)| Ok((*key, call_property(py, value)?)))
        .collect::<PyResult<Vec<_>>>()?;
    Ok((
        row.start.0,
        row.start.1.clone(),
        row.rel_type,
        row.end.0,
        row.end.1.clone(),
        properties,
    ))
}

/// A Go caller as the I/O group's walks read it (`go_calls`).
fn io_caller_tuple<'py>(
    py: Python<'py>,
    caller: &calls::io::IoCaller,
) -> PyResult<Bound<'py, PyTuple>> {
    let callees: Vec<_> = caller
        .callees
        .iter()
        .map(|(key, callee, verdict)| {
            (
                key.clone(),
                callee
                    .as_ref()
                    .map(|(label, qn)| (label.name(), qn.as_str())),
                verdict.name(),
            )
        })
        .collect();
    (
        caller.kind.as_str(),
        caller.start_byte,
        caller.end_byte,
        caller.qualified_name.as_str(),
        caller.label,
        caller.class_context.as_deref(),
        caller.locals.clone(),
        caller.slots.clone(),
        callees,
    )
        .into_pyobject(py)
}

/// A JS/TS caller as the I/O group's walks read it (`js_ts_file_edges`).
fn js_ts_io_caller<'py>(
    py: Python<'py>,
    caller: &js_ts_io::IoCaller,
) -> PyResult<Bound<'py, PyTuple>> {
    let callees: Vec<_> = caller
        .callees
        .iter()
        .map(|(span, callee)| {
            let callee = callee.as_ref();
            (*span, callee.map(|(label, qn)| (label.name(), qn.as_str())))
        })
        .collect();
    (
        caller.kind.as_str(),
        caller.start_byte,
        caller.end_byte,
        caller.qualified_name.as_str(),
        caller.label,
        callees,
    )
        .into_pyobject(py)
}

/// A row's property value as Python's dict holds it.
fn property<'py>(py: Python<'py>, value: &Property) -> PyResult<Bound<'py, PyAny>> {
    Ok(match value {
        Property::Text(text) => PyString::new(py, text).into_any(),
        Property::Number(number) => number.into_pyobject(py)?.into_any(),
    })
}

fn properties<'py>(
    py: Python<'py>,
    found: &[(&'static str, Property)],
) -> PyResult<Vec<(&'static str, Bound<'py, PyAny>)>> {
    found
        .iter()
        .map(|(key, value)| Ok((*key, property(py, value)?)))
        .collect()
}

/// The join's and the link's answers as they cross to Python (see
/// `go_link`).
fn go_link_tuple<'py>(py: Python<'py>, found: &link::Link) -> PyResult<Bound<'py, PyTuple>> {
    let relationships = found
        .relationships
        .iter()
        .map(|row| {
            let written = match &row.properties {
                None => None,
                Some(found) => Some(properties(py, found)?),
            };
            Ok((
                row.start.0,
                row.start.1.as_str(),
                row.rel_type,
                row.end.0,
                row.end.1.as_str(),
                written,
            ))
        })
        .collect::<PyResult<Vec<_>>>()?;
    let nodes = found
        .nodes
        .iter()
        .map(|row| Ok((row.label, properties(py, &row.properties)?)))
        .collect::<PyResult<Vec<_>>>()?;
    let pair_builds = found
        .pair_builds
        .iter()
        .map(|(pair, builds)| Ok((pair.clone(), constraint_tuple(py, builds)?)))
        .collect::<PyResult<Vec<_>>>()?;
    (
        relationships,
        nodes,
        found.proven.clone(),
        found.guessed.clone(),
        found.parents.clone(),
        pair_builds,
        found.shadows.clone(),
        found.variant_methods.clone(),
        found.declaration_variants.clone(),
    )
        .into_pyobject(py)
}

/// The names other languages' definitions hold, as they cross from Python
/// (see `go_index`).
type HeldNames = Vec<(String, String, usize, usize, Option<String>)>;

/// The graph's names the JS/TS rows carry beyond Go's, and each language's
/// highlights query (see `JS_TS_DEFINITION_NAMES`).
type JsTsDefinitionNames = (
    Vec<(&'static str, &'static str)>,
    Vec<(&'static str, String)>,
);

/// One JS/TS file the engine read, as it crosses to Python (see
/// `js_ts_read`): its path, the md5 of the bytes read, its rows, the module
/// extras' tables and each class's parents.
type JsTsFileTuple<'py> = (
    String,
    String,
    Vec<NodeRowTuple<'py>>,
    JsTsExtrasTuple,
    Vec<JsTsClassTuple>,
    Option<JsTsImportsTuple>,
);

/// A name another language's definition holds under a Python module's (see
/// `python_index`).
type PythonHeldName = (String, String, usize, usize, Option<String>, String, bool);

/// What `python_index` makes of a run's Python files, as it crosses to Python:
/// the modules, the files, the definitions, the classes' bases, the files it
/// could not read and what later passes ask.
type PythonIndexTuple<'py> = (
    Vec<(String, String)>,
    Vec<PythonFileTuple<'py>>,
    Vec<(String, String, &'static str, String, usize, usize)>,
    Vec<PythonBaseTuple>,
    Vec<String>,
    Py<PyPythonLinked>,
);

/// A class's base: the class, the base's place among its bases, what pass 2
/// names it, what stage 6 does with whether that is outside the project, and
/// where it is written.
type PythonBaseTuple = (String, usize, String, Option<(String, bool)>, SiteTuple);

fn python_base(base: python_engine::fold::Base) -> PythonBaseTuple {
    let python_engine::bases::Deferred {
        child,
        index,
        parent,
        site,
    } = base.deferred;
    let named = base.parent.map(|parent| (parent.name, parent.external));
    (child, index, parent, named, site)
}

/// What the fold of a run's Python files leaves for the passes after it: the
/// registry, and what each module binds.
#[pyclass(frozen, name = "PythonLinked", module = "cgr_graph_rs")]
pub struct PyPythonLinked {
    linked: python_engine::linked::Linked,
    /// What decodes the files Python's own rules decode (`Running`).
    decode: Py<PyAny>,
}

#[pymethods]
impl PyPythonLinked {
    /// Where each of `names` leads through the modules that re-export it
    /// (`follow_reexports`), by what each module's names hold once it has run
    /// when `runtime` is set (`python_runtime_star_rules`), else by what its
    /// imports bind (`python_star_rules`). The interpreter lock is released
    /// meanwhile.
    fn follow(&self, py: Python<'_>, names: Vec<String>, runtime: bool) -> Vec<String> {
        let rules = if runtime {
            python_engine::reexports::Rules::Runtime
        } else {
            python_engine::reexports::Rules::Imports
        };
        let (tables, registry) = (&self.linked.tables, &self.linked.index.registry);
        let follow = |name: &String| tables.follow(name, registry, rules);
        py.detach(|| names.iter().map(follow).collect())
    }
}

/// One Python file the engine read, as it crosses to Python (see
/// `python_read`): its path, its module's name, the md5 of the bytes read, its
/// node rows, the names its `__all__` lists, its imports, what they bind, what
/// its names hold once it has run, its relationship rows, which only the fold
/// builds, the node rows of what its definitions declare, and what its pass 2
/// queues for after stage 6 but its IMPORTS entries, which are among what its
/// imports bind: its type facts, its parameters' types and its fields'.
type PythonFileTuple<'py> = (
    String,
    String,
    String,
    Vec<NodeRowTuple<'py>>,
    Option<BTreeSet<String>>,
    Vec<PythonImportTuple>,
    PythonBindingsTuple,
    Option<PythonRuntimeTuple>,
    Vec<RelationshipTuple<'py>>,
    Vec<NodeRowTuple<'py>>,
    Bound<'py, PyTuple>,
    PythonCallsTuple,
);

/// What the call pass asks of a file's definitions: the byte each `@overload`
/// stub left out for the one it describes starts at, and the parameters that
/// each definition's body calls, with their places, by the definition's own
/// among the file's.
type PythonCallsTuple = (Vec<usize>, Vec<(usize, Vec<(String, usize)>)>);

/// The capture groups whose members the engine reads of a Python file:
/// `parameters`, `fields`, `enum_variants`, and, where `constants` is on, how
/// many characters a value may have to be kept.
type PythonGroups = (bool, bool, bool, Option<usize>);

fn python_groups((parameters, fields, variants, constants): PythonGroups) -> js_ts_facts::Groups {
    js_ts_facts::Groups {
        parameters,
        fields,
        variants,
        constants,
    }
}

/// A name as it is asked about (`visible::Asked`): its module, the name, the
/// definition it is in, the byte it stands at, and whether that definition
/// binds it.
type PythonNameTuple = (String, String, Option<String>, Option<usize>, bool);

/// What a name means (`visible::Answer`).
type PythonMeaningTuple = (
    &'static str,
    Option<String>,
    Option<Vec<String>>,
    Option<String>,
    Option<String>,
    bool,
);

fn python_meaning(answer: python_engine::visible::Answer) -> PythonMeaningTuple {
    let (kind, target) = answer.meaning.parts();
    (
        kind,
        target,
        answer.possible,
        answer.import,
        answer.class,
        answer.depends_on_place,
    )
}

/// A call as it is asked about (`calls::Call`): its name, the byte it stands
/// at, whether it makes an instance, what it is made on (`cs.CallReceiver`),
/// and whether only what its receiver is bound to counts.
type PythonCallTuple = (String, Option<usize>, bool, String, bool);

/// The calls of a caller (`calls::Calls`): its name, the class it is in, its
/// node's place and kind, the types of its variables, and the calls.
type PythonCallerTuple<C = PythonCallTuple> = (
    Option<String>,
    Option<String>,
    Option<(usize, usize, String)>,
    python_engine::types::Types,
    Vec<C>,
);

/// A call by where it starts and ends, and what a type checker says of it
/// (`calls::Placed`).
type PythonPlacedTuple = (usize, usize, Option<String>);

/// What a call leads to (`calls::Answer`): the definition's label and name,
/// how sure that is, and the nearest definition of the name and of how many.
type PythonCalleeTuple = (
    Option<(String, String)>,
    &'static str,
    Option<(String, usize)>,
);

/// What a call can reach (`calls::Reach`): its name, its definitions, the
/// classes that lack the member with whether there may be more, and the
/// function whose result is called with whether that is sure.
type PythonReachTuple = (
    String,
    Vec<PythonCalleeTuple>,
    Option<(Vec<Option<String>>, bool)>,
    Option<(String, bool)>,
);

/// The callers of each module, their calls read by `call`.
fn python_callers<T, C>(
    asked: Vec<(String, Vec<PythonCallerTuple<T>>)>,
    call: impl Fn(T) -> C,
) -> Vec<(String, Vec<python_engine::calls::Calls<C>>)> {
    let caller = |(caller, class, node, types, calls): PythonCallerTuple<T>| {
        let calls = calls.into_iter().map(&call).collect();
        python_engine::calls::Calls {
            caller,
            class,
            node,
            types,
            calls,
        }
    };
    let asked = asked.into_iter();
    asked
        .map(|(module_qn, callers)| (module_qn, callers.into_iter().map(caller).collect()))
        .collect()
}

/// The answers of each module's callers, each by `answer`.
fn python_answers<A, T>(
    found: Vec<Vec<Option<Vec<A>>>>,
    answer: impl Fn(A) -> T,
) -> Vec<Vec<Option<Vec<T>>>> {
    let of_caller =
        |calls: Option<Vec<A>>| calls.map(|calls| calls.into_iter().map(&answer).collect());
    let of_module = |callers: Vec<_>| callers.into_iter().map(of_caller).collect();
    found.into_iter().map(of_module).collect()
}

fn python_call(
    (name, point, constructs, receiver, bound_only): PythonCallTuple,
) -> python_engine::calls::Call {
    python_engine::calls::Call {
        name,
        point,
        constructs,
        receiver: python_engine::calls::Receiver::named(&receiver),
        bound_only,
    }
}

fn python_placed((start, end, told): PythonPlacedTuple) -> python_engine::calls::Placed {
    let told = told.map(python_told);
    python_engine::calls::Placed { start, end, told }
}

/// What a type checker says of a call: the definition's qualified name, an
/// empty one for a call that leaves the project.
fn python_told(name: String) -> python_engine::calls::Told {
    use python_engine::calls::Told;
    if name.is_empty() {
        Told::Outside
    } else {
        Told::Definition(name)
    }
}

fn python_reach((name, reached): (String, python_engine::calls::Reached)) -> PythonReachTuple {
    let callees = reached.callees.into_iter().map(|callee| {
        let found = Some((callee.label, callee.qualified_name));
        python_callee((found, callee.verdict))
    });
    let missed = reached.missed;
    let factory = reached.factory;
    (
        name,
        callees.collect(),
        missed.map(|missed| (missed.receivers, missed.is_incomplete)),
        factory.map(|factory| (factory.qualified_name, factory.is_exact)),
    )
}

/// An edge as Python writes it: its type, the label and the name of what it
/// leads to, and its properties.
type PythonEdgeTuple<'py> = (&'static str, String, String, Bound<'py, PyDict>);

/// What a caller writes (`calls::Written`).
type PythonWrittenTuple<'py> = (String, String, Vec<PythonEdgeTuple<'py>>);

fn python_edge(py: Python<'_>, edge: python_engine::calls::Edge) -> PyResult<PythonEdgeTuple<'_>> {
    let properties = edge_properties(py, &edge.properties)?;
    Ok((edge.rel_type, edge.label, edge.target, properties))
}

fn python_callee((found, verdict): python_engine::calls::Answer) -> PythonCalleeTuple {
    let label = verdict.label();
    let nearest = match verdict {
        python_engine::calls::Verdict::NameMatch { nearest, count } => Some((nearest, count)),
        _ => None,
    };
    (found, label, nearest)
}

/// Where a repository keeps its Python packages (see `py::resolve::Layout`):
/// whether the root is one, whether it holds a folder of the project's name,
/// and the source roots, `(import prefix, dotted folder)`, by the first part
/// of the names they answer for.
type PythonLayoutTuple = (bool, bool, HashMap<String, Vec<(String, String)>>);

/// What a Python module's imports bind (see `py::bindings::ImportTables`):
/// each name and its target, the names in the order they were bound last
/// where that is another one, the site of each name's last import, every
/// target of a name bound to two, the names bound under an `if` or a `try`,
/// and the IMPORTS edges, each what it leads to with its site: where it
/// stands, the alias, the name it takes and why it does not run with the
/// module.
type PythonBindingsTuple = (
    Vec<(String, String)>,
    Option<Vec<String>>,
    Vec<PythonEdgeSiteTuple>,
    Vec<(String, BTreeSet<String>)>,
    BTreeSet<String>,
    Vec<(String, PythonEdgeSiteTuple)>,
);

type PythonEdgeSiteTuple = (
    SiteTuple,
    Option<String>,
    Option<String>,
    Option<&'static str>,
);

fn python_file(
    py: Python<'_>,
    file: python_engine::PythonFile,
    relationships: Vec<Relationship>,
) -> PyResult<PythonFileTuple<'_>> {
    let rows = file.rows.iter().map(|row| node_row(py, row));
    let relationships = relationships.iter().map(|row| relationship_tuple(py, row));
    let members = file.members.iter().map(|member| node_row(py, &member.row));
    let pending = (
        pending_facts(py, &file.pending.type_facts)?,
        pending_types(&file.pending.parameter_types),
        pending_types(&file.pending.field_types),
    )
        .into_pyobject(py)?;
    Ok((
        file.path,
        file.module_qn,
        file.digest,
        rows.collect::<PyResult<_>>()?,
        file.exported,
        file.imports.into_iter().map(python_import).collect(),
        python_bindings(file.bindings),
        file.runtime.map(python_runtime),
        relationships.collect::<PyResult<_>>()?,
        members.collect::<PyResult<_>>()?,
        pending,
        (file.folded, file.invoked),
    ))
}

fn python_bindings(tables: python_engine::bindings::ImportTables) -> PythonBindingsTuple {
    let site = |site: python_engine::bindings::EdgeSite| {
        let scope = site.scope.map(|scope| scope.value());
        (site.at, site.alias, site.imported, scope)
    };
    let edges = tables.edges.into_iter();
    (
        tables.mapping,
        tables.order,
        tables.sites.into_iter().map(site).collect(),
        tables.rebinds,
        tables.conditional,
        edges.map(|(target, held)| (target, site(held))).collect(),
    )
}

/// What a name holds once its module has run (see `py::runtime::Value`): a
/// target, or the number of a late read; neither where it is not known.
type PythonValueTuple = (Option<String>, Option<usize>);
type PythonPathTuple = Vec<(String, PythonValueTuple)>;
/// What a Python module's names hold once it has run (see
/// `py::runtime::RuntimeExports`): the names on each way through it, and the
/// late reads, each what was bound then, the name read and the attribute.
type PythonRuntimeTuple = (
    Vec<PythonPathTuple>,
    Vec<(PythonPathTuple, String, Option<String>)>,
);

fn python_runtime(exports: python_engine::runtime::RuntimeExports) -> PythonRuntimeTuple {
    let value = |value| match value {
        python_engine::runtime::Value::Unknown => (None, None),
        python_engine::runtime::Value::Target(target) => (Some(target), None),
        python_engine::runtime::Value::Late(late) => (None, Some(late)),
    };
    let path = |path: Vec<(String, python_engine::runtime::Value)>| -> PythonPathTuple {
        let bound = path.into_iter();
        bound.map(|(name, held)| (name, value(held))).collect()
    };
    let late = exports.late.into_iter();
    (
        exports.paths.into_iter().map(path).collect(),
        late.map(|late| (path(late.among), late.name, late.attribute))
            .collect(),
    )
}

/// One import statement of a Python file (see `py::imports`): where it
/// stands, why it does not run when the module is imported, whether an `if`
/// or a `try` decides if it runs, and what it takes from where: the dots and
/// the name of a `from` import's module, None for an `import`, each name as
/// `(written, local)`, no local for a module imported without an alias, and
/// whether it takes every name.
type PythonImportTuple = (
    SiteTuple,
    Option<&'static str>,
    bool,
    Option<(usize, String)>,
    Vec<(String, Option<String>)>,
    bool,
);

fn python_import(statement: python_engine::imports::ImportStatement) -> PythonImportTuple {
    let (module, names, star) = match statement.written {
        python_engine::imports::Written::Modules(modules) => (None, modules, false),
        python_engine::imports::Written::From {
            dots,
            module,
            items,
            star,
        } => {
            let names = items.into_iter().map(|item| (item.name, Some(item.local)));
            (Some((dots, module)), names.collect(), star)
        }
    };
    (
        statement.site,
        statement.scope.map(|scope| scope.value()),
        statement.conditional,
        module,
        names,
        star,
    )
}

/// Where a node is written: start line, column, end line, column.
type SiteTuple = (usize, usize, usize, usize);

/// The module extras' tables (see `js_ts::extras::Extras`): the direct
/// export, what an invoked one calls at load, and the ESM default export.
type JsTsExtrasTuple = (Option<String>, Vec<(&'static str, String)>, Option<String>);

/// One class's parents (see `js_ts::parents::ClassParents`): its name and
/// label, whether its `extends` append, and its `extends` and `implements`
/// as `(written, site, what the module's imports bind it to)`.
type JsTsClassTuple = (
    String,
    &'static str,
    bool,
    Vec<(String, SiteTuple, Option<String>)>,
    Vec<(String, SiteTuple, Option<String>)>,
);

/// What `js_ts_resolve` answers: each request's target, the resolution's
/// hand-off lines and each file it read.
type JsTsResolution = (
    Vec<(String, bool, bool, bool)>,
    Vec<String>,
    Vec<(String, Option<String>)>,
);

/// A config's rules (see `js_ts_configs`).
type JsTsConfigRules = (
    String,
    String,
    Vec<(HeldText, HeldText, bool)>,
    bool,
    Option<HeldText>,
    Vec<HeldText>,
);

/// What `js_ts_configs` answers.
type JsTsConfigs = (
    Vec<JsTsConfigRules>,
    BTreeMap<String, String>,
    BTreeMap<String, String>,
    Vec<String>,
    bool,
    Vec<(&'static str, PathBuf, String)>,
);

/// The JS/TS sections' names (see `JS_TS_INDEX_NAMES`).
type JsTsIndexNames = (
    &'static str,
    Vec<(&'static str, &'static str)>,
    Vec<(&'static str, &'static str)>,
    Vec<(&'static str, &'static str)>,
);

/// A name another language holds under a JS/TS module's name, as it
/// crosses from Python (see `js_ts_index`).
type JsTsHeldName = (String, String, usize, usize, Option<String>, Option<String>);

/// What the TypeScript compiler answered, as it crosses from Python
/// (`JsTsCompilerLinks`; see `js_ts_index`).
type JsTsCompilerLinks = (
    Vec<(String, String, bool, String, bool)>,
    Vec<(String, usize, usize, Vec<String>)>,
);

/// The compiler's answers as the resolution and the fold look them up.
fn compiler_links(
    (imports, bases): JsTsCompilerLinks,
) -> (js_ts_resolve::Answered, js_ts_fold::CompilerBases) {
    let answered = imports
        .into_iter()
        .map(|(path, specifier, require, module_qn, is_package)| {
            let request = js_ts_imports::Request { specifier, require };
            ((path, request), (module_qn, is_package))
        })
        .collect();
    let mut named = js_ts_fold::CompilerBases::new();
    for (path, line, column, names) in bases {
        named.entry(path).or_default().insert((line, column), names);
    }
    (answered, named)
}

/// The fold registry's label Python spells `name`, if it is one.
fn registry_label(name: &str) -> Option<merge::Label> {
    [
        merge::Label::Function,
        merge::Label::Method,
        merge::Label::Class,
        merge::Label::Interface,
        merge::Label::Type,
        merge::Label::Enum,
    ]
    .into_iter()
    .find(|label| label.name() == name)
}

/// One file the fold folded, as it crosses to Python (see `js_ts_index`).
type JsTsFoldedTuple<'py> = (
    String,
    JsTsFileTuple<'py>,
    Vec<(Vec<String>, Vec<String>)>,
    Vec<(String, String, &'static str)>,
    Vec<String>,
    Option<Vec<usize>>,
    bool,
    Vec<(String, String, Option<usize>, SiteTuple)>,
    usize,
    String,
);

/// What `JS_TS_DEFINITION_FACT_NAMES` holds (see there).
type JsTsFactNames = (
    Vec<(&'static str, &'static str)>,
    Vec<&'static str>,
    Vec<char>,
    Vec<(&'static str, &'static str)>,
    Vec<&'static str>,
);

/// One JS/TS file's rows as they cross to Python (see `js_ts_index`).
type JsTsRowsTuple<'py> = (
    String,
    Vec<NodeRowTuple<'py>>,
    Vec<NodeRowTuple<'py>>,
    Vec<RelationshipTuple<'py>>,
    Bound<'py, PyTuple>,
);

/// An IMPORTS entry as it crosses to Python (see `js_ts_index`).
type JsTsImportTuple = (
    String,
    Option<((usize, usize, usize, usize), Option<String>, Option<String>)>,
);

fn js_ts_rows_tuple(py: Python<'_>, found: js_ts_rows::FileRows) -> PyResult<JsTsRowsTuple<'_>> {
    let rows = |rows: &[NodeRow]| {
        rows.iter()
            .map(|row| node_row(py, row))
            .collect::<PyResult<Vec<_>>>()
    };
    let pending = &found.pending;
    let imports: Vec<JsTsImportTuple> = pending
        .imports
        .iter()
        .map(|import| {
            (
                import.full_name.clone(),
                import
                    .site
                    .as_ref()
                    .map(|site| (site.site, site.alias.clone(), site.imported.clone())),
            )
        })
        .collect();
    let facts = (
        found.language.as_str(),
        found.module_qn.as_str(),
        pending_facts(py, &pending.type_facts)?,
        pending_types(&pending.parameter_types),
        pending_types(&pending.field_types),
        imports,
    )
        .into_pyobject(py)?;
    Ok((
        found.path.clone(),
        rows(&found.nodes)?,
        rows(&found.updates)?,
        found
            .relationships
            .into_iter()
            .map(|row| relationship_tuple(py, &row))
            .collect::<PyResult<Vec<_>>>()?,
        facts,
    ))
}

/// What the walks of a project's JS/TS files read of the functions one hands
/// to another, held for the next run of the same updater, which walks the
/// files it re-parses alone (`Engine.js_ts_file_edges`).
#[pyclass(frozen, name = "JsTsFlows", module = "cgr_graph_rs")]
pub struct PyJsTsFlows {
    flows: Flows,
}

/// The JS/TS files `js_ts_read_ahead` read, held for `js_ts_index` to fold,
/// with the bytes the run read itself and what the disk said of the files'
/// specifiers. The first fold takes what was read; one after it, as when the
/// first was interrupted, reads the files again.
#[pyclass(frozen, name = "JsTsRead", module = "cgr_graph_rs")]
pub struct PyJsTsRead {
    root: PathBuf,
    project_name: String,
    groups: js_ts_facts::Groups,
    sources: Arc<js_ts::Sources>,
    resolver: Arc<js_ts_resolve::Resolver>,
    held: Mutex<Option<js_ts::Prepared>>,
}

impl PyJsTsRead {
    /// Whether the files were read for the project a fold is asked for and
    /// for its member groups.
    fn covers(&self, root: &Path, project_name: &str, groups: &js_ts_facts::Groups) -> bool {
        self.root == root && self.project_name == project_name && self.groups == *groups
    }

    fn taken(&self) -> Option<js_ts::Prepared> {
        self.held.lock().ok()?.take()
    }
}

/// The bytes the run read, as the engine reads them in the disk's place.
fn held_sources(sources: HashMap<String, PyBackedBytes>) -> js_ts::Sources {
    sources
        .into_iter()
        .map(|(path, held)| (path, Arc::new(held) as js_ts::HeldBytes))
        .collect()
}

/// What Python files were read for, which decides what was read of them: the
/// project, where it keeps its packages, whether the methods of local classes
/// were left out, and the member groups.
#[derive(PartialEq, Eq)]
struct PythonReadFor {
    root: PathBuf,
    project_name: String,
    layout: python_engine::resolve::Layout,
    no_local_methods: bool,
    groups: js_ts_facts::Groups,
}

/// The Python files `python_read_ahead` read, held for `python_index` to
/// fold, with the bytes the run read itself. The first fold takes what was
/// read; one after it, as when the first was interrupted, reads the files
/// again.
#[pyclass(frozen, name = "PythonRead", module = "cgr_graph_rs")]
pub struct PyPythonRead {
    of: PythonReadFor,
    sources: Arc<js_ts::Sources>,
    held: Mutex<Option<python_engine::fold::Prepared>>,
}

impl PyPythonRead {
    fn taken(&self) -> Option<python_engine::fold::Prepared> {
        self.held.lock().ok()?.take()
    }
}

/// Raised for a fold given files read for something else (`PythonReadFor`).
const PYTHON_READ_NOT_COVERED: &str =
    "the Python files read ahead were read for another project, layout or member groups";

/// One file's definitions, as `python_read_ahead` hands them.
type PythonSlots = (
    String,
    String,
    String,
    Vec<PythonSlot>,
    Vec<(String, (usize, usize))>,
    Vec<String>,
);
type PythonSlot = (String, String, &'static str, usize, usize, Option<usize>);

fn python_slots(read: &python_engine::fold::Unnamed) -> PythonSlots {
    let (file, extracted) = (&read.file, &read.extracted);
    let registrations = extracted.registrations.iter();
    let slots = registrations.map(|registration| {
        let (line, column) = registration.start;
        let class = match registration.containment {
            python_engine::extract::Containment::Member(class) => Some(class),
            _ => None,
        };
        (
            registration.below.clone(),
            registration.name.clone(),
            registration.label.name(),
            line,
            column,
            class,
        )
    });
    (
        file.path.clone(),
        file.digest.clone(),
        file.module_qn.clone(),
        slots.collect(),
        extracted
            .reserved
            .iter()
            .map(|(name, start)| (name.clone(), *start))
            .collect(),
        extracted.cut_names.clone(),
    )
}

/// Raised for a fold given files read for another project or for other member
/// groups.
const JS_TS_READ_NOT_COVERED: &str =
    "the JS/TS files read ahead were read for another project or other member groups";

/// One file's definitions, as `js_ts_read_ahead` hands them.
type JsTsSlots = (
    String,
    String,
    String,
    Vec<JsTsSlot>,
    Vec<JsTsLocation>,
    Vec<String>,
);
type JsTsSlot = (String, String, String, &'static str, bool, usize, usize);

fn js_ts_slots(file: &js_ts_fold::Read) -> JsTsSlots {
    let registrations = file.extracted.registrations.iter().enumerate();
    let slots = registrations.map(|(at, registration)| {
        (
            registration.natural.clone(),
            registration.qualified_name.clone(),
            js_ts_fold::simple_name(&file.extracted, at, registration),
            registration.kind.label(),
            registration.typed,
            registration.line,
            registration.column,
        )
    });
    (
        file.path.clone(),
        file.digest.clone(),
        file.module_qn.clone(),
        slots.collect(),
        js_ts_placed(&file.extracted.locations),
        file.extracted.cut_names.clone(),
    )
}

/// What the fold leaves for the run's JS/TS call pass, held until the engine
/// is asked with it (`Engine.js_ts_local_types`).
#[pyclass(frozen, name = "JsTsLinked", module = "cgr_graph_rs")]
pub struct PyJsTsLinked {
    linked: js_ts_view::Linked,
}

#[pymethods]
impl PyJsTsLinked {
    /// The modules an import written with its extension names that no file
    /// stands for (`ImportProcessor._js_missing_file_modules`), by which the
    /// run tells that a file was made or deleted since its own import pass.
    fn missing_modules(&self) -> HashSet<String> {
        self.linked.missing.clone()
    }

    /// What Python's passes record of JS/TS's definitions besides the
    /// registry, for the run's own tables: `(locations, marks, object
    /// bindings, private, same definitions, invoked parameters)`.
    /// `locations` holds each module's functions and methods, `(module,
    /// [(line, column, label, qualified name, class or None, named)])`;
    /// `marks` each mark's definitions by the mark's name
    /// (`js_ts_view::Marks`); `object bindings` `(member, binding, key)`;
    /// `private` the definitions their modules do not export; `same
    /// definitions` each two names of one function; and `invoked parameters`
    /// each function's, by name with its place.
    fn js_ts_tables(&self) -> JsTsTables {
        let tables = &self.linked.modules;
        let locations = tables.locations.iter();
        let locations = locations.map(|(module_qn, held)| (module_qn.clone(), js_ts_placed(held)));
        let pairs = tables.same_definitions.iter().flat_map(|(one, others)| {
            let later = others.iter().filter(move |other| one < other);
            later.map(move |other| (one.clone(), other.clone()))
        });
        (
            locations.collect(),
            marked(&tables.marks),
            tables.object_bindings.triples(),
            self.linked.private.iter().cloned().collect(),
            pairs.collect(),
            tables
                .callable_params
                .iter()
                .map(|(qn, params)| (qn.clone(), params.clone()))
                .collect(),
        )
    }
}

/// Where a function or method starts and what is registered there (see
/// `js_ts_tables`).
type JsTsLocation = (usize, usize, &'static str, String, Option<String>, bool);

/// What `js_ts_tables` answers.
type JsTsTables = (
    Vec<(String, Vec<JsTsLocation>)>,
    Vec<(&'static str, Vec<String>)>,
    Vec<(String, String, String)>,
    Vec<String>,
    Vec<(String, String)>,
    Vec<(String, Vec<(String, usize)>)>,
);

fn js_ts_placed(held: &HashMap<js_ts_extract::Span, js_ts_extract::Location>) -> Vec<JsTsLocation> {
    let mut placed: Vec<JsTsLocation> = held
        .iter()
        .map(|((line, column), found)| {
            (
                *line,
                *column,
                found.kind.label(),
                found.qualified_name.clone(),
                found.container.clone(),
                found.is_named,
            )
        })
        .collect();
    placed.sort_unstable();
    placed
}

/// The definitions of each mark, by the mark's name.
fn marked(marks: &HashMap<String, js_ts_view::Marks>) -> Vec<(&'static str, Vec<String>)> {
    type Mark = (&'static str, fn(&js_ts_view::Marks) -> bool);
    const MARKS: [Mark; 6] = [
        ("getter", |marks| marks.is_getter),
        ("setter", |marks| marks.is_setter),
        ("static", |marks| marks.is_static),
        ("abstract", |marks| marks.is_abstract),
        ("object_member", |marks| marks.is_object_member),
        ("body_scoped", |marks| marks.is_body_scoped),
    ];
    MARKS
        .into_iter()
        .map(|(name, has)| {
            let held = marks.iter().filter(|(_, marks)| has(marks));
            (name, held.map(|(qn, _)| qn.clone()).collect())
        })
        .collect()
}

/// A caller's variables' types, and where they hold another (see
/// `js_ts_local_types`).
type JsTsLocalTypes = (HashMap<String, String>, Vec<SpanBinding>);

/// A caller whose accessors are asked for, as it crosses from Python (see
/// `js_ts_accessor_uses`).
type RawAccessorCaller = (usize, usize, String, String, Option<String>, bool, bool);

fn accessor_caller(raw: RawAccessorCaller) -> AccessorCaller {
    let (start, end, kind, qualified_name, class_context, include_root, is_typed) = raw;
    AccessorCaller {
        node: (start, end, kind),
        qualified_name,
        class_context,
        include_root,
        is_typed,
    }
}

/// An access that runs an accessor (see `js_ts_accessor_uses`).
type JsTsAccessorUse = (usize, usize, &'static str, String, bool);

/// A name asked for as it crosses from Python (see `js_ts_resolved_names`):
/// the name, the types of the variables its caller sees, the class it is a
/// member of, its qualified name and its node, the byte the call starts at,
/// what it is made on (`cs.CallReceiver`), whether the declarations bare
/// names are bound to count, and whether the name is a JSX tag's.
type RawNameQuery = (
    String,
    HashMap<String, String>,
    Option<String>,
    Option<String>,
    Option<CallerNode>,
    Option<usize>,
    String,
    bool,
    bool,
);

fn name_query(raw: RawNameQuery) -> NameQuery {
    let (name, types, class_context, caller, node, point, receiver, binds_bare, is_tag) = raw;
    let named = |name: Option<String>| name.filter(|name| !name.is_empty());
    NameQuery {
        name,
        types,
        class_context: named(class_context),
        caller: named(caller),
        node,
        point,
        receiver: Receiver::of(&receiver),
        binds_bare,
        is_tag,
    }
}

/// What a name resolves to (see `js_ts_resolved_names`).
type JsTsResolvedName = (
    Option<(&'static str, String)>,
    &'static str,
    Option<(String, usize)>,
    Option<String>,
);

fn resolved_name(resolved: Resolved) -> JsTsResolvedName {
    let target = resolved.target.map(|(label, name)| (label.name(), name));
    let (verdict, winner) = resolved.verdict.named();
    (target, verdict, winner, resolved.bound)
}

/// A caller whose calls are asked for, as it crosses from Python (see
/// `js_ts_callees`): its node, its qualified name, the class it is a member
/// of, and its calls' nodes.
type RawCallsQuery = (CallerNode, String, Option<String>, Vec<CallerNode>);

fn calls_query(raw: RawCallsQuery) -> CallsQuery {
    let (node, qualified_name, class_context, calls) = raw;
    CallsQuery {
        node,
        qualified_name,
        class_context,
        calls,
    }
}

/// What a call calls (see `js_ts_callees`).
type JsTsCallee = (
    Option<String>,
    Option<(&'static str, String)>,
    &'static str,
    Option<(String, usize)>,
    Option<String>,
);

fn js_ts_callee(callee: Callee) -> JsTsCallee {
    let (target, verdict, winner, bound) = resolved_name(callee.resolved);
    (callee.name, target, verdict, winner, bound)
}

/// What the TypeScript compiler says of the calls, as it crosses from Python
/// (see `js_ts_call_edges`).
type RawCompilerCalls = (
    HashMap<Place, String>,
    HashMap<CallPlace, Option<(String, String)>>,
    HashMap<CallPlace, Vec<(String, String)>>,
);

fn compiler_facts((expression_types, calls, members): RawCompilerCalls) -> js_ts_view::Facts {
    // The registry's kinds hold every definition a call can name.
    let named = |(label, name): (String, String)| Some((registry_label(&label)?, name));
    js_ts_view::Facts {
        expression_types,
        calls: calls
            .into_iter()
            .map(|(place, target)| (place, target.and_then(named)))
            .collect(),
        members: members
            .into_iter()
            .map(|(place, held)| (place, held.into_iter().filter_map(named).collect()))
            .collect(),
        strings: StringCalls::default(),
    }
}

/// What a call writes (see `js_ts_call_edges`).
type JsTsCallEdges<'py> = (
    Vec<(&'static str, &'static str, String, Bound<'py, PyDict>)>,
    Vec<String>,
);

/// What each call of a caller writes, None for one whose lookup gave up.
type JsTsWritten<'py> = Vec<Option<JsTsCallEdges<'py>>>;

fn edge_properties<'py>(
    py: Python<'py>,
    properties: &[(&'static str, calls::Property)],
) -> PyResult<Bound<'py, PyDict>> {
    let held = PyDict::new(py);
    for (key, value) in properties {
        held.set_item(key, call_property(py, value)?)?;
    }
    Ok(held)
}

fn js_ts_call_edges(py: Python<'_>, written: CallEdges) -> PyResult<JsTsCallEdges<'_>> {
    let edges = written
        .edges
        .into_iter()
        .map(|edge| {
            let properties = edge_properties(py, &edge.properties)?;
            Ok((edge.rel_type, edge.label, edge.target, properties))
        })
        .collect::<PyResult<Vec<_>>>()?;
    Ok((edges, written.unresolved))
}

/// The fold's index as it crosses to Python (see `js_ts_index`).
fn js_ts_index_tuple<'py>(
    py: Python<'py>,
    index: &merge::ProjectIndex,
    files: Vec<js_ts_fold::Folded>,
    text: Option<String>,
    unreadable: Vec<String>,
    rows: Option<Vec<js_ts_rows::FileRows>>,
    reads: Vec<(String, Option<String>)>,
) -> PyResult<Bound<'py, PyTuple>> {
    let rows = rows
        .map(|rows| {
            rows.into_iter()
                .map(|found| js_ts_rows_tuple(py, found))
                .collect::<PyResult<Vec<_>>>()
        })
        .transpose()?;
    let modules: Vec<(String, String, String)> = index
        .modules
        .iter()
        .map(|(qn, module)| (qn.clone(), module.path.clone(), module.language.clone()))
        .collect();
    let registry = &index.registry;
    let definitions: Vec<(
        String,
        String,
        &'static str,
        String,
        usize,
        usize,
        Option<&'static str>,
    )> = registry
        .registered()
        .iter()
        .map(|found| {
            // None for a name another language holds, whose entry it is.
            let entry = registry
                .entry(&found.qualified_name)
                .filter(|_| !registry.is_held(&found.qualified_name))
                .map(merge::Label::name);
            (
                found.qualified_name.clone(),
                found.natural.clone(),
                found.label.name(),
                found.name.clone(),
                found.line,
                found.column,
                entry,
            )
        })
        .collect();
    let simple_names: Vec<(String, Vec<String>)> = registry
        .simple_names()
        .iter()
        .filter(|_| text.is_some())
        .map(|(name, found)| {
            let own = found
                .iter()
                .filter(|qn| !registry.is_held(qn))
                .cloned()
                .collect();
            (name.clone(), own)
        })
        .filter(|(_, found): &(String, Vec<String>)| !found.is_empty())
        .collect();
    let parents: Vec<(String, Vec<String>)> = if text.is_some() {
        index
            .parents
            .iter()
            .map(|(qn, found)| (qn.clone(), found.clone()))
            .collect()
    } else {
        Vec::new()
    };
    let folded = files
        .into_iter()
        .map(|file| {
            let extracted = file.extracted;
            let read = JsTsFile {
                path: file.path,
                digest: file.digest,
                rows: extracted.rows,
                extras: extracted.extras,
                classes: extracted.classes,
                imports: Vec::new(),
            };
            let prototypes = file
                .prototypes
                .into_iter()
                .map(|link| (link.child, link.parent, link.base_index, link.site))
                .collect();
            let exports = file
                .exports
                .into_iter()
                .map(|(name, export)| (name, export.target, export.kind.name()))
                .collect();
            Ok((
                file.module_qn,
                js_ts_file_tuple(py, read, Some(file.imports))?,
                file.parents,
                exports,
                file.symbols.minted,
                extracted.folded,
                file.reread,
                prototypes,
                extracted.registrations.len(),
                file.language,
            ))
        })
        .collect::<PyResult<Vec<JsTsFoldedTuple<'py>>>>()?;
    (
        modules,
        folded,
        definitions,
        simple_names,
        parents,
        text,
        unreadable,
        rows,
        reads,
    )
        .into_pyobject(py)
}

/// A module's import tables as they cross to Python (see
/// `js_ts::imports::Imports`): the map, each binding's site `(local,
/// site, alias, imported)`, the bare and package imports, the locals
/// destructured from a module's object, the imports that bind no local name
/// `(target, site, alias, imported)`, the unresolved specifiers, the edges
/// the missing patterns defer, and each `import(...)` by the byte it starts
/// at, with the module it loads or None.
type JsTsImportsTuple = (
    Vec<(String, String)>,
    Vec<(String, SiteTuple, Option<String>, Option<String>)>,
    Vec<String>,
    Vec<String>,
    Vec<String>,
    Vec<(String, SiteTuple, Option<String>, Option<String>)>,
    Vec<String>,
    Vec<String>,
    Vec<(usize, Option<String>)>,
);

fn js_ts_imports_tuple(imports: js_ts_imports::Imports) -> JsTsImportsTuple {
    let named = |sites: Vec<(String, js_ts_imports::ImportSite)>| {
        sites
            .into_iter()
            .map(|(name, site)| (name, site.site, site.alias, site.imported))
            .collect()
    };
    (
        imports.mapping,
        named(imports.sites),
        imports.bare,
        imports.package,
        imports.members,
        named(imports.unbound),
        imports.unresolved,
        imports.missing,
        imports.dynamic,
    )
}

/// A JS/TS file the engine read, as it crosses to Python.
fn js_ts_file_tuple(
    py: Python<'_>,
    file: JsTsFile,
    imports: Option<js_ts_imports::Imports>,
) -> PyResult<JsTsFileTuple<'_>> {
    let rows = file
        .rows
        .iter()
        .map(|row| node_row(py, row))
        .collect::<PyResult<Vec<_>>>()?;
    let extras = file.extras;
    let references = |parents: Vec<js_ts_parents::ParentRef>| {
        parents
            .into_iter()
            .map(|parent| (parent.written, parent.site, parent.imported))
            .collect()
    };
    let classes = file
        .classes
        .into_iter()
        .map(|class| {
            (
                class.qualified_name,
                class.label,
                class.append,
                references(class.extends),
                references(class.implements),
            )
        })
        .collect();
    Ok((
        file.path,
        file.digest,
        rows,
        (
            extras.direct_export,
            extras.load_calls,
            extras.default_export,
        ),
        classes,
        imports.map(js_ts_imports_tuple),
    ))
}

/// One node row as it crosses to Python: its label, its qualified name and
/// its properties.
type NodeRowTuple<'py> = (&'static str, String, Vec<(&'static str, Bound<'py, PyAny>)>);

/// A Go file as the callable-flow closure reads it, `FlowScan`'s fields in
/// order: each function as `(name, parameters, invoked, forwards,
/// returned)`, each forward as `(callee, position, keyword, parameter)`;
/// the type names; the factories; each handed argument as `(callee,
/// position, keyword, name)`; and the assigned locals. A forward and a
/// handed argument cross in the fields of Python's `_Forward` and
/// `_Handed`, whose keyword no Go argument has, so each is made from its
/// tuple as it is.
type FlowScanTuple = (
    Vec<FlowFunctionTuple>,
    Vec<String>,
    Vec<String>,
    Vec<(String, usize, Option<String>, Option<String>)>,
    Vec<String>,
);
type FlowFunctionTuple = (
    String,
    Vec<String>,
    Vec<usize>,
    Vec<(String, usize, Option<String>, usize)>,
    Vec<String>,
);

fn flow_scan_tuple(found: FlowScan) -> FlowScanTuple {
    (
        found
            .functions
            .into_iter()
            .map(|function| {
                (
                    function.name,
                    function.parameters,
                    function.invoked,
                    function
                        .forwards
                        .into_iter()
                        .map(|forward| (forward.callee, forward.position, None, forward.parameter))
                        .collect(),
                    function.returned,
                )
            })
            .collect(),
        found.classes,
        found.factories,
        found
            .handed
            .into_iter()
            .map(|handed| (handed.callee, handed.position, None, handed.name))
            .collect(),
        found.assigned,
    )
}

/// Go's part of a project index as it crosses to Python (see `go_index`).
fn go_index_tuple<'py>(
    py: Python<'py>,
    index: &merge::ProjectIndex,
) -> PyResult<Bound<'py, PyTuple>> {
    let go_modules: Vec<(String, String)> = index
        .modules
        .iter()
        .filter(|(_, module)| module.language == GO_LANGUAGE)
        .map(|(qn, module)| (qn.clone(), module.path.clone()))
        .collect();
    let registered: Vec<_> = index
        .registry
        .registered()
        .iter()
        .map(|entry| {
            (
                entry.qualified_name.clone(),
                entry.natural.clone(),
                entry.label.name(),
                entry.name.clone(),
                entry.line,
                entry.column,
                entry.origin.clone(),
            )
        })
        .collect();
    let imports: Vec<(String, Vec<(String, String)>)> = go_modules
        .iter()
        .filter_map(|(qn, _)| Some((qn.clone(), index.imports.get(qn)?.clone())))
        .collect();
    let methods: Vec<_> = index
        .go
        .methods
        .iter()
        .map(|(qn, spec)| {
            (
                qn.as_str(),
                &spec.signature.params,
                &spec.signature.results,
                spec.package.as_str(),
                spec.file.as_str(),
            )
        })
        .collect();
    let builds = index
        .go
        .builds
        .iter()
        .map(|(path, constraint)| Ok((path.clone(), constraint_tuple(py, constraint)?)))
        .collect::<PyResult<Vec<_>>>()?;
    let interfaces: Vec<_> = index
        .go
        .interfaces
        .iter()
        .map(|(qn, decl)| {
            (
                qn.as_str(),
                &decl.embeds,
                decl.package.as_str(),
                decl.file.as_str(),
            )
        })
        .collect();
    (
        go_modules,
        registered,
        index.parents.iter().collect::<Vec<_>>(),
        imports,
        index.go.packages.iter().collect::<Vec<_>>(),
        methods,
        index.go.return_types.iter().collect::<Vec<_>>(),
        builds,
        interfaces,
        index.go.unreadable.clone(),
    )
        .into_pyobject(py)
}

/// A row as it crosses to Python (see the module's doc).
fn row_tuple<'py>(py: Python<'py>, row: &ContainedRow) -> PyResult<Bound<'py, PyTuple>> {
    let identifier = |node: &NodeId| (node.label, node.key, node.value.clone());
    let properties = PyList::new(
        py,
        row.node
            .properties
            .iter()
            .map(|(key, value)| (*key, value.as_os_str())),
    )?;
    (
        row.node.label,
        properties,
        identifier(&row.relationship.start),
        row.relationship.rel_type,
        identifier(&row.relationship.end),
    )
        .into_pyobject(py)
}

/// A run's change-detection baseline (`engine::state::Baseline`), read
/// before the run writes its placeholder cache and handed back to
/// `Engine.changes` once the run's own scan is done.
#[pyclass(frozen, name = "ChangeBaseline", module = "cgr_graph_rs")]
pub struct PyChangeBaseline {
    baseline: state::Baseline,
}

#[pymethods]
impl PyChangeBaseline {
    /// The cache's mtime the run's files are compared against.
    #[getter]
    fn cache_mtime(&self) -> f64 {
        self.baseline.cache_mtime
    }

    /// Whether the run re-parses every file as a first build.
    #[getter]
    fn full_build(&self) -> bool {
        self.baseline.full_build
    }
}

fn sorted<'py>(py: Python<'py>, keys: &BTreeSet<String>) -> PyResult<Bound<'py, PyAny>> {
    Ok(PyList::new(py, keys)?.into_any())
}

/// The language tables module names are derived by
/// (`engine::merge::NamingRules`), passed in from the language specs and
/// `codebase_rag/constants`.
#[pyclass(frozen, name = "ModuleNaming", module = "cgr_graph_rs")]
pub struct PyModuleNaming {
    naming: merge::NamingRules,
}

#[pymethods]
impl PyModuleNaming {
    /// The tables: each `(extension, language)` as
    /// `get_language_for_extension` answers, the language families, the
    /// module extensions a stem drops whole, the prefix marking a
    /// declaration among them, the files named after their folder, and a
    /// notebook's suffix.
    #[new]
    fn new(
        languages: Vec<(String, String)>,
        families: Vec<Vec<String>>,
        module_extensions: Vec<String>,
        declaration_prefix: String,
        package_files: Vec<String>,
        notebook_suffix: String,
    ) -> Self {
        PyModuleNaming {
            naming: merge::NamingRules::new(
                languages,
                &families,
                module_extensions,
                &declaration_prefix,
                package_files,
                notebook_suffix,
            ),
        }
    }
}

/// The ignore rules over one exclude set and one unignore set
/// (`engine::ignore::IgnoreRules`). Each method answers what the
/// path_utils function of its name answers for those sets, and raises
/// `ValueError` where that function raises on a pattern pathspec refuses.
#[pyclass(frozen, name = "IgnoreRules", module = "cgr_graph_rs")]
pub struct PyIgnoreRules {
    rules: ignore::IgnoreRules,
}

#[pymethods]
impl PyIgnoreRules {
    /// The rules for `exclude` and `unignore`, any iterables of str (None
    /// for none). A pattern that cannot compile raises only when a method
    /// reaches its set, as in Python.
    #[new]
    #[pyo3(signature = (exclude = None, unignore = None))]
    fn new(
        exclude: Option<&Bound<'_, PyAny>>,
        unignore: Option<&Bound<'_, PyAny>>,
    ) -> PyResult<Self> {
        Ok(PyIgnoreRules {
            rules: ignore::IgnoreRules::new(strings(exclude)?, strings(unignore)?),
        })
    }

    /// `cs.IGNORE_PATTERNS` as the rules hold it.
    #[classattr]
    #[pyo3(name = "BUILTIN_IGNORED_DIRS")]
    fn builtin_ignored_dirs() -> Vec<&'static str> {
        ignore::BUILTIN_IGNORED_DIRS.to_vec()
    }

    /// `cs.VCS_METADATA_DIRS` as the rules hold it.
    #[classattr]
    #[pyo3(name = "VCS_METADATA_DIRS")]
    fn vcs_metadata_dirs() -> Vec<&'static str> {
        ignore::VCS_METADATA_DIRS.to_vec()
    }

    /// `cs.UNCONDITIONAL_IGNORE_SUFFIXES` as the rules hold it.
    #[classattr]
    #[pyo3(name = "UNCONDITIONAL_IGNORE_SUFFIXES")]
    fn unconditional_ignore_suffixes() -> Vec<&'static str> {
        ignore::UNCONDITIONAL_IGNORE_SUFFIXES.to_vec()
    }

    /// `cs.RESCUABLE_IGNORE_SUFFIXES` as the rules hold it.
    #[classattr]
    #[pyo3(name = "RESCUABLE_IGNORE_SUFFIXES")]
    fn rescuable_ignore_suffixes() -> Vec<&'static str> {
        ignore::RESCUABLE_IGNORE_SUFFIXES.to_vec()
    }

    /// `matches_ignore_patterns(rel_path, exclude)`.
    fn matches_exclude(&self, rel_path: Text<'_>) -> PyResult<bool> {
        self.rules.matches_exclude(&rel_path).map_err(value_error)
    }

    /// `matches_ignore_patterns(rel_path, unignore)`.
    fn matches_unignore(&self, rel_path: Text<'_>) -> PyResult<bool> {
        self.rules.matches_unignore(&rel_path).map_err(value_error)
    }

    /// `should_keep_dir(dirname, dir_prefix, exclude, unignore)`.
    fn should_keep_dir(&self, dirname: Text<'_>, dir_prefix: Text<'_>) -> PyResult<bool> {
        self.rules
            .should_keep_dir(&dirname, &dir_prefix)
            .map_err(value_error)
    }

    /// `should_skip_rel_file(rel_path, dir_parts, exclude, unignore)`.
    fn should_skip_rel_file(
        &self,
        rel_path: Text<'_>,
        dir_parts: &Bound<'_, PyAny>,
    ) -> PyResult<bool> {
        let dir_parts = strings(Some(dir_parts))?;
        self.rules
            .should_skip_rel_file(&rel_path, &dir_parts)
            .map_err(value_error)
    }

    /// `should_skip_path(root / rel_path, root, exclude, unignore, is_file)`
    /// for a path already known to resolve inside the root.
    fn should_skip_rel_path(&self, rel_path: Text<'_>, is_file: bool) -> PyResult<bool> {
        self.rules
            .should_skip_rel_path(&rel_path, is_file)
            .map_err(value_error)
    }

    /// `unignore_names_this_file(rel_path, unignore)`.
    fn unignore_names_this_file(&self, rel_path: Text<'_>) -> bool {
        self.rules.unignore_names_this_file(&rel_path)
    }

    /// `any(unignore_could_match_within(u, rel_dir) for u in unignore)`.
    fn unignore_could_match_within(&self, rel_dir: Text<'_>) -> bool {
        self.rules.unignore_could_match_within(&rel_dir)
    }

    /// `unignore_names_vcs_dir(rel_dir, unignore)`.
    fn unignore_names_vcs_dir(&self, rel_dir: Text<'_>) -> PyResult<bool> {
        self.rules
            .unignore_names_vcs_dir(&rel_dir)
            .map_err(value_error)
    }
}

/// The str items of an iterable; a lone str is refused rather than read as
/// its characters.
fn strings(values: Option<&Bound<'_, PyAny>>) -> PyResult<Vec<String>> {
    let Some(values) = values.filter(|values| !values.is_none()) else {
        return Ok(Vec::new());
    };
    if values.is_instance_of::<PyString>() {
        return Err(PyTypeError::new_err(
            "expected an iterable of str, not a str",
        ));
    }
    values
        .try_iter()?
        .map(|value| Ok(value?.extract::<Text<'_>>()?.0.into_owned()))
        .collect()
}

/// `str.encode`'s codec and error handler for a str holding a lone
/// surrogate: four bytes per code point, the surrogates kept.
const UTF_32_LE: &str = "utf-32-le";
const SURROGATEPASS: &str = "surrogatepass";
const CODE_POINT_BYTES: usize = 4;

/// A str crossing into the rules, as `ignore::string_from_code_points`
/// holds it: one char per code point, so a name with a byte that is not
/// UTF-8, which reaches Python holding a lone surrogate, is judged as
/// Python judges it rather than refused as `&str` refuses it. Every str the
/// rules take, patterns and method arguments alike, comes through here; no
/// method of theirs hands a str back. A str with no surrogate is read in place.
struct Text<'a>(Cow<'a, str>);

impl<'a> FromPyObject<'a, '_> for Text<'a> {
    type Error = PyErr;

    fn extract(obj: Borrowed<'a, '_, PyAny>) -> PyResult<Self> {
        if let Ok(text) = <&'a str as FromPyObject<'a, '_>>::extract(obj) {
            return Ok(Text(Cow::Borrowed(text)));
        }
        let text = obj.cast::<PyString>()?;
        // `str.encode` itself, so a subclass is read as the fast path reads it.
        let encoded = obj.py().get_type::<PyString>().call_method1(
            pyo3::intern!(obj.py(), "encode"),
            (text, UTF_32_LE, SURROGATEPASS),
        )?;
        let code_points = encoded
            .cast::<PyBytes>()?
            .as_bytes()
            .chunks_exact(CODE_POINT_BYTES)
            .map(|bytes| u32::from_le_bytes([bytes[0], bytes[1], bytes[2], bytes[3]]));
        ignore::string_from_code_points(code_points)
            .map(|text| Text(Cow::Owned(text)))
            .ok_or_else(|| PyValueError::new_err("a str with a number that is no code point"))
    }
}

impl std::ops::Deref for Text<'_> {
    type Target = str;

    fn deref(&self) -> &str {
        &self.0
    }
}

/// A str read from the repository's JSON handed back to Python: `Text`
/// undone, so a lone surrogate the JSON spells is that surrogate again.
struct HeldText(String);

impl<'py> IntoPyObject<'py> for HeldText {
    type Target = PyString;
    type Output = Bound<'py, PyString>;
    type Error = PyErr;

    fn into_pyobject(self, py: Python<'py>) -> PyResult<Self::Output> {
        if !ignore::holds_stand_in(&self.0) {
            return Ok(PyString::new(py, &self.0));
        }
        let encoded: Vec<u8> = ignore::code_points(&self.0)
            .flat_map(u32::to_le_bytes)
            .collect();
        let text = PyBytes::new(py, &encoded)
            .call_method1(pyo3::intern!(py, "decode"), (UTF_32_LE, SURROGATEPASS))?;
        Ok(text.cast_into::<PyString>()?)
    }
}

fn value_error(error: PatternError) -> PyErr {
    PyValueError::new_err(error.to_string())
}

/// The UTF-8 the grammar reads of a Python `source`: `source` itself where it
/// declares no other encoding, its text where the engine has the codec, and
/// None where Python's reader decides (`read::python_source`).
#[pyfunction]
fn python_source<'py>(source: &Bound<'py, PyBytes>) -> Option<Bound<'py, PyBytes>> {
    match read::python_source(source.as_bytes()) {
        PythonSource::AsItIs => Some(source.clone()),
        PythonSource::Decoded(text) => Some(PyBytes::new(source.py(), &text)),
        PythonSource::AskPython => None,
    }
}

/// The Python source of the notebook `data` (`read_notebook`), None where it
/// has none.
#[pyfunction]
fn python_notebook<'py>(data: &Bound<'py, PyBytes>) -> Option<Bound<'py, PyBytes>> {
    let is_word = |character: char| {
        let word = python_engine::Test::Alphanumeric;
        holds(word, character.encode_utf8(&mut [0; 4]))
    };
    let source = python_engine::notebook::read(data.as_bytes(), &is_word);
    source.ok().map(|source| PyBytes::new(data.py(), &source))
}

pub fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<PyEngine>()?;
    m.add_class::<PyIgnoreRules>()?;
    m.add_class::<PyChangeBaseline>()?;
    m.add_class::<PyModuleNaming>()?;
    m.add_class::<PyGoIndex>()?;
    m.add_class::<PyJsTsLinked>()?;
    m.add_class::<PyPythonLinked>()?;
    m.add_class::<PyJsTsRead>()?;
    m.add_class::<PyPythonRead>()?;
    m.add_class::<PyJsTsFlows>()?;
    m.add_class::<PyGoRead>()?;
    m.add_class::<PyGoRows>()?;
    m.add_function(wrap_pyfunction!(python_notebook, m)?)?;
    m.add_function(wrap_pyfunction!(python_source, m)?)
}
