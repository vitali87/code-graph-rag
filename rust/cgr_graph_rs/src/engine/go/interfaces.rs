//! Go interfaces as method sets (docs/reports/PHASE3_GO.md, section 3,
//! stage 6): a port of `codebase_rag/parsers/go/interfaces.py`, which the
//! link (`link`) runs over the project index.
//!
//! Nothing in a Go type names the interfaces it implements: a type
//! implements every interface whose methods it has. The satisfaction is
//! computed from the method sets alone, the methods each interface declares
//! plus those of the interfaces it embeds, against the methods each named
//! type defines. Method names and parameter and result counts are compared,
//! and a parameter or result type only where both sides name a predeclared
//! type their packages do not declare themselves: any other name may be an
//! alias of the other.
//!
//! Python's dicts keep their insertion order, and the order an interface's
//! methods are held in is the order its builds' constraints are combined
//! in, which the project index hand-off writes out. So every map here that
//! Python iterates is an insertion-ordered one (`Ordered`), filled in
//! Python's order, and every walk keeps a stack of its own: a chain of
//! thousands of embeds is valid Go.

use std::collections::{BTreeSet, HashMap, HashSet};
use std::hash::Hash;
use std::rc::Rc;
use std::sync::Arc;

use super::builds::{self, all_of, any_of, Expr};

#[cfg(test)]
mod tests;

/// Before a variadic parameter's type (`cs.LANG_ELLIPSIS`).
const ELLIPSIS: &str = "...";

/// The predeclared types (`cs.GO_PREDECLARED_TYPES`): a name of one is that
/// type wherever its package does not declare the name itself.
pub const PREDECLARED_TYPES: [&str; 19] = [
    "any",
    "bool",
    "complex64",
    "complex128",
    "error",
    "float32",
    "float64",
    "int",
    "int8",
    "int16",
    "int32",
    "int64",
    "string",
    "uint",
    "uint8",
    "uint16",
    "uint32",
    "uint64",
    "uintptr",
];

/// The predeclared aliases and the types they stand for
/// (`cs.GO_PREDECLARED_ALIASES`).
pub const PREDECLARED_ALIASES: [(&str, &str); 2] = [("byte", "uint8"), ("rune", "int32")];

/// A method of a predeclared interface: its name, parameter and result
/// types.
pub type BuiltinMethod = (
    &'static str,
    &'static [&'static str],
    &'static [&'static str],
);

/// The predeclared interfaces an interface can embed and the methods they
/// add (`cs.GO_BUILTIN_INTERFACE_METHODS`).
pub const BUILTIN_INTERFACES: [(&str, &[BuiltinMethod]); 2] =
    [("any", &[]), ("error", &[("Error", &[], &["string"])])];

/// The methods of predeclared interface `name`, or None when it is none.
pub fn builtin_interface(name: &str) -> Option<&'static [BuiltinMethod]> {
    BUILTIN_INTERFACES
        .iter()
        .find(|(builtin, _)| *builtin == name)
        .map(|(_, methods)| *methods)
}

/// A map that keeps its keys in the order they were first inserted, as a
/// Python dict does; setting a held key keeps its place.
#[derive(Debug, Clone)]
pub struct Ordered<K, V> {
    entries: Vec<(K, V)>,
    index: HashMap<K, usize>,
}

impl<K: Hash + Eq + Clone, V> Default for Ordered<K, V> {
    fn default() -> Self {
        Ordered {
            entries: Vec::new(),
            index: HashMap::new(),
        }
    }
}

impl<K: Hash + Eq + Clone, V> Ordered<K, V> {
    pub fn get(&self, key: &K) -> Option<&V> {
        self.index.get(key).map(|&at| &self.entries[at].1)
    }

    pub fn contains_key(&self, key: &K) -> bool {
        self.index.contains_key(key)
    }

    /// The value at `key`, inserted by `make` at the end when absent
    /// (`dict.setdefault`).
    pub fn entry(&mut self, key: K, make: impl FnOnce() -> V) -> &mut V {
        let at = match self.index.get(&key) {
            Some(&at) => at,
            None => {
                self.index.insert(key.clone(), self.entries.len());
                self.entries.push((key, make()));
                self.entries.len() - 1
            }
        };
        &mut self.entries[at].1
    }

    /// Where `key` stands among the keys.
    pub fn place(&self, key: &K) -> Option<usize> {
        self.index.get(key).copied()
    }

    pub fn iter(&self) -> impl Iterator<Item = (&K, &V)> {
        self.entries.iter().map(|(key, value)| (key, value))
    }

    /// The keys and their values, in order.
    pub fn into_entries(self) -> Vec<(K, V)> {
        self.entries
    }

    pub fn keys(&self) -> impl Iterator<Item = &K> {
        self.entries.iter().map(|(key, _)| key)
    }

    pub fn len(&self) -> usize {
        self.entries.len()
    }

    pub fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }

    /// Set `key` to `value`, in place when held, at the end otherwise
    /// (`dict[key] = value`).
    pub fn set(&mut self, key: K, value: V) {
        match self.index.get(&key) {
            Some(&at) => self.entries[at].1 = value,
            None => {
                self.index.insert(key.clone(), self.entries.len());
                self.entries.push((key, value));
            }
        }
    }
}

impl<K: Hash + Eq + Clone, V> FromIterator<(K, V)> for Ordered<K, V> {
    fn from_iter<I: IntoIterator<Item = (K, V)>>(entries: I) -> Self {
        let mut ordered = Ordered::default();
        for (key, value) in entries {
            ordered.set(key, value);
        }
        ordered
    }
}

/// A method's identity in a method set: (package, name). Go qualifies an
/// unexported name with the package declaring it; an exported name's
/// package is "" and plays no part.
pub type MethodKey = (String, String);

/// `method_key(name, package)`: Go exports a name that starts with an
/// upper-case letter.
pub fn method_key(name: &str, package: &str) -> MethodKey {
    let exported = name.chars().next().is_some_and(char::is_uppercase);
    let package = if exported { "" } else { package };
    (package.to_owned(), name.to_owned())
}

/// A Go method's parameter and result types as declared, one per name, and
/// the predeclared type names its package declares itself (`GoSignature`).
/// `results` is None when the declarations could not be read, which only a
/// signature read back from the graph can be.
#[derive(Debug, Clone, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub struct Signature {
    pub params: Vec<String>,
    pub results: Option<Vec<String>>,
    pub shadowed: BTreeSet<String>,
}

/// A signature, shared: method sets copy them often.
pub type Sig = Arc<Signature>;

/// Method identity -> the signature of each declaration of it, in the
/// order Python's dict holds them (`GoMethodSet`).
pub type MethodSet = Vec<(MethodKey, Vec<Sig>)>;

fn lookup<'a>(methods: &'a MethodSet, key: &MethodKey) -> Option<&'a Vec<Sig>> {
    methods
        .iter()
        .find(|(held, _)| held == key)
        .map(|(_, signatures)| signatures)
}

/// `compatible(have, want)`: whether a method of signature `have` may
/// satisfy one of `want`, false only where the two differ for certain.
pub fn compatible(have: &Signature, want: &Signature) -> bool {
    types_may_match(&have.params, &want.params, have, want)
        && match (&have.results, &want.results) {
            (Some(have_results), Some(want_results)) => {
                types_may_match(have_results, want_results, have, want)
            }
            _ => true,
        }
}

fn types_may_match(
    have_types: &[String],
    want_types: &[String],
    have: &Signature,
    want: &Signature,
) -> bool {
    have_types.len() == want_types.len()
        && have_types
            .iter()
            .zip(want_types)
            .all(|(a, b)| may_be_same(a, &have.shadowed, b, &want.shadowed))
}

fn may_be_same(
    have: &str,
    have_shadowed: &BTreeSet<String>,
    want: &str,
    want_shadowed: &BTreeSet<String>,
) -> bool {
    if have.starts_with(ELLIPSIS) != want.starts_with(ELLIPSIS) {
        return false;
    }
    let have_type = builtin(have.strip_prefix(ELLIPSIS).unwrap_or(have), have_shadowed);
    let want_type = builtin(want.strip_prefix(ELLIPSIS).unwrap_or(want), want_shadowed);
    match (have_type, want_type) {
        (Some(have_type), Some(want_type)) => have_type == want_type,
        _ => true,
    }
}

/// The predeclared type a name certainly is, or None.
fn builtin<'a>(name: &'a str, shadowed: &BTreeSet<String>) -> Option<&'a str> {
    if shadowed.contains(name) {
        return None;
    }
    let name = PREDECLARED_ALIASES
        .iter()
        .find(|(alias, _)| *alias == name)
        .map_or(name, |(_, target)| *target);
    PREDECLARED_TYPES.contains(&name).then_some(name)
}

/// `satisfies(have, wanted)`: one of `have` may be one of `wanted` (the
/// interface's one declaration of the method).
pub fn satisfies(have: &[Sig], wanted: &[Sig]) -> bool {
    have.iter()
        .any(|sig| wanted.iter().any(|want| compatible(sig, want)))
}

/// The decisions about builds one link makes, each combined constraint
/// decided once (`builds.py` memoises `_decide` the same way).
#[derive(Default)]
pub struct Decider {
    memo: HashMap<Expr, Option<bool>>,
}

impl Decider {
    /// `decide(exprs)`.
    pub fn decide<I: IntoIterator<Item = Expr>>(&mut self, exprs: I) -> Option<bool> {
        let combined = all_of(exprs);
        if combined.is_unknown() {
            return None;
        }
        if combined.is_always() || combined.is_never() {
            return Some(combined.is_always());
        }
        if let Some(&decided) = self.memo.get(&combined) {
            return decided;
        }
        let decided = builds::decide([combined.clone()]);
        self.memo.insert(combined, decided);
        decided
    }

    /// `possible(exprs)`: one build certainly satisfies them all.
    pub fn possible<I: IntoIterator<Item = Expr>>(&mut self, exprs: I) -> bool {
        self.decide(exprs) == Some(true)
    }

    /// `impossible(exprs)`: no build certainly satisfies them all.
    pub fn impossible<I: IntoIterator<Item = Expr>>(&mut self, exprs: I) -> bool {
        self.decide(exprs) == Some(false)
    }

    /// `holds_wherever(scope, claim)`.
    pub fn holds_wherever(&mut self, scope: Expr, claim: Expr) -> bool {
        let scope = builds::supported_scope(scope, &claim);
        self.impossible([scope, builds::negate(claim)])
    }
}

/// An embedded interface's complete method set past this many alternatives
/// is unknown (`_MAX_METHOD_SET_ALTERNATIVES`).
const MAX_METHOD_SET_ALTERNATIVES: usize = 64;

/// An embedded name's meanings: each interface (or predeclared name) it may
/// be, with the builds in which it is that one (`GoEmbedAlternatives`).
pub type Alternatives = Vec<(String, Expr)>;

/// An interface's complete method set in the builds `builds` admits
/// (`GoBuildSet`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct BuildSet {
    pub methods: MethodSet,
    pub builds: Expr,
}

/// Per interface, its method sets, or None when unknown; and the unknown
/// ones whose method set differs between builds in more ways than are told
/// apart (`GoFullMethodSets`).
#[derive(Debug, Default)]
pub struct FullMethodSets {
    pub sets: HashMap<String, Option<Rc<Vec<BuildSet>>>>,
    pub varying: HashSet<String>,
}

/// What a walk found for one interface: its sets, unknown, or varying past
/// what this tells apart.
#[derive(Clone)]
enum Done {
    Sets(Rc<Vec<BuildSet>>),
    Unknown,
    Varying,
}

/// A combination that varies past the cap, or rests on a decision about
/// builds that cannot be made (`_VaryingError`).
struct Varying;

/// `full_method_sets(own, embeds, files)`: each interface's complete method
/// set in each set of builds, its embedded interfaces' methods included,
/// or None when unknown. `own` is each method owner's own method set,
/// `embeds` each interface's embedded names resolved (None when one does
/// not resolve), in the order the link resolved them, and `files` each
/// interface's file's constraint.
pub fn full_method_sets(
    own: &dyn Fn(&str) -> MethodSet,
    embeds: &Ordered<String, Option<Vec<Alternatives>>>,
    files: &HashMap<String, Expr>,
    decider: &mut Decider,
) -> FullMethodSets {
    let mut walk = MethodSetWalk {
        own,
        embeds,
        files,
        done: HashMap::new(),
    };
    let mut full = FullMethodSets::default();
    for interface in embeds.keys() {
        if !walk.done.contains_key(interface) {
            walk.finish(interface, decider);
        }
        let found = match &walk.done[interface] {
            Done::Sets(sets) => Some(Rc::clone(sets)),
            Done::Unknown => None,
            Done::Varying => {
                full.varying.insert(interface.clone());
                None
            }
        };
        full.sets.insert(interface.clone(), found);
    }
    full
}

/// One pass's method sets, each interface's computed once (`_MethodSetWalk`).
struct MethodSetWalk<'a> {
    own: &'a dyn Fn(&str) -> MethodSet,
    embeds: &'a Ordered<String, Option<Vec<Alternatives>>>,
    files: &'a HashMap<String, Expr>,
    done: HashMap<String, Done>,
}

impl MethodSetWalk<'_> {
    /// Post-order from `start`, on a stack of its own: an interface's sets
    /// once each interface it embeds has its own. An embed of one on the
    /// path is a cycle Go itself rejects, skipped.
    fn finish(&mut self, start: &str, decider: &mut Decider) {
        let mut walking: HashSet<String> = HashSet::from([start.to_owned()]);
        let mut stack: Vec<(String, Vec<String>, usize)> =
            vec![(start.to_owned(), self.bases(start), 0)];
        while let Some((interface, bases, next)) = stack.last_mut() {
            let mut base = None;
            while *next < bases.len() {
                let candidate = &bases[*next];
                *next += 1;
                if !self.done.contains_key(candidate) && !walking.contains(candidate) {
                    base = Some(candidate.clone());
                    break;
                }
            }
            if let Some(base) = base {
                walking.insert(base.clone());
                let below = self.bases(&base);
                stack.push((base, below, 0));
                continue;
            }
            let interface = interface.clone();
            stack.pop();
            let found = self.walk(&interface, &walking, decider);
            self.done.insert(interface.clone(), found);
            walking.remove(&interface);
        }
    }

    /// The first-party interfaces `interface` embeds, in order.
    fn bases(&self, interface: &str) -> Vec<String> {
        self.embeds
            .get(&interface.to_owned())
            .and_then(Option::as_ref)
            .into_iter()
            .flatten()
            .flatten()
            .filter(|(base, _)| builtin_interface(base).is_none())
            .map(|(base, _)| base.clone())
            .collect()
    }

    fn walk(&self, interface: &str, seen: &HashSet<String>, decider: &mut Decider) -> Done {
        let Some(Some(written)) = self.embeds.get(&interface.to_owned()) else {
            return Done::Unknown;
        };
        let mut sets = vec![BuildSet {
            methods: (self.own)(interface),
            builds: self
                .files
                .get(interface)
                .cloned()
                .unwrap_or_else(Expr::always),
        }];
        // An embed that cannot be resolved leaves the set unknown, but the
        // rest are still combined: one varying past the cap makes it
        // varying.
        let mut resolved = true;
        for alternatives in written {
            match self.embedded(alternatives, seen) {
                Err(Varying) => return Done::Varying,
                Ok(None) => resolved = false,
                Ok(Some(options)) if options.is_empty() => {}
                Ok(Some(options)) => match combined(&sets, &options, decider) {
                    Ok(merged) => sets = merged,
                    Err(Varying) => return Done::Varying,
                },
            }
        }
        if resolved {
            Done::Sets(Rc::new(sets))
        } else {
            Done::Unknown
        }
    }

    /// Each embedded interface's sets, which the walk finished first.
    fn embedded(
        &self,
        alternatives: &Alternatives,
        seen: &HashSet<String>,
    ) -> Result<Option<Vec<BuildSet>>, Varying> {
        let mut options = Vec::new();
        let mut resolved = true;
        for (base, builds) in alternatives {
            if seen.contains(base) {
                continue;
            }
            if let Some(methods) = builtin_interface(base) {
                options.push(BuildSet {
                    methods: builtin_methods(methods),
                    builds: builds.clone(),
                });
                continue;
            }
            match &self.done[base] {
                Done::Varying => return Err(Varying),
                Done::Unknown => resolved = false,
                Done::Sets(inherited) => options.extend(inherited.iter().map(|found| BuildSet {
                    methods: found.methods.clone(),
                    builds: all_of([found.builds.clone(), builds.clone()]),
                })),
            }
        }
        Ok(resolved.then_some(options))
    }
}

/// `_combined(sets, options)`: each set with each option one build
/// compiles together; where that cannot be told, or past the cap, the
/// method set varies.
fn combined(
    sets: &[BuildSet],
    options: &[BuildSet],
    decider: &mut Decider,
) -> Result<Vec<BuildSet>, Varying> {
    let mut kept = Vec::new();
    for base in sets {
        for option in options {
            let found = merged(base, option);
            match decider.decide([found.builds.clone()]) {
                None => return Err(Varying),
                Some(true) => kept.push(found),
                Some(false) => {}
            }
        }
    }
    distinct(kept).ok_or(Varying)
}

/// `{**base.methods, **option.methods}` with both sets of builds.
fn merged(base: &BuildSet, option: &BuildSet) -> BuildSet {
    let mut methods = base.methods.clone();
    for (key, signatures) in &option.methods {
        match methods.iter_mut().find(|(held, _)| held == key) {
            Some(slot) => slot.1 = signatures.clone(),
            None => methods.push((key.clone(), signatures.clone())),
        }
    }
    BuildSet {
        methods,
        builds: all_of([base.builds.clone(), option.builds.clone()]),
    }
}

/// `_builtin_methods(name)`.
fn builtin_methods(methods: &[BuiltinMethod]) -> MethodSet {
    methods
        .iter()
        .map(|(name, params, results)| {
            (
                method_key(name, ""),
                vec![Arc::new(Signature {
                    params: params.iter().map(|param| (*param).to_owned()).collect(),
                    results: Some(results.iter().map(|result| (*result).to_owned()).collect()),
                    shadowed: BTreeSet::new(),
                })],
            )
        })
        .collect()
}

/// `_distinct(sets)`: one method set reached in several builds is one
/// alternative; past the cap, None.
fn distinct(sets: Vec<BuildSet>) -> Option<Vec<BuildSet>> {
    let mut merged: Vec<BuildSet> = Vec::new();
    let mut slots: HashMap<MethodSet, usize> = HashMap::new();
    for found in sets {
        let mut key = found.methods.clone();
        key.sort_by(|a, b| a.0.cmp(&b.0));
        match slots.get(&key) {
            Some(&at) => {
                let earlier = &mut merged[at];
                earlier.builds = any_of([earlier.builds.clone(), found.builds]);
            }
            None => {
                slots.insert(key, merged.len());
                merged.push(found);
            }
        }
    }
    (merged.len() <= MAX_METHOD_SET_ALTERNATIVES).then_some(merged)
}

/// A type's methods by identity, for the coverage test.
pub type TypeMethods<'a> = HashMap<&'a MethodKey, &'a Vec<Sig>>;

/// A type, an interface and the method set of the interface's it covers.
pub type Covered<'s> = (&'s str, &'s str, &'s BuildSet);

/// `covering(interfaces, types)`: (type, interface, method set) for each of
/// an interface's known method sets that a type's methods cover by name and
/// signature, whatever the builds; by interface, then type. `types` is in
/// Python's order, each type's methods beside it.
pub fn covering<'s>(
    interfaces: &'s HashMap<String, Option<Rc<Vec<BuildSet>>>>,
    types: &[(&'s str, TypeMethods<'s>)],
) -> Vec<Covered<'s>> {
    let by_method = definers(types);
    let by_name: HashMap<&str, usize> = types
        .iter()
        .enumerate()
        .map(|(at, (qn, _))| (*qn, at))
        .collect();
    let mut sorted: Vec<(&String, &Option<Rc<Vec<BuildSet>>>)> = interfaces.iter().collect();
    sorted.sort_by(|a, b| a.0.cmp(b.0));
    let mut found = Vec::new();
    for (interface, builds) in sorted {
        let required: Vec<&BuildSet> = builds
            .iter()
            .flat_map(|sets| sets.iter())
            .filter(|set| !set.methods.is_empty())
            .collect();
        for type_qn in candidates(&required, &by_method, types) {
            if type_qn == interface {
                continue;
            }
            let methods = &types[by_name[type_qn]].1;
            for set in &required {
                if covers(methods, &set.methods) {
                    found.push((type_qn, interface.as_str(), *set));
                }
            }
        }
    }
    found
}

/// Per method, the types defining it, by their place in `types`.
fn definers<'s>(types: &[(&'s str, TypeMethods<'s>)]) -> HashMap<&'s MethodKey, Vec<usize>> {
    let mut by_method: HashMap<&MethodKey, Vec<usize>> = HashMap::new();
    for (at, (_, methods)) in types.iter().enumerate() {
        for key in methods.keys() {
            by_method.entry(key).or_default().push(at);
        }
    }
    by_method
}

/// `_candidates`: the types worth asking whether they cover one of
/// `required`'s method sets.
fn candidates<'s>(
    required: &[&BuildSet],
    by_method: &HashMap<&MethodKey, Vec<usize>>,
    types: &[(&'s str, TypeMethods<'s>)],
) -> BTreeSet<&'s str> {
    // Only a type defining every method of a build can cover it; start from
    // the rarest method so a common one like `String` does not bring in
    // every unrelated type (#3823).
    required
        .iter()
        .filter_map(|set| {
            set.methods
                .iter()
                .map(|(key, _)| key)
                .min_by_key(|key| (by_method.get(key).map_or(0, Vec::len), *key))
        })
        .flat_map(|key| by_method.get(key).into_iter().flatten())
        .map(|&at| types[at].0)
        .collect()
}

fn covers(methods: &TypeMethods<'_>, required: &MethodSet) -> bool {
    required.iter().all(|(key, wanted)| {
        satisfies(
            methods.get(key).map_or(&[][..], |signatures| signatures),
            wanted,
        )
    })
}

/// Per method, a declaration of it for each set of builds it holds in
/// (`_Declarations`), shared between the interfaces that pass it on.
type Declarations = Rc<Ordered<MethodKey, Vec<(String, Expr)>>>;

/// The declarations joined so far, as a union-find, and the links that
/// joined them: one per join, never one between two already joined
/// (`_Joined`).
#[derive(Default)]
struct Joined {
    parent: HashMap<String, String>,
    links: Vec<(String, String)>,
}

impl Joined {
    fn root(&mut self, qn: &str) -> String {
        let mut qn = qn.to_owned();
        while let Some(parent) = self.parent.get(&qn).cloned() {
            if parent == qn {
                break;
            }
            let grandparent = self.parent.get(&parent).cloned().unwrap_or(parent.clone());
            self.parent.insert(qn.clone(), grandparent);
            qn = parent;
        }
        qn
    }

    fn join(&mut self, first: &str, second: &str) {
        let roots = (self.root(first), self.root(second));
        if roots.0 != roots.1 {
            self.parent.insert(roots.0, roots.1);
            self.links.push((first.to_owned(), second.to_owned()));
        }
    }
}

/// `embedded_method_links(own, bases, files)`: links that join the
/// declarations one interface's method set holds of one method in one
/// build, each set of them joined as a tree. `own` holds each interface's
/// method qn per method, `bases` every interface each one may embed, and
/// `files` each one's file constraint.
pub fn embedded_method_links(
    own: &Ordered<String, Vec<(MethodKey, String)>>,
    bases: &Ordered<String, Vec<String>>,
    files: &HashMap<String, Expr>,
    decider: &mut Decider,
) -> Vec<(String, String)> {
    let mut counts: HashMap<&MethodKey, usize> = HashMap::new();
    for (_, declared) in own.iter() {
        for (key, _) in declared {
            *counts.entry(key).or_default() += 1;
        }
    }
    let mut joined = Joined::default();
    let mut nearest: HashMap<String, Declarations> = HashMap::new();
    let interfaces: BTreeSet<&String> = own.keys().chain(bases.keys()).collect();
    for interface in embedded_first(bases, interfaces) {
        let scope = files.get(&interface).cloned().unwrap_or_else(Expr::always);
        let declared: Vec<(MethodKey, String)> = own
            .get(&interface)
            .into_iter()
            .flatten()
            .filter(|(key, _)| counts.get(key).copied().unwrap_or(0) > 1)
            .cloned()
            .collect();
        let found: Vec<Declarations> = bases
            .get(&interface)
            .into_iter()
            .flatten()
            .filter_map(|base| nearest.get(base))
            .map(|held| within(held, &scope, decider))
            .collect();
        let inherited = merged_declarations(found, &declared, &mut joined, decider);
        for (key, method_qn) in &declared {
            for (other, _) in inherited.get(key).into_iter().flatten() {
                joined.join(method_qn, other);
            }
        }
        let passed = if declared.is_empty() {
            inherited
        } else {
            let mut passed: Ordered<MethodKey, Vec<(String, Expr)>> = (*inherited).clone();
            for (key, method_qn) in declared {
                passed.set(key, vec![(method_qn, scope.clone())]);
            }
            Rc::new(passed)
        };
        nearest.insert(interface, passed);
    }
    joined.links
}

/// `_embedded_first(bases, interfaces)`: post-order on a stack of its own;
/// an embed of an interface on the current path is a cycle Go rejects, and
/// is skipped.
fn embedded_first(
    bases: &Ordered<String, Vec<String>>,
    interfaces: BTreeSet<&String>,
) -> Vec<String> {
    let none: Vec<String> = Vec::new();
    let below = |interface: &str| bases.get(&interface.to_owned()).unwrap_or(&none);
    let mut done: HashSet<String> = HashSet::new();
    let mut order = Vec::new();
    for start in interfaces {
        if done.contains(start) {
            continue;
        }
        let mut walking: HashSet<String> = HashSet::from([start.clone()]);
        let mut stack: Vec<(String, usize)> = vec![(start.clone(), 0)];
        while let Some((interface, next)) = stack.last_mut() {
            let pending = below(interface);
            let mut base = None;
            while *next < pending.len() {
                let candidate = &pending[*next];
                *next += 1;
                if !done.contains(candidate) && !walking.contains(candidate) {
                    base = Some(candidate.clone());
                    break;
                }
            }
            if let Some(base) = base {
                walking.insert(base.clone());
                stack.push((base, 0));
                continue;
            }
            let interface = interface.clone();
            stack.pop();
            walking.remove(&interface);
            done.insert(interface.clone());
            order.push(interface);
        }
    }
    order
}

/// `_within(found, scope)`: what an embed holds, seen from an interface
/// whose file only `scope`'s builds compile.
fn within(found: &Declarations, scope: &Expr, decider: &mut Decider) -> Declarations {
    if scope.is_always() {
        return Rc::clone(found);
    }
    let mut kept: Ordered<MethodKey, Vec<(String, Expr)>> = Ordered::default();
    for (key, declarations) in found.iter() {
        let held: Vec<(String, Expr)> = declarations
            .iter()
            .map(|(qn, builds)| (qn.clone(), all_of([scope.clone(), builds.clone()])))
            .filter(|(_, builds)| decider.decide([builds.clone()]) != Some(false))
            .collect();
        if !held.is_empty() {
            kept.set(key.clone(), held);
        }
    }
    Rc::new(kept)
}

/// `_merged_declarations(found, declared, joined)`: what every embed holds,
/// one declaration per method and set of builds.
fn merged_declarations(
    found: Vec<Declarations>,
    declared: &[(MethodKey, String)],
    joined: &mut Joined,
    decider: &mut Decider,
) -> Declarations {
    if found.len() < 2 {
        return found.into_iter().next().unwrap_or_default();
    }
    let merged = by_builds(&found, joined, decider);
    for (key, kept) in merged.iter() {
        if !declared.iter().any(|(own, _)| own == key) {
            join_across_builds(kept, joined, decider);
        }
    }
    Rc::new(
        merged
            .iter()
            .map(|(key, kept)| {
                (
                    key.clone(),
                    kept.iter()
                        .map(|(builds, qn)| (qn.clone(), builds.clone()))
                        .collect(),
                )
            })
            .collect(),
    )
}

/// `_by_builds(found, joined)`: per method, the first declaration under
/// each set of builds; another the same builds hold is joined to it.
fn by_builds(
    found: &[Declarations],
    joined: &mut Joined,
    decider: &mut Decider,
) -> Ordered<MethodKey, Vec<(Expr, String)>> {
    let mut merged: Ordered<MethodKey, Vec<(Expr, String)>> = Ordered::default();
    for each in found {
        for (key, declarations) in each.iter() {
            let kept = merged.entry(key.clone(), Vec::new);
            for (qn, builds) in declarations {
                let first = match kept.iter().find(|(held, _)| held == builds) {
                    Some((_, first)) => first.clone(),
                    None => {
                        kept.push((builds.clone(), qn.clone()));
                        qn.clone()
                    }
                };
                if first != *qn && decider.decide([builds.clone()]) != Some(false) {
                    joined.join(&first, qn);
                }
            }
        }
    }
    merged
}

/// `_join_across_builds(kept, joined)`: two declarations under different
/// builds are joined if one build may hold both and nothing joined them
/// yet; an undecided constraint joins.
fn join_across_builds(kept: &[(Expr, String)], joined: &mut Joined, decider: &mut Decider) {
    for (index, (builds, qn)) in kept.iter().enumerate() {
        for (before, earlier) in &kept[..index] {
            if joined.root(earlier) != joined.root(qn)
                && decider.decide([before.clone(), builds.clone()]) != Some(false)
            {
                joined.join(earlier, qn);
            }
        }
    }
}

/// `lookup` for the link: an interface's or type's declared signatures of
/// `key`.
pub fn declared<'a>(methods: &'a MethodSet, key: &MethodKey) -> Option<&'a Vec<Sig>> {
    lookup(methods, key)
}
