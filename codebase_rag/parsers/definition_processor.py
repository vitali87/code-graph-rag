from __future__ import annotations

from collections.abc import Callable, Mapping
from pathlib import Path
from typing import TYPE_CHECKING

from loguru import logger
from tree_sitter import QueryCursor

from .. import constants as cs
from ..language_spec import (
    has_other_language_sibling,
    own_extension_module_qn,
    parser_extension,
)
from ..parser_loader import COMBINED_FUNC_CLASS_IMPORT_QUERIES
from ..types_defs import (
    ASTNode,
    CppDefinitionSpan,
    CSharpCallShape,
    CSharpGenericShape,
    DeferredCppInherit,
    DeferredInherit,
    DeferredLeanInstance,
    FunctionLocations,
    FunctionRegistryTrieProtocol,
    FunctionSpanKey,
    JsTsModuleTables,
    PendingTypeFact,
    PropertyDict,
    RustTraitImpl,
    SimpleNameLookup,
)
from ..utils.path_utils import (
    base_module_qn,
    cached_relative_path,
    cached_resolve_posix,
    declaration_extension,
    has_implementation_sibling,
)
from ..utils.source_encoding import grammar_bytes
from .class_ingest import ClassIngestMixin
from .constant_nodes import PendingConstantType, emit_declared_constants
from .cpp import CppTypeInferenceEngine
from .cpp.preproc_recovery import parse_with_preproc_recovery
from .csharp_frontend import CallSiteKey
from .definition_docstring import extract_definition_docstring
from .dependency_parser import read_manifest
from .field_nodes import PendingFieldType
from .frontends.protocol import ImplementsPair, ResolvedCallSite
from .function_ingest import FunctionIngestMixin
from .generated import generated_props
from .go import utils as go_utils
from .go.builds import Expr, GoBuilds
from .go.interface_ingest import GoInterfaceMixin
from .go.interfaces import GoInterfaceDecl, GoMethodSpec
from .go.link_state import GoLinkState
from .handlers import get_handler
from .interface_fingerprint import interface_fingerprint
from .java_generated import generator_hint
from .js_ts.ingest import JsTsIngestMixin
from .js_ts.overloads import folded_overload_signatures, implementation_signatures
from .jvm_manifests import ParsedBuildFiles
from .lean.recovery import lost_lean_declarations
from .module_docstring import extract_module_docstring
from .notebook import is_notebook_path
from .parameter_nodes import PendingParameterType
from .php.namespaces import declared_namespace
from .py.descriptors import property_decorator
from .py.overloads import folded_overload_stubs
from .sql_recovery import lost_sql_functions
from .utils import (
    get_function_captures,
    safe_decode_with_fallback,
    sorted_captures,
)

if TYPE_CHECKING:
    from ..engine_frame import ModulePlan
    from ..services import IngestorProtocol
    from ..types_defs import LanguageQueries
    from .handlers import LanguageHandler
    from .import_processor import ImportProcessor
    from .type_facts import TypeFacts
from .io_access import FLOW_REGISTERED_LANGUAGES


def _signature_docstring(node: ASTNode, language: cs.SupportedLanguage) -> str | None:
    # A TypeScript overload set is documented on its signatures, the part a
    # caller sees, and they fold into the implementation's node (issue
    # #2457): with no doc of its own, the function keeps the first one.
    if language not in (cs.SupportedLanguage.TS, cs.SupportedLanguage.TSX):
        return None
    return next(
        (
            doc
            for signature in implementation_signatures(node)
            if (doc := extract_definition_docstring(signature, language))
        ),
        None,
    )


def _ts_folded_overloads(
    root_node: ASTNode,
    language: cs.SupportedLanguage,
    queries: Mapping[cs.SupportedLanguage, LanguageQueries],
    combined_captures: dict[str, list] | None,
) -> frozenset[int]:
    # The signatures are function captures, so the passes that register them
    # read the same nodes this folds.
    if combined_captures is None:
        found = get_function_captures(root_node, language, queries)
        combined_captures = found.captures if found else {}
    return folded_overload_signatures(combined_captures.get(cs.CAPTURE_FUNCTION, ()))


class DefinitionProcessor(
    FunctionIngestMixin,
    # Before ClassIngestMixin, whose abstract stub for the Go interface
    # ingest would otherwise shadow the implementation.
    GoInterfaceMixin,
    ClassIngestMixin,
    JsTsIngestMixin,
):
    _handler: LanguageHandler

    def __init__(
        self,
        ingestor: IngestorProtocol,
        repo_path: Path,
        project_name: str,
        function_registry: FunctionRegistryTrieProtocol,
        simple_name_lookup: SimpleNameLookup,
        import_processor: ImportProcessor,
        module_qn_to_file_path: dict[str, Path],
        func_class_captures_cache: dict[Path, dict] | None = None,
        *,
        flow_capture_enabled: bool = False,
        exclude_paths: frozenset[str] | None = None,
        unignore_paths: frozenset[str] | None = None,
    ):
        super().__init__()
        self.ingestor = ingestor
        self.repo_path = repo_path
        self.project_name = project_name
        self.function_registry = function_registry
        self.simple_name_lookup = simple_name_lookup
        self.import_processor = import_processor
        self.module_qn_to_file_path = module_qn_to_file_path
        # The frame's module-name plan pass 2 names each module by on a run
        # that has one (`GraphUpdater._plan_module_names`), set for that
        # pass alone; None, Python's naming alone.
        self.module_plan: ModulePlan | None = None
        self.flow_capture_enabled = flow_capture_enabled
        # The indexer's eligibility policy, needed by the declaration
        # tie-break: a declaration must yield only to an implementation that
        # will actually be indexed, not merely one that exists on disk.
        self.exclude_paths = exclude_paths
        self.unignore_paths = unignore_paths
        # {go module qn: its `package` clause name}; Go package membership is
        # (directory, clause), so receiver binding needs both.
        self.go_package_names: dict[str, str] = {}
        # {SQL file: the bytes its tree was parsed from}, kept only where the
        # tree's text is the statement-isolated copy (issue #3180), which
        # blanks the DDL the call pass reads routine references from (issue
        # #3181). Written at every parse, an evicted tree's reload included,
        # so they always belong to the tree the call pass walks.
        self.sql_sources: dict[Path, bytes] = {}
        # Each Go file's build constraint, for telling a name each build
        # declares again (`i_linux.go`, `i_windows.go`) from a redeclaration
        # (shared with the call resolver and type inference).
        self.go_builds = GoBuilds(repo_path)
        self.class_inheritance: dict[str, list[str]] = {}
        # {class qn: module qn of the file that DECLARED it}, written for
        # EVERY language at class ingest. `class_inheritance` and
        # `class_field_types` are keyed by a class qn, and a class records
        # no function span, so the span-based ownership the registry sweep
        # uses cannot attribute one. Nor can a prefix rule: a C# class qn
        # embeds its namespace, so `proj/Core.cs` with `namespace Util`
        # yields `proj.Core.Util.Helper`, sitting under the SIBLING module
        # `proj.Core.Util` (#1769 review). This is the C#-only
        # `csharp_class_owner_module`'s cross-language counterpart, needed
        # because both maps above are written by every language's ingest
        # (#1772).
        self.class_owner_module: dict[str, str] = {}
        # {class_qn: [(method_qn, method_name)]} for Dart @override methods;
        # whether they override an EXTERNAL base is only decidable once every
        # class is registered, so resolve_deferred_inherits consumes this.
        self.dart_annotated_overrides: dict[str, list[tuple[str, str]]] = {}
        # {class_qn: [type_arg_qns]} for a Dart `extends Base<T, ...>` clause;
        # read at call resolution to bind a member call on an undeclared
        # receiver against the type arguments of an EXTERNAL base (#875).
        self.dart_extends_type_args: dict[str, list[str]] = {}
        # {extension_qn: on_type_as_written} for `extension E on T`; resolved
        # lazily against E's module, since T may be parsed after E, so a member
        # call on a T receiver can reach E's members (issue #2482).
        self.dart_extension_on_types: dict[str, str] = {}
        # Dart constructor qns (default, named, const, factory): a named
        # constructor call resolves to its own method, so the call pass
        # needs this set to record the construction (issue #2012).
        self.dart_constructor_qns: set[str] = set()
        # {module qn: start bytes of the overload declarations that fold into
        # their implementation}: Python's `@overload` stubs (issue #2590) and
        # TypeScript's overload signatures (issue #2457). Both the function and
        # the method pass skip them so the implementation owns the name.
        self.folded_overloads: dict[str, frozenset[int]] = {}
        # {interface_qn: [implementer_class_qns]} from IMPLEMENTS edges, so the
        # resolver can redirect an interface-typed call `I.m` to the concrete
        # `Impl.m` when I has exactly one first-party implementer (unambiguous).
        self.interface_implementers: dict[str, set[str]] = {}
        # The same pairs read back from the graph on an incremental run, which
        # parses only the changed files (issue #2403). Kept apart and rebuilt
        # on every rehydration so a pair the graph no longer holds leaves.
        self.rehydrated_interface_implementers: dict[str, set[str]] = {}
        # {Rust impl target qn: module of the file whose `impl Trait for T`
        # recorded its pair}. A primitive or foreign target (`u64`) has no
        # class node, so `class_owner_module` never names that file, and the
        # pair outlived the impl on a reused updater (#2403 review).
        self.rust_impl_owner_module: dict[str, str] = {}
        # {class_qn: {field_name: bare_type_name}} for C++ member fields, so a
        # member call `field_.method()` in a (possibly out-of-line, cross-file)
        # method resolves via the field's declared type. Populated at class
        # ingestion, read by the type-inference engine at call resolution.
        self.class_field_types: dict[str, dict[str, str]] = {}
        # {name of a C++ data member a call can invoke (a function pointer, a
        # `std::function`): the types declaring it}, so `ops->cb()` may still
        # reach a free `cb` (#3176 review). Keyed by type so a deleted or
        # re-parsed one takes its names with it (Greptile, PR #3220).
        # Populated at class ingestion, read at resolution.
        self.cpp_callable_fields: dict[str, set[str]] = {}
        # Java anonymous-class override methods: (anon_method_qn, method_name,
        # base_type_name, module_qn). An anon class `new Base(){ @Override m(){} }`
        # is not modelled as a subclass, so its overrides register under the
        # enclosing class with no OVERRIDES edge and look dead. Recorded at method
        # ingestion, resolved to OVERRIDES edges once every base type is registered.
        self.java_anon_overrides: list[tuple[str, str, str, str]] = []
        # C# override tracking. `csharp_methods` is every C# method qn;
        # `csharp_override_methods` the subset carrying the `override` modifier.
        # C# base-CLASS overrides require `override` (a `new`/implicit-hide
        # member is not an override), so the shared override walk emits a
        # class-parent match only for C# methods in the override subset;
        # interface implementations need no modifier and are unaffected.
        self.csharp_methods: set[str] = set()
        self.csharp_override_methods: set[str] = set()
        # C# partial-class unification. A `partial` type split across files
        # becomes N path-distinct Class nodes; parts sharing a
        # namespace-qualified name are one logical type. Each part qn maps to
        # the SHARED list of all its part qns (grows as parts are ingested),
        # so member/base resolution on any part spans the whole group. The
        # private index groups parts by their namespace-qualified key.
        self.csharp_partial_groups: dict[str, list[str]] = {}
        self._csharp_partial_index: dict[str, list[str]] = {}
        # C# extension methods indexed for call binding: {method simple name:
        # [(method_qn, receiver_type_simple_name)]}. `s.WordCount()` resolves
        # to a `static WordCount(this string s)` whose receiver type matches
        # the call's receiver, a lookup the instance-hierarchy walk can't make
        # (the method lives on an unrelated static class). Populated at method
        # ingestion, read by the type-inference engine as a fallback.
        self.csharp_extension_methods: dict[str, list[tuple[str, str, str, int]]] = {}
        # C# local functions: {local_fn_qn: (host span key, parameter count)}.
        # The host (method/ctor/enclosing local fn) is pinned by SPAN because
        # at Function-pass time the host method's signatured identity may not
        # be registered yet; the resolver joins the span to function_locations
        # lazily. Bare-name resolution uses this to honor C# scoping: a local
        # fn is callable only from inside its host, and shadows same-name
        # method overloads there (Polly's PredicateBuilder.HandleInner).
        self.csharp_local_functions: dict[
            str, tuple[FunctionSpanKey, int, tuple[int, int]]
        ] = {}
        # qns of C# methods declared WITH type parameters (`M<T>(X)`), so
        # bare-call resolution can prefer the overload whose genericness
        # matches the callee shape (`M<TResult>(x)` vs `M(x)`) when
        # parameter arity alone cannot tell same-name twins apart.
        self.csharp_generic_methods: set[str] = set()
        # {C# method qn: arguments a call must pass} -- parameters with no
        # default and no `params` -- so a bare call that omits arguments binds
        # only an overload whose omitted parameters are defaulted. A method
        # with no entry (not parsed this run) is judged from its signature.
        self.csharp_call_shapes: dict[str, CSharpCallShape] = {}
        # {class qn: declared type-parameter count} for C# generic types,
        # so `Builder` vs `Builder<TResult>` (same simple name) can be told
        # apart when a type reference's written arity is known.
        self.csharp_class_generic_arity: dict[str, int] = {}
        # {class qn: module qn of the file that DECLARED it}. Recorded
        # rather than derived: a C# class qn embeds its namespace, so
        # `proj/Core.cs` with `namespace Util` yields
        # `proj.Core.Util.Helper`, which sits under the SIBLING module
        # `proj.Core.Util`. No prefix rule on the qn can recover the
        # declarer, so the prune reads this map (#1769), and overload ranking
        # resolves a member's `where` bounds and an `implicit operator`'s
        # types in it (PR 2814 review). Every C# type has an entry.
        self.csharp_class_owner_module: dict[str, str] = {}
        # {class qn: its type parameters and the arguments it passes to each
        # generic base}, so a call on `PersonValidator : Inline<Person>`
        # ranks `Validator<T>.Validate(T)` as taking a Person (issue #2619).
        # Only types that take or pass a type argument are recorded.
        self.csharp_generic_shapes: dict[str, CSharpGenericShape] = {}
        # {class qn: (source, target) of each `implicit operator` it declares,
        # as written}, so `M(new Source())` can bind `M(Target)` through
        # `implicit operator Target(Source s)` (PR 2814 review).
        self.csharp_implicit_conversions: dict[str, list[tuple[str, str]]] = {}
        # {class qn: namespace-qualified name (`N1.Outer.Widget`)} for every
        # C# type, read from the declaration at ingest: the qn leaves out a
        # namespace the module's directory already spells (issue #1629), so
        # the `this`-receiver matcher cannot recover the form from it.
        self.csharp_class_namespaced: dict[str, str] = {}
        # The reverse: {namespace-qualified name: class qns carrying it}, so
        # a written `Zeta.BaseC` in a base list still finds the class whose
        # qn no longer ends with those segments (bot review on #1629).
        self.csharp_namespaced_qns: dict[str, set[str]] = {}
        # {method qn: (normalized return type, its written generic arity)}
        # for chained-receiver typing; separate from the cross-language
        # method_return_types because the arity is C#-specific.
        self.csharp_method_return_types: dict[str, tuple[str, int]] = {}
        # C# Roslyn hybrid frontend (issue #738): {(rel_file, type_start_line):
        # {base_simple_name: "class"|"interface"}}. When the opt-in Roslyn
        # frontend ran, split_csharp_bases reads a base's kind here (exact,
        # from the semantic model) instead of guessing by the I-prefix
        # convention; empty when the frontend is off or unavailable.
        self.csharp_base_kinds: dict[tuple[str, int], dict[str, str]] = {}
        # C# Roslyn hybrid frontend (issue #738): per-invocation exact call
        # targets keyed on the callee NAME token location. The C# resolver
        # consults this before any heuristic; MUTATED IN PLACE across runs
        # because the type-inference engine holds a reference.
        self.csharp_call_sites: dict[CallSiteKey, ResolvedCallSite] = {}
        # Sites Roslyn resolved to METADATA (external) methods: the resolver
        # returns the external sentinel there instead of letting the
        # name-trie fabricate a first-party edge. Same in-place mutation
        # discipline as csharp_call_sites.
        self.csharp_external_sites: set[CallSiteKey] = set()
        # Roslyn argument-flow facts (issue #1187): per call site and
        # argument index, the locals/parameters the compiler proves reach it.
        self.csharp_arg_flows: dict[CallSiteKey, dict[int, frozenset[str]]] = {}
        self.csharp_bind_flows: dict[CallSiteKey, frozenset[str]] = {}
        self.csharp_out_writes: dict[CallSiteKey, dict[int, str]] = {}
        # Go go/types frontend (issue #1179): the same two call families as C#
        # -- per-invocation exact first-party call targets keyed on the callee
        # NAME token location, and sites the compiler resolved OUTSIDE the module
        # (stdlib, deps). Same in-place mutation discipline; the Go type-inference
        # engine holds the reference.
        self.go_call_sites: dict[CallSiteKey, ResolvedCallSite] = {}
        self.go_external_sites: set[CallSiteKey] = set()
        # javac frontend facts (issue #1181): an exact first-party callee the
        # name-and-arity heuristics cannot pick, and the proofs that a call
        # leaves the repo. Empty when the frontend is off.
        self.java_call_sites: dict[CallSiteKey, ResolvedCallSite] = {}
        self.java_external_sites: set[CallSiteKey] = set()
        # go/types-proven implementer->interface pairs (each end a declaring
        # identifier position), stashed here at frontend time and resolved to
        # IMPLEMENTS edges after Pass 2 fills go_type_locations below.
        self.go_implements: list[ImplementsPair] = []
        # Jedi Python frontend (issue #1183): the same two call families,
        # keyed on the callee NAME token like C#/Go. Same in-place mutation
        # discipline; the resolver reads these references directly.
        self.python_call_sites: dict[CallSiteKey, ResolvedCallSite] = {}
        self.python_external_sites: set[CallSiteKey] = set()
        # Repo-relative prefixes of annotation-processor output (issue #1140):
        # modules under one are stamped generated with a processor hint.
        self.generated_source_prefixes: list[str] = []
        # (rel_file, type_start_line, type_start_col) -> (class qn, node label)
        # for every ingested Go type. Go's type_spec start_point IS the name
        # token, so the frontend's pair positions join here directly (no alias).
        self.go_type_locations: dict[tuple[str, int, int], tuple[str, str]] = {}
        # Go interfaces as method sets (issue #2483): each Go method's
        # parameter count and package, each interface's embedded types as
        # written, and the interfaces this run parsed, from which implicit
        # satisfaction is computed once every type is registered.
        self.go_methods: dict[str, GoMethodSpec] = {}
        self.go_struct_embeds: dict[str, tuple[str, ...]] = {}
        self.go_interfaces: dict[str, GoInterfaceDecl] = {}
        self.go_interfaces_parsed: dict[str, str] = {}
        # The Go pairs in interface_implementers by source, replaced each
        # pass: go/types proofs, and name-and-arity matches (whose edges are
        # labelled heuristic, and which the resolver reads to say so).
        self.go_proven_pairs: set[tuple[str, str]] = set()
        self.go_guessed_pairs: set[tuple[str, str]] = set()
        # The module roots the go/types frontend analysed in this run (`.`
        # for the repository's own): their pairs are the compiler's alone.
        self.go_analysed_roots: set[str] = set()
        # The repo-relative files those runs type-checked: a pair resting on
        # a file the build left out was never compared by the compiler.
        self.go_checked_files: set[str] = set()
        # The declarations (file, line, col) of the types and interfaces
        # those runs compared; a generic one in a checked file was not.
        self.go_compared_types: set[tuple[str, int, int]] = set()
        # Go package (`dir:clause`, or its test files' scope) -> the
        # predeclared type names (`int`, `error`) it declares itself, refilled
        # by each link (shared with the call resolver): there the name is the
        # package's own type.
        self.go_builtin_shadows: dict[str, frozenset[str]] = {}
        # Go type -> method name -> the declarations its build variants hold
        # in files its build compiles too, refilled by each link (shared with
        # the call resolver).
        self.go_variant_methods: dict[str, dict[str, list[str]]] = {}
        # Go interface -> the declarations of its name each build makes
        # (shared with the call resolver).
        self.go_declaration_variants: dict[str, tuple[str, ...]] = {}
        # (Go interface, implementer) -> the builds holding the pair (shared
        # with the call resolver).
        self.go_pair_builds: dict[tuple[str, str], Expr] = {}
        # (rel_file, type_start_line) -> class qn for every ingested C# type,
        # the reverse of the Roslyn fact keys, so partial declaration groups
        # join back to the Pass-2 Class nodes.
        self.csharp_type_locations: dict[tuple[str, int], str] = {}
        # {class_qn: {field_name: inner_type}} for Rust guard-container fields
        # (`state: Mutex<State>` -> {"state": "State"}). The field map above keeps
        # the WRAPPER; this inner is applied only when a receiver chain reaches a
        # lock/read/borrow guard accessor (guards do not deref-coerce).
        self.class_field_guard_inner: dict[str, dict[str, str]] = {}
        # {class_qn: {field_name: element_type}} for Rust sequence fields
        # (`workers: Vec<Worker>` -> {"workers": "Worker"}), applied only when
        # an iterator adaptor's closure parameter binds the element (#1045).
        self.class_field_element_types: dict[str, dict[str, str]] = {}
        # {enum_qn: {variant_name: payload_type}} for Rust single-field tuple
        # variants (`Literal(LiteralStrategy)` -> {"Literal":
        # "LiteralStrategy"}), so a match-arm binding takes the payload's
        # type, not the variant's name (issue #2923).
        self.rust_variant_payload_types: dict[str, dict[str, str]] = {}
        # {alias_name: underlying_bare_type} for C++ typedef/using aliases, so a
        # receiver declared with an alias resolves to the aliased class. Collected
        # across all files (an alias in a header is used in a .cc), read by the
        # resolver when mapping a receiver type name to a class.
        self.type_aliases: dict[str, str] = {}
        # {func_or_method_qn: bare_return_type_name} captured at definition
        # ingestion, so a chained call `x.foo().bar()` can resolve `bar` on the
        # type `foo()` returns. Read by the resolver's chained-call path.
        self.method_return_types: dict[str, str] = {}
        # {go_free_fn_qn: first_return_type} for typing `v, err := f()`
        # bindings. Kept OFF method_return_types deliberately: that map
        # feeds chained-call resolution, where a multi-return callee is
        # uncallable and first-type recording would shift edge behavior.
        self.go_function_return_types: dict[str, str] = {}
        # Alias names seen with conflicting underlying types across scopes/files;
        # dropped from type_aliases so their receivers fall back to name-only.
        self._type_alias_conflicts: set[str] = set()
        self._deferred_cpp_methods: list = []
        self._deferred_go_methods: list = []
        self._deferred_cpp_containment: list = []
        self._deferred_parent_links: list = []
        self._deferred_forward_decls: list = []
        # Unnamed JS/TS function expressions held back until the named
        # JS passes have claimed their spans (one node per source function).
        self._deferred_js_anonymous: list = []
        self._deferred_rust_body_local: list = []
        # Macro-invocation-shaped C++ nodes held until every class (incl.
        # rehydrated ones) is known; resolve_deferred_cpp_artifacts decides
        # orphaned-ctor vs macro.
        self._deferred_cpp_artifacts: list = []
        # Free-function prototypes held until every bodied definition is
        # registered; resolve_deferred_cpp_prototypes drops duplicates (#893).
        self._deferred_cpp_prototypes: list = []
        # (module_qn, def start_line) -> (method_qn, class_qn) for every
        # out-of-class C++ method the definition pass bound; Pass-3 call
        # attribution reuses these decisions instead of re-resolving.
        self.cpp_out_of_class_methods: dict[tuple[str, int], tuple[str, str]] = {}
        # (module_qn, def start_line) -> location of EVERY C++ function or
        # method node Pass 2 registered, so Pass-3 caller attribution reuses
        # the registered label/qn instead of re-deriving them structurally
        # (the walks diverge on preprocessor-distorted class bodies).
        self.function_locations: FunctionLocations = FunctionLocations()
        # {rel path: [full line spans]} of every C/C++ function/method the
        # tree-sitter pass ingested; the hybrid C++ frontend's macro-use
        # CALLS resolve against these after Pass 2 (see CppDefinitionSpan).
        self.cpp_definition_spans: dict[str, list[CppDefinitionSpan]] = {}
        self._deferred_cpp_inherits: list[DeferredCppInherit] = []
        # Non-C++ INHERITS/IMPLEMENTS held back until every class is
        # registered; resolve_deferred_inherits re-resolves the guesses.
        self._deferred_inherits: list[DeferredInherit] = []
        # Lean `instance : C T` declarations, held for the same pass: `T`
        # implements `C` when the registry holds both.
        self._deferred_lean_instances: list[DeferredLeanInstance] = []
        # Rust `impl Trait for Type` blocks paired with the method qns they
        # ingested. Whether the trait is external is only knowable once every
        # trait is registered, so resolve_deferred_inherits judges it and
        # flags the methods of the external ones (issue #1048).
        self._rust_trait_impls: list[RustTraitImpl] = []
        # method qn -> the first-party trait qn its own impl block names. The
        # override pass cannot re-derive this: two traits declaring one method
        # name leave the method qns indistinguishable (issue #1076).
        self.rust_impl_method_traits: dict[str, str] = {}
        # Methods of an inherent `impl Type` block. Rust has no
        # inheritance, so these override nothing and must never reach the
        # ancestry walk (issue #1078).
        self.rust_inherent_impl_methods: set[str] = set()
        # C++20 module interfaces declared this run (export module X), and
        # implementation units whose IMPLEMENTS edge waits for its
        # interface to be known.
        self.cpp_module_interfaces: set[str] = set()
        # The subset of the above that THIS run's parsing registered, as
        # opposed to entries read back from the graph. Rehydration rebuilds
        # the graph-derived part and must not drop these: a just-parsed
        # interface's node write is still in the ingestor's buffer, so it is
        # absent from the rows rehydration fetches.
        self.cpp_interfaces_parsed_this_run: set[str] = set()
        # {manifest path: why its content could not be parsed}, for the one
        # WARNING the updater logs per run in place of a line per file.
        self.unparsable_manifests: dict[Path, str] = {}
        # Parent POMs and version catalogs, which every module of a build
        # reads: held for one run.
        self.parsed_build_files = ParsedBuildFiles()
        self._deferred_cpp_module_impls: list[tuple[str, str]] = []
        # Inline (non-file) module qns, e.g. Rust `mod x {}`; deferred
        # import verification counts them as real internal targets.
        self.declared_module_qns: set[str] = set()
        # {Rust function/method qn: the module qn it is contained by}, taken
        # from the AST at ingest because qn space cannot distinguish an inline
        # `mod` from an impl block. Pass-3 resolves `super::`/`self::` against
        # it (issue #1086).
        self.rust_function_modules: dict[str, str] = {}
        # Route-decorated handlers deferred from Pass 2: endpoint templates
        # need router mount prefixes, which may live in modules parsed later
        # (issue #877). (label, qn, route decorators, module_qn).
        self.pending_endpoints: list[
            tuple[cs.NodeLabel, str, list[str], str | None]
        ] = []
        self.pending_python_properties: list[
            tuple[str, str, list[str], PropertyDict]
        ] = []
        # Return/parameter annotations awaiting the full registry (#1527).
        self.pending_type_facts: list[PendingTypeFact] = []
        self.pending_parameter_types: list[PendingParameterType] = []
        self.pending_field_types: list[PendingFieldType] = []
        self.pending_constant_types: list[PendingConstantType] = []
        # The queued Constants read back from the graph rather than parsed:
        # their annotations resolve through their file's restored imports.
        self.requeued_parameter_qns: set[str] = set()
        self.requeued_field_qns: set[str] = set()
        self.requeued_constant_qns: set[str] = set()
        # Registered qns that are macro definitions (Rust macro_rules!):
        # macros register as Function nodes but live in a separate namespace,
        # so Pass-3 gates macro-invocation call sites to these targets and
        # fn-namespace call sites away from them.
        self.macro_qns: set[str] = set()
        # {qn: file path} for definitions rehydrated from the graph on an
        # incremental run, whose modules are absent from module_qn_to_file_path
        # (only re-parsed files populate it). _is_cpp_defined falls back to
        # this so cross-file resolution into UNCHANGED headers still works.
        self.rehydrated_definition_paths: dict[str, str] = {}
        self._handler = get_handler(cs.SupportedLanguage.PYTHON)
        self._func_class_captures_cache = func_class_captures_cache

    def go_link_state(self) -> GoLinkState:
        """The Go interface link's containers call resolution reads, by
        reference: the link refills them in place."""
        return GoLinkState(
            guessed_implementations=self.go_guessed_pairs,
            methods=self.go_methods,
            checked_files=self.go_checked_files,
            builtin_shadows=self.go_builtin_shadows,
            variant_methods=self.go_variant_methods,
            declaration_variants=self.go_declaration_variants,
            pair_builds=self.go_pair_builds,
            builds=self.go_builds,
        )

    def reset_interface_implementers(self) -> None:
        """Forget every implementer pair, parsed or read back from the graph.

        A full build re-parses every file and so re-records each pair it
        should hold, but a forced one skips the read-back that rebuilds the
        graph's pairs. A reused updater then kept an earlier run's pairs, and
        a deleted implementer still counted: the remaining one lost the
        sole-implementer edge a fresh build emits.
        """
        # In place: the call resolver holds both maps by reference, and the
        # guessed Go pairs too.
        self.interface_implementers.clear()
        self.rehydrated_interface_implementers.clear()
        self.rust_impl_owner_module.clear()
        self.go_proven_pairs.clear()
        self.go_guessed_pairs.clear()

    def _module_qn(self, relative_path: Path, file_path: Path) -> str:
        # Python's naming always runs: on a run with the frame's plan it is
        # what the plan's name is checked against, module by module, and
        # what the run falls back to (engine_frame.ModulePlan).
        python = self._disambiguate_module_qn(
            base_module_qn(relative_path, self.project_name), file_path
        )
        if self.module_plan is None:
            return python
        return self.module_plan.name(relative_path.as_posix(), file_path, python)

    def file_module_qn(self, file_path: Path) -> str:
        """The module name a file's parse takes now, by the run's plan where
        it has one (`_module_qn`): a Go file read by the Rust engine takes it
        at its place in pass 2 without being parsed (go_engine.py), so the
        plan compares and falls back on its name as on every other."""
        return self._module_qn(
            cached_relative_path(file_path, self.repo_path), file_path
        )

    def _disambiguate_module_qn(self, module_qn: str, file_path: Path) -> str:
        # A notebook always carries its extension (`proj.analysis.ipynb`). No
        # import can load it, so the bare name belongs to `analysis.py` or the
        # package `analysis/` whether or not one exists yet, and adding one
        # beside it never renames the notebook's definitions (issue #2480).
        if is_notebook_path(file_path) or (
            file_path.suffix and parser_extension(file_path) != file_path.suffix
        ):
            module_qn = own_extension_module_qn(module_qn, file_path.name)
        # A TypeScript declaration file and its implementation strip to the
        # SAME module qn once `.d.ts` is treated as one extension (#1720), and
        # the rule below would award it to whichever is walked first. That is
        # the stub: `"foo.d.ts" < "foo.ts"` in the ascending within-directory
        # walk. The type-only file would own the name every importer resolves
        # to while the callable definitions sat under `proj.foo.ts`, which
        # nothing asks for -- the regression that closed PR #1721.
        #
        # So a declaration yields whenever an implementation EXISTS ON DISK,
        # which is a fact about the repository rather than about parse order.
        # A declaration with no implementation still takes the bare name: for
        # `@types/*` packages and for a compiled library shipped beside its
        # types, that file IS the module, and an unconditional yield would put
        # it back under a name nothing resolves to.
        # Note this REWRITES the candidate rather than returning it: the
        # yielded name is itself a qn like any other and can collide with a
        # real module (`foo/d/ts.py` derives `proj.foo.d.ts`), so it still has
        # to go through the check below rather than skip it.
        #
        # A stem shared ACROSS language families (`util.py` beside `util.js`)
        # has no bare name: every file on it takes its extension (issue
        # #2586). Awarding it by walk order handed it to whichever file sorts
        # first, so adding `util.js` beside an indexed `util.py` re-pointed
        # `proj.util.helper`, and everything stored against it, at the JS
        # function. Names stay a function of the tree (#1569), so one of the
        # two must lose the name it had alone; retiring it for both is the one
        # rule under which an addition never hands a name to another file.
        # Importers still write the bare name and land on their own family's
        # file (ImportProcessor.point_imports_at_own_language_siblings).
        if has_other_language_sibling(
            file_path,
            self.repo_path,
            exclude_paths=self.exclude_paths,
            unignore_paths=self.unignore_paths,
        ):
            module_qn = own_extension_module_qn(module_qn, file_path.name)
        elif (declaration := declaration_extension(file_path.name)) and (
            has_implementation_sibling(
                file_path,
                self.repo_path,
                exclude_paths=self.exclude_paths,
                unignore_paths=self.unignore_paths,
            )
        ):
            suffix = declaration.lstrip(cs.SEPARATOR_DOT)
            module_qn = f"{module_qn}{cs.SEPARATOR_DOT}{suffix}"

        # Two files that share a basename but differ by extension (foo.py /
        # foo.cpp) strip to the same module qn. Append the extension to the
        # later one so their module nodes and all derived class/method qns stay
        # distinct instead of colliding under the qualified_name constraint.
        existing = self.module_qn_to_file_path.get(module_qn)
        if existing is None or existing == file_path:
            return module_qn
        own = file_path.suffix.lstrip(cs.SEPARATOR_DOT) or cs.SCRIPT_MODULE_SEGMENT
        return f"{module_qn}{cs.SEPARATOR_DOT}{own}"

    def resolve_python_properties(self) -> None:
        # The descriptor class may be in a later file. Persist the decision
        # too, so an unchanged getter survives registry rehydration.
        for module, method, decorators, props in self.pending_python_properties:
            if any(
                property_decorator(
                    d,
                    module,
                    self.import_processor,
                    self.function_registry,
                    self.class_inheritance,
                )
                for d in decorators
            ):
                self.function_registry.mark_property(method)
                self.ingestor.ensure_node_batch(
                    cs.NodeLabel.METHOD,
                    {**props, cs.KEY_IS_PROPERTY: True},
                )
        self.pending_python_properties.clear()

    def emit_type_edges(
        self,
        restore_imports: Callable[[str], None] | None = None,
        recover_facts: Callable[[PendingTypeFact], TypeFacts | None] | None = None,
        resolve_java_type: Callable[[str, str, str], str | None] | None = None,
    ) -> int:
        """Resolve queued return/parameter annotations into RETURNS/ACCEPTS.

        Runs once the registry holds every file's types (issue #1527); the
        queue empties, so a watch-mode re-parse only re-resolves its own.
        `restore_imports` loads an unchanged module's imports, by its qn, for
        the annotations requeued from it (#3007 review).
        """
        from .type_facts import (
            TypeReferenceResolver,
            emit_of_type_edges,
            emit_type_edges,
        )

        # Every queue, not just the first: a Parameter, Field or Constant
        # fact with no RETURNS/ACCEPTS fact beside it would otherwise be
        # skipped outright, and OF_TYPE silently absent. A class whose only
        # annotations are on fields is the case that reaches this (found by
        # the Field regression); a module whose only annotation is on a
        # constant is the Constant one.
        if not (
            self.pending_type_facts
            or self.pending_parameter_types
            or self.pending_field_types
            or self.pending_constant_types
        ):
            self.requeued_parameter_qns.clear()
            self.requeued_field_qns.clear()
            self.requeued_constant_qns.clear()
            return 0
        resolver = TypeReferenceResolver(
            self.function_registry,
            self.import_processor.import_mapping,
            self.project_name,
            self.csharp_class_generic_arity,
            resolve_java_type=resolve_java_type,
        )
        resolver.join_partial_groups(self.csharp_partial_groups)
        resolver.join_csharp_namespaces(
            self.csharp_namespaced_qns, self.csharp_class_namespaced
        )
        resolver.join_unparsed(
            self.rehydrated_definition_paths, restore_imports, recover_facts
        )
        emitted = emit_type_edges(self.pending_type_facts, resolver, self.ingestor)
        # Parameter OF_TYPE edges resolve in the same pass, for the same
        # reason: the annotation may name a type from a later file.
        emitted += emit_of_type_edges(
            cs.NodeLabel.PARAMETER,
            self.pending_parameter_types,
            resolver,
            self.ingestor,
            self.requeued_parameter_qns,
        )
        emitted += emit_of_type_edges(
            cs.NodeLabel.FIELD,
            self.pending_field_types,
            resolver,
            self.ingestor,
            self.requeued_field_qns,
        )
        emitted += emit_of_type_edges(
            cs.NodeLabel.CONSTANT,
            self.pending_constant_types,
            resolver,
            self.ingestor,
            self.requeued_constant_qns,
        )
        self.requeued_parameter_qns.clear()
        self.requeued_field_qns.clear()
        self.requeued_constant_qns.clear()
        return emitted

    def process_file(
        self,
        file_path: Path,
        language: cs.SupportedLanguage,
        queries: Mapping[cs.SupportedLanguage, LanguageQueries],
        structural_elements: dict[Path, str | None],
        source_bytes: bytes | None = None,
        pre_parsed: tuple[ASTNode, dict[str, list] | None] | None = None,
    ) -> tuple[ASTNode, cs.SupportedLanguage] | None:
        # Every definition the file registers is recorded as its language's,
        # which is what keeps a call from fanning out to another language's
        # namesake (issue #3954).
        with self.function_registry.in_language(language):
            return self._process_file(
                file_path,
                language,
                queries,
                structural_elements,
                source_bytes,
                pre_parsed,
            )

    def _load_source_bytes(
        self,
        file_path: Path,
        language: cs.SupportedLanguage,
        source_bytes: bytes | None,
        pre_parsed: tuple[ASTNode, dict[str, list] | None] | None,
    ) -> bytes | None:
        source_bytes = self._read_sql_once(file_path, language, source_bytes)
        if pre_parsed is None and source_bytes is None:
            return file_path.read_bytes()
        return source_bytes

    def _record_post_parse_metadata(
        self,
        file_path: Path,
        relative_path_str: str,
        module_qn: str,
        language: cs.SupportedLanguage,
        root_node: ASTNode,
        source_bytes: bytes | None,
    ) -> None:
        if language == cs.SupportedLanguage.SQL:
            self._settle_sql_file(file_path, relative_path_str, root_node, source_bytes)
        elif language == cs.SupportedLanguage.LEAN:
            self._warn_lost_lean_declarations(
                file_path, relative_path_str, root_node, source_bytes
            )
        elif language == cs.SupportedLanguage.GO and (
            package_name := go_utils.extract_package_name(root_node)
        ):
            self.go_package_names[module_qn] = package_name

    def _process_file(
        self,
        file_path: Path,
        language: cs.SupportedLanguage,
        queries: Mapping[cs.SupportedLanguage, LanguageQueries],
        structural_elements: dict[Path, str | None],
        source_bytes: bytes | None,
        pre_parsed: tuple[ASTNode, dict[str, list] | None] | None,
    ) -> tuple[ASTNode, cs.SupportedLanguage] | None:
        if isinstance(file_path, str):
            file_path = Path(file_path)
        relative_path = cached_relative_path(file_path, self.repo_path)
        relative_path_str = relative_path.as_posix()
        logger.debug(f"Parsing and Caching AST for {language}: {relative_path_str}")

        try:
            if language not in queries:
                logger.warning(f"Unsupported language '{language}' for {file_path}")
                return None

            self._handler = get_handler(language)
            source_bytes = self._load_source_bytes(
                file_path, language, source_bytes, pre_parsed
            )
            parsed = self._parse_file_root(
                file_path, language, queries, source_bytes, pre_parsed
            )
            if parsed is None:
                return None
            root_node, pre_combined_captures = parsed
            module_qn = self._module_qn(relative_path, file_path)
            self.module_qn_to_file_path[module_qn] = file_path
            self._record_post_parse_metadata(
                file_path,
                relative_path_str,
                module_qn,
                language,
                root_node,
                source_bytes,
            )

            module_props = self._ingest_module_node(
                file_path,
                relative_path,
                module_qn,
                language,
                root_node,
                structural_elements,
                source_bytes,
            )

            # Module-level constants (issue #1806). AFTER the Module node is
            # queued: a batch flush writes nodes before relationships, so a
            # DEFINES_CONSTANT emitted first could match nothing (#1891).
            emit_declared_constants(
                self.ingestor,
                self.pending_constant_types,
                module_qn,
                root_node,
                language,
                module_props,
            )

            combined_captures = self._file_combined_captures(
                file_path, root_node, language, pre_combined_captures
            )

            # A reused updater's second run re-parses this module into a map
            # still holding the first run's spans. The key is (module_qn,
            # line, col), so a function renamed in place keeps its key and the
            # first-claim guard would block the live registration, filing body
            # `use` imports under the dead qn (issue #1019).
            self.function_locations.drop_module(module_qn)
            # Before the function pass below, which would otherwise take a
            # class's plain name first (issue #2621).
            if language == cs.SupportedLanguage.PYTHON:
                self._reserve_python_class_qns(
                    combined_captures,
                    module_qn,
                    queries[language][cs.QUERY_CONFIG],
                    file_path,
                )

            self.import_processor.parse_imports(
                root_node,
                module_qn,
                language,
                queries,
                pre_captures=combined_captures,
            )
            if language in cs.JS_TS_LANGUAGES:
                self._ingest_missing_import_patterns(
                    root_node, module_qn, language, queries
                )
                # Written AFTER parse_imports, which is what fills the set, and
                # unconditionally rather than only when non-empty: the node
                # already exists from the batch above, so the flush MERGEs and
                # `SET n += props`, which updates a property but never removes
                # one. Writing the empty list is therefore the only way a
                # re-parse can CLEAR specifiers whose target now exists
                # (issue #1714).
                self.ingestor.ensure_node_batch(
                    cs.NodeLabel.MODULE,
                    {
                        cs.KEY_QUALIFIED_NAME: module_qn,
                        cs.KEY_UNRESOLVED_SPECIFIERS: sorted(
                            self.import_processor.unresolved_specifiers.get(
                                module_qn, ()
                            )
                        ),
                    },
                )
            if language == cs.SupportedLanguage.CPP:
                self._ingest_cpp_module_declarations(root_node, module_qn, file_path)
                CppTypeInferenceEngine().collect_type_aliases(
                    root_node, self.type_aliases, self._type_alias_conflicts
                )
            self._fold_overloads(
                root_node, module_qn, language, queries, combined_captures
            )
            if language == cs.SupportedLanguage.JULIA:
                # Julia ingests types BEFORE functions: a struct and a free
                # function may share a name (separate namespaces), and the
                # TYPE is the primary owner of it (issue #1882 review).
                # The inline-module pass is skipped: a Julia `module` block
                # is the file's declared module (an import index), not a
                # nested module node, so a synthetic `fileqn.Module` node
                # would clobber that model.
                self._ingest_classes_and_methods(
                    root_node,
                    module_qn,
                    language,
                    queries,
                    combined_captures=combined_captures,
                )
                self._ingest_all_functions(
                    root_node,
                    module_qn,
                    language,
                    queries,
                    combined_captures=combined_captures,
                )
            else:
                self._ingest_inline_modules(
                    root_node,
                    module_qn,
                    language,
                    queries,
                    combined_captures=combined_captures,
                )
                self._ingest_all_functions(
                    root_node,
                    module_qn,
                    language,
                    queries,
                    combined_captures=combined_captures,
                )
                self._ingest_classes_and_methods(
                    root_node,
                    module_qn,
                    language,
                    queries,
                    combined_captures=combined_captures,
                )
            if language == cs.SupportedLanguage.RUST:
                self._finalise_rust_file(module_qn, root_node)
            if language in cs.JS_TS_LANGUAGES:
                self._ingest_js_ts_module_extras(
                    root_node, module_qn, language, queries
                )

            return (root_node, language)

        except Exception as e:
            logger.error(f"Failed to parse or ingest {file_path}: {e}")
            return None

    def _parse_file_root(
        self,
        file_path: Path,
        language: cs.SupportedLanguage,
        queries: Mapping[cs.SupportedLanguage, LanguageQueries],
        source_bytes: bytes | None,
        pre_parsed: tuple[ASTNode, dict[str, list] | None] | None,
    ) -> tuple[ASTNode, dict[str, list] | None] | None:
        if pre_parsed is not None:
            root_node, pre_combined_captures = pre_parsed
        else:
            if source_bytes is None:
                source_bytes = file_path.read_bytes()
            parser = queries[language].get(cs.KEY_PARSER)
            if parser is None:
                logger.warning(f"No parser available for {language}")
                return None
            tree = parse_with_preproc_recovery(
                parser, grammar_bytes(source_bytes, language, file_path), language
            )
            root_node = tree.root_node
            pre_combined_captures = None
        return root_node, pre_combined_captures

    @staticmethod
    def _read_sql_once(
        file_path: Path, language: cs.SupportedLanguage, source_bytes: bytes | None
    ) -> bytes | None:
        # Read once: the call pass reads DDL from the bytes parsed (#3181).
        if language == cs.SupportedLanguage.SQL and source_bytes is None:
            return file_path.read_bytes()
        return source_bytes

    def _settle_sql_file(
        self,
        file_path: Path,
        relative_path: str,
        root_node: ASTNode,
        source: bytes | None,
    ) -> None:
        if source is None:
            return
        self._warn_lost_sql_functions(file_path, relative_path, root_node, source)
        self.keep_sql_source(
            file_path,
            root_node,
            grammar_bytes(source, cs.SupportedLanguage.SQL, file_path),
        )

    def keep_sql_source(
        self, file_path: Path, root_node: ASTNode, parsed: bytes
    ) -> None:
        """Note the bytes a SQL tree was parsed from, when its text is not them."""
        start, end = root_node.start_byte, root_node.end_byte
        # A blanked statement that opens or closes the file lies outside the
        # root's span, where an unrecovered parse leaves only whitespace.
        if (
            root_node.text == parsed[start:end]
            and not parsed[:start].strip()
            and not parsed[end:].strip()
        ):
            self.sql_sources.pop(file_path, None)
        else:
            self.sql_sources[file_path] = parsed

    @staticmethod
    def _warn_lost_sql_functions(
        file_path: Path, relative_path: str, root_node: ASTNode, source: bytes | None
    ) -> None:
        # A function even a statement-isolated parse cannot read is missing
        # from the graph with its calls; the sync says so (issue #3180).
        if source is None:
            source = file_path.read_bytes()
        if count := lost_sql_functions(source, root_node):
            logger.warning(
                "{path}: {count} CREATE FUNCTION statement(s) could not be parsed and are not in the graph (tree-sitter-sql cannot read their header, e.g. OUT/INOUT parameters)",
                path=relative_path,
                count=count,
            )

    @staticmethod
    def _warn_lost_lean_declarations(
        file_path: Path, relative_path: str, root_node: ASTNode, source: bytes | None
    ) -> None:
        # The grammar reads a subset of Lean's extensible syntax. A
        # declaration that no parse of its command can read is missing from
        # the graph with its uses; the sync says so (issue #3838).
        if source is None:
            source = file_path.read_bytes()
        source = grammar_bytes(source, cs.SupportedLanguage.LEAN, file_path)
        if count := lost_lean_declarations(source, root_node):
            logger.warning(
                "{path}: {count} Lean declaration(s) could not be parsed and are not in the graph (tree-sitter-lean4 reads a subset of Lean's syntax)",
                path=relative_path,
                count=count,
            )

    def module_file_props(
        self, file_path: Path, language: cs.SupportedLanguage
    ) -> PropertyDict:
        """What a Module node holds of its file and the run rather than of
        its source, which the Rust engine's Go rows leave to the run
        (go_engine.py): its paths, whether the flow pass covers its
        language, and the generator a generated file names."""
        relative_path_str = cached_relative_path(file_path, self.repo_path).as_posix()
        return {
            **self._module_location_props(file_path, relative_path_str, language),
            **self._generator_props(relative_path_str),
        }

    def _module_location_props(
        self, file_path: Path, relative_path_str: str, language: cs.SupportedLanguage
    ) -> PropertyDict:
        return {
            cs.KEY_PATH: relative_path_str,
            cs.KEY_ABSOLUTE_PATH: cached_resolve_posix(file_path),
            cs.KEY_FLOW_COVERED: (
                self.flow_capture_enabled and language in FLOW_REGISTERED_LANGUAGES
            ),
        }

    def _generator_props(
        self, relative_path_str: str, source: bytes | None = None
    ) -> PropertyDict:
        if self.generated_source_prefixes and (
            hint := generator_hint(relative_path_str, self.generated_source_prefixes)
        ):
            return {cs.KEY_GENERATED: True, cs.KEY_GENERATOR: hint}
        return generated_props(self.repo_path / relative_path_str, source)

    def _ingest_module_node(
        self,
        file_path: Path,
        relative_path: Path,
        module_qn: str,
        language: cs.SupportedLanguage,
        root_node: ASTNode,
        structural_elements: dict[Path, str | None],
        source: bytes | None = None,
    ) -> PropertyDict:
        relative_path_str = relative_path.as_posix()
        module_props: PropertyDict = {
            cs.KEY_QUALIFIED_NAME: module_qn,
            cs.KEY_NAME: file_path.name,
            **self._module_location_props(file_path, relative_path_str, language),
        }
        if docstring := self._get_module_docstring(root_node, language):
            module_props[cs.KEY_DOCSTRING] = docstring
        if fingerprint := interface_fingerprint(root_node, language):
            module_props[cs.KEY_INTERFACE_FINGERPRINT] = fingerprint
        if package := self.go_package_names.get(module_qn):
            module_props[cs.KEY_GO_PACKAGE] = package
        if language == cs.SupportedLanguage.PHP and (
            namespace := declared_namespace(root_node)
        ):
            module_props[cs.KEY_PHP_NAMESPACE] = namespace
        module_props.update(self._generator_props(relative_path_str, source))
        self.ingestor.ensure_node_batch(cs.NodeLabel.MODULE, module_props)

        parent_rel_path = relative_path.parent
        parent_container_qn = structural_elements.get(parent_rel_path)
        if parent_container_qn:
            parent_label, parent_key, parent_val = (
                cs.NodeLabel.PACKAGE,
                cs.KEY_QUALIFIED_NAME,
                parent_container_qn,
            )
        elif parent_rel_path != Path("."):
            parent_label, parent_key, parent_val = (
                cs.NodeLabel.FOLDER,
                cs.KEY_ABSOLUTE_PATH,
                cached_resolve_posix(self.repo_path / parent_rel_path),
            )
        else:
            parent_label, parent_key, parent_val = (
                cs.NodeLabel.PROJECT,
                cs.KEY_NAME,
                self.project_name,
            )
        self.ingestor.ensure_relationship_batch(
            (parent_label, parent_key, parent_val),
            cs.RelationshipType.CONTAINS_MODULE,
            (cs.NodeLabel.MODULE, cs.KEY_QUALIFIED_NAME, module_qn),
        )
        return module_props

    def _fold_overloads(
        self,
        root_node: ASTNode,
        module_qn: str,
        language: cs.SupportedLanguage,
        queries: Mapping[cs.SupportedLanguage, LanguageQueries],
        combined_captures: dict[str, list] | None,
    ) -> None:
        match language:
            case cs.SupportedLanguage.PYTHON:
                self.folded_overloads[module_qn] = folded_overload_stubs(root_node)
            case cs.SupportedLanguage.TS | cs.SupportedLanguage.TSX:
                self.folded_overloads[module_qn] = _ts_folded_overloads(
                    root_node, language, queries, combined_captures
                )

    def recover_js_ts_tables(
        self,
        root_node: ASTNode,
        module_qn: str,
        language: cs.SupportedLanguage,
        queries: Mapping[cs.SupportedLanguage, LanguageQueries],
        tables: JsTsModuleTables,
    ) -> None:
        """Fill what `tables` lacks of a JS/TS module pass 2 records as it
        parses the module: its default and CommonJS exports and its folded
        overloads, read off its tree without registering or writing
        anything, for a reader beside the run that needs them of a module
        the run did not parse (an incremental run's hand-off)."""
        if module_qn not in tables.default_exports and (
            target := self.esm_default_export_target(root_node, module_qn)
        ):
            tables.default_exports[module_qn] = target
        if module_qn not in tables.commonjs_exports and (
            target := self.commonjs_direct_export_target(
                root_node, module_qn, language, queries
            )
        ):
            tables.commonjs_exports[module_qn] = target
        if module_qn not in tables.overloads and language in (
            cs.SupportedLanguage.TS,
            cs.SupportedLanguage.TSX,
        ):
            tables.overloads[module_qn] = _ts_folded_overloads(
                root_node, language, queries, None
            )

    def _file_combined_captures(
        self,
        file_path: Path,
        root_node: ASTNode,
        language: cs.SupportedLanguage,
        pre_combined_captures: dict[str, list] | None,
    ) -> dict[str, list] | None:
        if pre_combined_captures is not None:
            combined_captures = pre_combined_captures
        else:
            combined_captures = None
            combined_query = COMBINED_FUNC_CLASS_IMPORT_QUERIES.get(language)
            if combined_query:
                cursor = QueryCursor(combined_query)
                combined_captures = sorted_captures(cursor, root_node)
        # An UNAVAILABLE query is not an empty result. `combined_captures`
        # stays None when the language has no combined query (or building
        # it raised), and caching {} for that would tell the call walk
        # "this file has no functions" when the truth is "nobody looked".
        # Measured: it attributed a call to the MODULE alongside the
        # correct function-owned edge, so the graph gained a spurious
        # `proj.pkg.caller CALLS ...` beside `proj.pkg.caller.run CALLS
        # ...` (Greptile, PR #1833). Absent is the honest state there, and
        # it is what the reader already falls back on.
        if self._func_class_captures_cache is not None and (
            combined_captures is not None
        ):
            # Write unconditionally, including the EMPTY entry. The two
            # truthiness guards this replaces both skipped the write when
            # the file yielded nothing, which LEFT THE PREVIOUS PARSE'S
            # ENTRY in place -- captures holding nodes from a tree that
            # has since been discarded.
            #
            # A file emptied (or made unparseable) between runs is exactly
            # that case: its AST cache is correctly refreshed to the empty
            # tree, but `_process_function_calls` reads these captures, so
            # it walked the OLD call sites and re-emitted a CALLS edge out
            # of a function that no longer exists in the source (#1794).
            # `_load_ast_from_disk` already pops this cache on eviction for
            # the same reason; the re-parse path has to keep it true too.
            #
            # An absent entry and an empty one are not the same thing to
            # the reader: absent means "not parsed this run, look at the
            # AST", empty means "parsed, and it has nothing".
            cache_entry: dict[str, list] = {}
            for key in (cs.CAPTURE_FUNCTION, cs.CAPTURE_CLASS, cs.CAPTURE_CALL):
                if combined_captures and key in combined_captures:
                    cache_entry[key] = combined_captures[key]
            self._func_class_captures_cache[file_path] = cache_entry
        return combined_captures

    def _finalise_rust_file(self, module_qn: str, root_node: ASTNode) -> None:
        # The methods above have claimed their names; a body-local item
        # may now take what is left of the one it shares.
        self._flush_deferred_rust_body_local()
        # Function-body uses key on the REGISTERED qn of their
        # enclosing function, knowable only now that dedup variants
        # (`natural@<line>`) have been handed out.
        self.import_processor.finalise_rust_function_scope_uses(
            module_qn, self.function_locations
        )
        # Block-local items key on their own registered qn, which
        # the same pass has just handed out.
        self.import_processor.record_rust_block_items(
            module_qn, root_node, self.function_locations
        )
        # Inline-mod maps were visible to this file's own impl
        # ingestion above; retract them until the flush-time
        # arbitration decides key ownership across all files.
        self.import_processor.retract_rust_mod_scope_uses(module_qn)

    def _ingest_js_ts_module_extras(
        self,
        root_node: ASTNode,
        module_qn: str,
        language: cs.SupportedLanguage,
        queries: Mapping[cs.SupportedLanguage, LanguageQueries],
    ) -> None:
        self._ingest_object_literal_methods(root_node, module_qn, language, queries)
        self._ingest_commonjs_exports(root_node, module_qn, language, queries)
        self._ingest_es6_exports(root_node, module_qn, language, queries)
        self._ingest_assignment_arrow_functions(root_node, module_qn, language, queries)
        self._ingest_prototype_inheritance(root_node, module_qn, language, queries)
        # Named passes above have claimed their function nodes;
        # only genuinely anonymous spans (callbacks, IIFEs) still
        # need their held-back registration.
        self._flush_deferred_js_anonymous()
        # Direct module.exports functions finalise by SPAN now that
        # every node's minted qn is recorded.
        self._finalise_direct_module_exports(
            module_qn, self._pending_direct_module_exports
        )
        self._pending_direct_module_exports = []
        self.record_esm_default_export(root_node, module_qn)

    def process_dependencies(self, filepath: Path) -> None:
        logger.debug(f"  Parsing dependency file: {filepath}")

        manifest = read_manifest(
            filepath,
            repo_path=self.repo_path,
            exclude_paths=self.exclude_paths,
            unignore_paths=self.unignore_paths,
            parsed=self.parsed_build_files,
        )
        if manifest.unparsable is not None:
            self.unparsable_manifests[filepath] = manifest.unparsable
        for dep in manifest.dependencies:
            self._add_dependency(dep.name, dep.spec, dep.properties)

    def _add_dependency(
        self, dep_name: str, dep_spec: str, properties: dict[str, str] | None = None
    ) -> None:
        if not dep_name or dep_name.lower() in cs.EXCLUDED_DEPENDENCY_NAMES:
            return

        logger.debug(f"    Found dependency: {dep_name} (spec: {dep_spec})")
        self.ingestor.ensure_node_batch(
            cs.NodeLabel.EXTERNAL_PACKAGE, {cs.KEY_NAME: dep_name}
        )

        rel_properties: PropertyDict = (
            {cs.KEY_VERSION_SPEC: dep_spec} if dep_spec else {}
        )
        if properties:
            rel_properties |= properties

        self.ingestor.ensure_relationship_batch(
            (cs.NodeLabel.PROJECT, cs.KEY_NAME, self.project_name),
            cs.RelationshipType.DEPENDS_ON_EXTERNAL,
            (cs.NodeLabel.EXTERNAL_PACKAGE, cs.KEY_NAME, dep_name),
            properties=rel_properties,
        )

    def _get_module_docstring(
        self, root_node: ASTNode, language: cs.SupportedLanguage
    ) -> str | None:
        """The documentation for a whole file, in whatever form its language uses.

        Python's is a string literal and reuses `_get_docstring`; every other
        language marks it with a comment convention, which needs the marker
        prefixes in `module_docstring` because the grammars report a doc
        comment and an ordinary one as the same node type.
        """
        if language == cs.SupportedLanguage.PYTHON:
            return self._get_docstring(root_node, language)
        return extract_module_docstring(root_node, language)

    def _get_docstring(
        self, node: ASTNode, language: cs.SupportedLanguage
    ) -> str | None:
        """The documentation of one definition, in its language's own form.

        Python's is a string literal inside the body; every other language
        marks it with a comment convention above the declaration, which needs
        the per-language markers in `definition_docstring` because the
        grammars report a doc comment and an ordinary one as the same node
        type (issue #1809). `language` is required rather than defaulted: a
        default would silently route every call site that forgot it back to
        the Python path, and the property would stay empty for that language
        with nothing failing.
        """
        if language != cs.SupportedLanguage.PYTHON:
            return extract_definition_docstring(node, language) or _signature_docstring(
                node, language
            )
        if node.type == cs.TS_PY_MODULE:
            # A module node has no `body` field: its statements are direct
            # children, one level shallower than a class or function body.
            statements = node.children
        else:
            body_node = node.child_by_field_name(cs.FIELD_BODY)
            if not body_node:
                return None
            statements = body_node.children
        if not statements:
            return None
        first_statement = statements[0]
        if (
            first_statement.type == cs.TS_PY_EXPRESSION_STATEMENT
            and first_statement.children
            and first_statement.children[0].type == cs.TS_PY_STRING
        ):
            text = first_statement.children[0].text
            if text is not None:
                result: str = safe_decode_with_fallback(
                    first_statement.children[0]
                ).strip("'\" \n")
                return result
        return None

    def _extract_decorators(self, node: ASTNode) -> list[str]:
        return self._handler.extract_decorators(node)
