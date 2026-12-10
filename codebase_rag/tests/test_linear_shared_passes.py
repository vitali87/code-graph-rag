"""Work-count bounds for the shared indexing passes made linear in #3823.

Each test bounds the algorithmic work (scans, visits, lookups) rather than wall
clock time so the bounds stay deterministic across machines and CI runners.
"""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Callable, Iterator
from pathlib import Path
from unittest.mock import MagicMock

import pytest
from tree_sitter import Node

from codebase_rag import constants as cs
from codebase_rag.ast_cache import BoundedASTCache
from codebase_rag.function_registry import FunctionRegistryTrie
from codebase_rag.parser_loader import load_parsers
from codebase_rag.parsers import type_facts
from codebase_rag.parsers import utils as parser_utils
from codebase_rag.parsers.call_resolver import CallResolver
from codebase_rag.parsers.go import interfaces as go_ifaces
from codebase_rag.parsers.go.builds import ALWAYS
from codebase_rag.parsers.import_processor import DeferredImportEdge, ImportProcessor
from codebase_rag.parsers.js_ts import utils as js_ts_utils
from codebase_rag.parsers.js_ts.type_inference import JsTypeInferenceEngine
from codebase_rag.parsers.type_inference import TypeInferenceEngine
from codebase_rag.types_defs import (
    NodeType,
    PendingTypeFact,
    QualifiedName,
    SimpleNameLookup,
    TrieNode,
)

PARSERS, QUERIES = load_parsers()


class _CountingDict[K, V](dict[K, V]):
    """Dictionary that counts full iterations (``__iter__`` and ``keys()``)."""

    def __init__(self) -> None:
        super().__init__()
        self.iter_count = 0

    def __iter__(self) -> Iterator[K]:
        self.iter_count += 1
        return super().__iter__()

    def keys(self):
        self.iter_count += 1
        return super().keys()


def _counting_dict[K, V](mapping: dict[K, V]) -> _CountingDict[K, V]:
    counted: _CountingDict[K, V] = _CountingDict()
    counted.update(mapping)
    counted.iter_count = 0
    return counted


def _iter_nodes(root: Node) -> Iterator[Node]:
    stack = [root]
    while stack:
        node = stack.pop()
        yield node
        stack.extend(reversed(node.named_children))


def _make_type_inference(
    tmp_path: Path,
) -> tuple[TypeInferenceEngine, FunctionRegistryTrie]:
    lookup: SimpleNameLookup = defaultdict(set)
    registry = FunctionRegistryTrie(simple_name_lookup=lookup)
    import_proc = ImportProcessor(
        repo_path=tmp_path,
        project_name="proj",
        ingestor=MagicMock(),
        function_registry=registry,
    )
    engine = TypeInferenceEngine(
        import_processor=import_proc,
        function_registry=registry,
        repo_path=tmp_path,
        project_name="proj",
        ast_cache=BoundedASTCache(),
        queries=QUERIES,
        module_qn_to_file_path={},
        class_inheritance={},
        simple_name_lookup=lookup,
    )
    return engine, registry


def test_js_enclosing_scope_names_memoized_across_nested_functions(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Nested functions inside one outer IIFE must not re-walk the IIFE's scope
    names on every nested function (issue #3823)."""
    n_nested = 60
    vars_src = "\n".join(f"  var v{i} = {i};" for i in range(n_nested))
    funcs_src = "\n".join(
        f"  function fn{i}(a) {{ return a + v{i}; }}" for i in range(n_nested)
    )
    source = f"(function(global) {{\n{vars_src}\n{funcs_src}\n}})(window);\n".encode()
    tree = PARSERS[cs.SupportedLanguage.JS].parse(source)

    nested_funcs = [
        node
        for node in _iter_nodes(tree.root_node)
        if node.type == cs.TS_FUNCTION_DECLARATION
    ]
    assert len(nested_funcs) == n_nested

    engine, _registry = _make_type_inference(tmp_path)
    parent_block = nested_funcs[0].parent
    assert parent_block is not None
    outer_iife = parent_block.parent
    assert outer_iife is not None
    outer_span = (outer_iife.start_byte, outer_iife.end_byte)

    own_outer_calls = 0
    assigned_outer_calls = 0
    orig_own = js_ts_utils.js_ts_own_scope_names
    orig_assigned = js_ts_utils.js_ts_assigned_names

    def counted_own(func_node: Node) -> frozenset[str]:
        nonlocal own_outer_calls
        if (func_node.start_byte, func_node.end_byte) == outer_span:
            own_outer_calls += 1
        return orig_own(func_node)

    def counted_assigned(func_node: Node) -> frozenset[str]:
        nonlocal assigned_outer_calls
        if (func_node.start_byte, func_node.end_byte) == outer_span:
            assigned_outer_calls += 1
        return orig_assigned(func_node)

    monkeypatch.setattr(js_ts_utils, "js_ts_own_scope_names", counted_own)
    monkeypatch.setattr(js_ts_utils, "js_ts_assigned_names", counted_assigned)

    for func_node in nested_funcs:
        engine.build_local_variable_type_map(
            func_node, "proj.jquery", cs.SupportedLanguage.JS
        )

    assert own_outer_calls <= 1
    assert assigned_outer_calls <= 1


def test_js_own_scope_walk_skips_nested_functions_without_typed_locals(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """When an enclosing JS function binds no typed locals, own_scope_variable_types
    must not walk every nested function's assignments (issue #3823)."""
    n_nested = 80
    funcs_src = "\n".join(
        f"  function fn{i}() {{ x = y; z = w; }}" for i in range(n_nested)
    )
    source = (
        f"(function(global) {{\n  var plain = 1;\n{funcs_src}\n}})(window);\n".encode()
    )
    tree = PARSERS[cs.SupportedLanguage.JS].parse(source)

    iife = next(
        node
        for node in _iter_nodes(tree.root_node)
        if node.type == cs.TS_FUNCTION_EXPRESSION
    )
    engine, _registry = _make_type_inference(tmp_path)
    js_inf = engine.js_type_inference

    written_checks = 0
    orig_written = JsTypeInferenceEngine._js_written_in_own_scope

    def counted_written(
        self_inf: JsTypeInferenceEngine,
        write: tuple[str, int, str | None],
        nested: tuple[Node, ...],
        root: Node,
        language: cs.SupportedLanguage | None,
    ) -> bool:
        nonlocal written_checks
        written_checks += 1
        return orig_written(self_inf, write, nested, root, language)

    monkeypatch.setattr(
        JsTypeInferenceEngine, "_js_written_in_own_scope", counted_written
    )

    js_inf.own_scope_variable_types(iife, "proj.jquery", cs.SupportedLanguage.JS)
    assert written_checks == 0


def test_find_ending_with_dotted_suffix_uses_tail_index_not_full_scan() -> None:
    """A dotted suffix lookup must consult the tail simple-name bucket rather
    than scanning every entry in the registry (issue #3823)."""
    lookup: SimpleNameLookup = defaultdict(set)
    trie = FunctionRegistryTrie(simple_name_lookup=lookup)
    for i in range(2000):
        trie.insert(f"proj.mod_{i}.Other_{i}.fn_{i}", NodeType.FUNCTION)
    trie.insert("proj.pkg.Target.Run", NodeType.METHOD)

    counted = _counting_dict(trie._entries)
    trie._entries = counted

    assert trie.find_ending_with("Target.Run") == ["proj.pkg.Target.Run"]
    assert trie.find_ending_with("Target.Missing") == []
    assert counted.iter_count == 0


def test_find_with_prefix_and_suffix_uses_tail_index_not_subtree_dfs(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Prefix+suffix lookups must filter the tail bucket instead of DFS-walking
    the entire prefix subtree (issue #3823)."""
    lookup: SimpleNameLookup = defaultdict(set)
    trie = FunctionRegistryTrie(simple_name_lookup=lookup)
    for i in range(2000):
        trie.insert(f"proj.bigpkg.file_{i}.Other_{i}", NodeType.FUNCTION)
    trie.insert("proj.bigpkg.file_target.Target", NodeType.FUNCTION)

    dfs_calls = 0
    orig_collect = FunctionRegistryTrie._collect_from_subtree

    def counted_collect(
        self_trie: FunctionRegistryTrie,
        node: TrieNode,
        filter_fn: Callable[[QualifiedName], bool] | None = None,
    ) -> list[tuple[QualifiedName, NodeType]]:
        nonlocal dfs_calls
        dfs_calls += 1
        return orig_collect(self_trie, node, filter_fn)

    monkeypatch.setattr(FunctionRegistryTrie, "_collect_from_subtree", counted_collect)

    assert trie.find_with_prefix_and_suffix("proj.bigpkg", "Target") == [
        "proj.bigpkg.file_target.Target"
    ]
    assert trie.find_with_prefix_and_suffix("proj.bigpkg", "Missing") == []
    assert dfs_calls == 0


def test_try_resolve_package_member_avoids_full_package_subtree_scan(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Go package-member resolution must not walk the entire package subtree via
    find_with_prefix (issue #3823)."""
    engine, registry = _make_type_inference(tmp_path)
    for i in range(500):
        registry.insert(f"proj.pkg.file_{i}.Other_{i}", NodeType.FUNCTION)
    registry.insert("proj.pkg.helper.Helper", NodeType.FUNCTION)

    resolver = CallResolver(
        function_registry=registry,
        import_processor=engine.import_processor,
        type_inference=engine,
        class_inheritance={},
    )

    prefix_walks = 0
    orig_find_with_prefix = FunctionRegistryTrie.find_with_prefix

    def counted_find_with_prefix(
        self_trie: FunctionRegistryTrie, prefix: str
    ) -> list[tuple[str, NodeType]]:
        nonlocal prefix_walks
        prefix_walks += 1
        return orig_find_with_prefix(self_trie, prefix)

    monkeypatch.setattr(
        FunctionRegistryTrie, "find_with_prefix", counted_find_with_prefix
    )

    resolved = resolver._try_resolve_package_member(
        "proj.pkg", "Helper", cs.SupportedLanguage.GO
    )
    assert resolved == (NodeType.FUNCTION, "proj.pkg.helper.Helper")
    assert prefix_walks == 0


def test_verify_internal_import_target_is_linear_in_imports_not_modules(
    tmp_path: Path,
) -> None:
    """Flushing K unresolved internal imports against M known modules must not
    scan all M modules on every import (issue #3823)."""
    lookup: SimpleNameLookup = defaultdict(set)
    registry = FunctionRegistryTrie(simple_name_lookup=lookup)
    ingestor = MagicMock()
    import_proc = ImportProcessor(
        repo_path=tmp_path,
        project_name="proj",
        ingestor=ingestor,
        function_registry=registry,
    )

    known_raw = {f"proj.pkg_{i}.mod_{i}": f"pkg_{i}/mod_{i}.go" for i in range(300)}
    known = _counting_dict(known_raw)
    for j in range(120):
        import_proc._deferred_import_edges.append(
            DeferredImportEdge(
                module_qn="proj.pkg_0.mod_0",
                full_name=f"proj.missing_{j}.target_{j}",
                language=cs.SupportedLanguage.GO,
            )
        )

    import_proc.flush_deferred_import_edges(known)
    # Linear indexing scans known_module_paths a small constant number of times,
    # never once per queued import.
    assert known.iter_count <= 10


def test_emit_type_edges_memoizes_repeated_annotations_in_module(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Repeated annotations in the same module must resolve once, not once per
    function or parameter (issue #3823)."""
    lookup: SimpleNameLookup = defaultdict(set)
    registry = FunctionRegistryTrie(simple_name_lookup=lookup)
    registry.insert("proj.pkg.Ctx", NodeType.CLASS)
    resolver = type_facts.TypeReferenceResolver(registry, {}, "proj")
    ingestor = MagicMock()

    pending = [
        PendingTypeFact(
            label=cs.NodeLabel.FUNCTION.value,
            qualified_name=f"proj.pkg.fn_{i}",
            module_qn="proj.pkg",
            return_type="Ctx",
            param_types=["Ctx", "string"],
            path="pkg/a.go",
        )
        for i in range(100)
    ]

    calls = 0
    orig_resolve = resolver.resolve_annotation

    def counted_resolve(
        annotation: str,
        module_qn: str,
        path: str | None = None,
        resolved_targets: frozenset[str] = frozenset(),
        requeued: bool = False,
    ) -> list[str]:
        nonlocal calls
        calls += 1
        return orig_resolve(annotation, module_qn, path, resolved_targets, requeued)

    monkeypatch.setattr(resolver, "resolve_annotation", counted_resolve)

    emitted = type_facts.emit_type_edges(pending, resolver, ingestor)
    assert emitted == 200
    assert calls <= 4


def test_emit_type_edges_revalidates_cached_miss_after_imports_load() -> None:
    """A cached annotation miss before a requeued module's imports are loaded
    must not hide a later parameter binding once another annotation in the same
    module triggers import restoration (PR #3857 review)."""
    lookup: SimpleNameLookup = defaultdict(set)
    registry = FunctionRegistryTrie(simple_name_lookup=lookup)
    registry.insert("proj.models.Trigger", NodeType.CLASS)
    registry.insert("proj.models.NewType", NodeType.CLASS)
    imports: dict[str, dict[str, str]] = {}
    resolver = type_facts.TypeReferenceResolver(registry, imports, "proj")

    def restore_imports(module_qn: str) -> None:
        if module_qn == "proj.unchanged":
            imports[module_qn] = {
                "Trigger": "proj.models.Trigger",
                "Alias": "proj.models.NewType",
            }

    resolver.join_unparsed({"proj.unchanged.fn", "proj.unchanged.fn2"}, restore_imports)
    ingestor = MagicMock()

    pending = [
        PendingTypeFact(
            label=cs.NodeLabel.FUNCTION.value,
            qualified_name="proj.unchanged.fn",
            module_qn="proj.unchanged",
            return_type="Alias",
            param_types=["Trigger", "Alias"],
            path="unchanged.py",
        ),
        PendingTypeFact(
            label=cs.NodeLabel.FUNCTION.value,
            qualified_name="proj.unchanged.fn2",
            module_qn="proj.unchanged",
            return_type="Alias",
            param_types=[],
            path="unchanged.py",
        ),
    ]

    type_facts.emit_type_edges(pending, resolver, ingestor)

    accepts_targets = {
        call.args[2][2]
        for call in ingestor.ensure_relationship_batch.call_args_list
        if call.args[1] == cs.RelationshipType.ACCEPTS
    }
    returns_targets = {
        (call.args[0][2], call.args[2][2])
        for call in ingestor.ensure_relationship_batch.call_args_list
        if call.args[1] == cs.RelationshipType.RETURNS
    }
    assert accepts_targets == {"proj.models.Trigger", "proj.models.NewType"}
    assert returns_targets == {("proj.unchanged.fn2", "proj.models.NewType")}


def test_emit_type_edges_does_not_cache_partial_compound_annotation_as_loaded() -> None:
    """When a compound annotation like `Alias | Trigger` misses `Alias` before
    `Trigger` restores imports, the partial result must not be cached under
    `has_imports=True` and hide `Alias` from a later identical fact (PR #3857)."""
    lookup: SimpleNameLookup = defaultdict(set)
    registry = FunctionRegistryTrie(simple_name_lookup=lookup)
    registry.insert("proj.models.Trigger", NodeType.CLASS)
    registry.insert("proj.models.NewType", NodeType.CLASS)
    imports: dict[str, dict[str, str]] = {}
    resolver = type_facts.TypeReferenceResolver(registry, imports, "proj")

    def restore_imports(module_qn: str) -> None:
        if module_qn == "proj.unchanged":
            imports[module_qn] = {
                "Trigger": "proj.models.Trigger",
                "Alias": "proj.models.NewType",
            }

    resolver.join_unparsed(
        {"proj.unchanged.fn1", "proj.unchanged.fn2"}, restore_imports
    )
    ingestor = MagicMock()

    pending = [
        PendingTypeFact(
            label=cs.NodeLabel.FUNCTION.value,
            qualified_name="proj.unchanged.fn1",
            module_qn="proj.unchanged",
            return_type="Alias | Trigger",
            param_types=[],
            path="unchanged.py",
        ),
        PendingTypeFact(
            label=cs.NodeLabel.FUNCTION.value,
            qualified_name="proj.unchanged.fn2",
            module_qn="proj.unchanged",
            return_type="Alias | Trigger",
            param_types=[],
            path="unchanged.py",
        ),
    ]

    type_facts.emit_type_edges(pending, resolver, ingestor)

    fn2_returns = {
        call.args[2][2]
        for call in ingestor.ensure_relationship_batch.call_args_list
        if call.args[1] == cs.RelationshipType.RETURNS
        and call.args[0][2] == "proj.unchanged.fn2"
    }
    assert fn2_returns == {"proj.models.NewType", "proj.models.Trigger"}


def test_scan_invoked_parameters_skips_leaves_and_stops_early(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Callable-parameter scanning must skip anonymous/leaf tokens and stop once
    every candidate parameter has been observed (issue #3823)."""
    filler = "\n".join(f"  x{i} := {i} + 1" for i in range(120))
    source = f"package p\nfunc run(cb func()) {{\n  cb()\n{filler}\n}}\n".encode()
    tree = PARSERS[cs.SupportedLanguage.GO].parse(source)
    func_node = next(
        node
        for node in _iter_nodes(tree.root_node)
        if node.type == cs.TS_GO_FUNCTION_DECLARATION
    )

    bare_calls = 0
    orig_bare = parser_utils._bare_call_name

    def counted_bare(
        node: Node, config: parser_utils._CallableScanConfig
    ) -> str | None:
        nonlocal bare_calls
        bare_calls += 1
        return orig_bare(node, config)

    monkeypatch.setattr(parser_utils, "_bare_call_name", counted_bare)

    indices = parser_utils.python_callable_parameter_indices(
        func_node, cs.SupportedLanguage.GO
    )
    assert indices == {"cb": 0}
    assert bare_calls <= 15


def test_go_interface_covering_uses_rarest_method_bucket(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Interface covering must intersect from the rarest method bucket rather
    than the lexicographically smallest method name (issue #3823)."""
    sig = (go_ifaces.GoSignature((), ()),)
    common_key = ("", "AlphaCommon")
    rare_key = ("", "ZetaRare")
    types: dict[str, go_ifaces.GoMethodSet] = {
        f"proj.p.T{i}": {common_key: sig} for i in range(200)
    }
    types["proj.p.Match"] = {common_key: sig, rare_key: sig}
    interfaces = {
        "proj.p.Iface": (
            go_ifaces.GoBuildSet({common_key: sig, rare_key: sig}, ALWAYS),
        )
    }

    cover_checks = 0
    orig_covers = go_ifaces._covers

    def counted_covers(
        methods: go_ifaces.GoMethodSet, required: go_ifaces.GoMethodSet
    ) -> bool:
        nonlocal cover_checks
        cover_checks += 1
        return orig_covers(methods, required)

    monkeypatch.setattr(go_ifaces, "_covers", counted_covers)

    found = list(go_ifaces.covering(interfaces, types))
    assert len(found) == 1
    assert found[0][0] == "proj.p.Match"
    assert cover_checks <= 2
