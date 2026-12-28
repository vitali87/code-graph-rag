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
from codebase_rag.parsers import call_resolver, type_facts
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


def test_js_scope_memoization_and_own_scope_skip(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Nested functions inside one outer IIFE memoize enclosing scope scans.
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
    assert parent_block.parent is not None
    outer_span = (parent_block.parent.start_byte, parent_block.parent.end_byte)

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

    with monkeypatch.context() as mp:
        mp.setattr(js_ts_utils, "js_ts_own_scope_names", counted_own)
        mp.setattr(js_ts_utils, "js_ts_assigned_names", counted_assigned)
        for func_node in nested_funcs:
            engine.build_local_variable_type_map(
                func_node, "proj.jquery", cs.SupportedLanguage.JS
            )
    assert own_outer_calls <= 1
    assert assigned_outer_calls <= 1

    # Enclosing JS function with no typed locals skips nested function write checks.
    funcs_src2 = "\n".join(f"  function fn{i}() {{ x = y; z = w; }}" for i in range(80))
    source2 = (
        f"(function(global) {{\n  var plain = 1;\n{funcs_src2}\n}})(window);\n".encode()
    )
    tree2 = PARSERS[cs.SupportedLanguage.JS].parse(source2)
    iife = next(
        node
        for node in _iter_nodes(tree2.root_node)
        if node.type == cs.TS_FUNCTION_EXPRESSION
    )
    engine2, _ = _make_type_inference(tmp_path)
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

    with monkeypatch.context() as mp:
        mp.setattr(JsTypeInferenceEngine, "_js_written_in_own_scope", counted_written)
        engine2.js_type_inference.own_scope_variable_types(
            iife, "proj.jquery", cs.SupportedLanguage.JS
        )
    assert written_checks == 0


def test_registry_trie_imports_callable_scan_and_go_interfaces(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # 1. Dotted suffix lookup uses tail index without scanning _entries.
    trie1 = FunctionRegistryTrie(simple_name_lookup=defaultdict(set))
    for i in range(2000):
        trie1.insert(f"proj.mod_{i}.Other_{i}.fn_{i}", NodeType.FUNCTION)
    trie1.insert("proj.pkg.Target.Run", NodeType.METHOD)
    counted = _counting_dict(trie1._entries)
    trie1._entries = counted
    assert trie1.find_ending_with("Target.Run") == ["proj.pkg.Target.Run"]
    assert trie1.find_ending_with("Target.Missing") == []
    assert counted.iter_count == 0

    # 2. Prefix+suffix lookup uses tail bucket instead of subtree DFS.
    trie2 = FunctionRegistryTrie(simple_name_lookup=defaultdict(set))
    for i in range(2000):
        trie2.insert(f"proj.bigpkg.file_{i}.Other_{i}", NodeType.FUNCTION)
    trie2.insert("proj.bigpkg.file_target.Target", NodeType.FUNCTION)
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

    with monkeypatch.context() as mp:
        mp.setattr(FunctionRegistryTrie, "_collect_from_subtree", counted_collect)
        assert trie2.find_with_prefix_and_suffix("proj.bigpkg", "Target") == [
            "proj.bigpkg.file_target.Target"
        ]
        assert trie2.find_with_prefix_and_suffix("proj.bigpkg", "Missing") == []
    assert dfs_calls == 0

    # 3. Go package-member resolution avoids full package subtree scan.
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

    with monkeypatch.context() as mp:
        mp.setattr(FunctionRegistryTrie, "find_with_prefix", counted_find_with_prefix)
        resolved = resolver._try_resolve_package_member(
            "proj.pkg", "Helper", cs.SupportedLanguage.GO
        )
    assert resolved == (NodeType.FUNCTION, "proj.pkg.helper.Helper")
    assert prefix_walks == 0

    # 4. Deferred import flushing is linear in imports, not modules.
    import_proc = ImportProcessor(
        repo_path=tmp_path,
        project_name="proj",
        ingestor=MagicMock(),
        function_registry=FunctionRegistryTrie(simple_name_lookup=defaultdict(set)),
    )
    known = _counting_dict(
        {f"proj.pkg_{i}.mod_{i}": f"pkg_{i}/mod_{i}.go" for i in range(300)}
    )
    for j in range(120):
        import_proc._deferred_import_edges.append(
            DeferredImportEdge(
                module_qn="proj.pkg_0.mod_0",
                full_name=f"proj.missing_{j}.target_{j}",
                language=cs.SupportedLanguage.GO,
            )
        )
    import_proc.flush_deferred_import_edges(known)
    assert known.iter_count <= 10

    # 5. Callable-parameter scanning skips leaves and stops early.
    filler = "\n".join(f"  x{i} := {i} + 1" for i in range(120))
    go_src = f"package p\nfunc run(cb func()) {{\n  cb()\n{filler}\n}}\n".encode()
    go_tree = PARSERS[cs.SupportedLanguage.GO].parse(go_src)
    go_func = next(
        node
        for node in _iter_nodes(go_tree.root_node)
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

    with monkeypatch.context() as mp:
        mp.setattr(parser_utils, "_bare_call_name", counted_bare)
        indices = parser_utils.python_callable_parameter_indices(
            go_func, cs.SupportedLanguage.GO
        )
    assert indices == {"cb": 0}
    assert bare_calls <= 15

    # 6. Go interface covering intersects from rarest method bucket.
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

    with monkeypatch.context() as mp:
        mp.setattr(go_ifaces, "_covers", counted_covers)
        found = list(go_ifaces.covering(interfaces, types))
    assert len(found) == 1
    assert found[0][0] == "proj.p.Match"
    assert cover_checks <= 2


def test_emit_type_edges_memoization_and_revalidation(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # 1. Repeated annotations in the same module resolve once.
    reg1 = FunctionRegistryTrie(simple_name_lookup=defaultdict(set))
    reg1.insert("proj.pkg.Ctx", NodeType.CLASS)
    res1 = type_facts.TypeReferenceResolver(reg1, {}, "proj")
    pending1 = [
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
    orig_resolve = res1.resolve_annotation

    def counted_resolve(
        annotation: str,
        module_qn: str,
        path: str | None = None,
        resolved_targets: frozenset[str] = frozenset(),
        requeued: bool = False,
        scope_qn: str | None = None,
    ) -> list[str]:
        nonlocal calls
        calls += 1
        return orig_resolve(
            annotation, module_qn, path, resolved_targets, requeued, scope_qn
        )

    monkeypatch.setattr(res1, "resolve_annotation", counted_resolve)
    assert type_facts.emit_type_edges(pending1, res1, MagicMock()) == 200
    assert calls <= 4

    # 2. Cached miss before import restoration is revalidated once imports load.
    def _setup_unparsed() -> tuple[type_facts.TypeReferenceResolver, MagicMock]:
        reg = FunctionRegistryTrie(simple_name_lookup=defaultdict(set))
        reg.insert("proj.models.Trigger", NodeType.CLASS)
        reg.insert("proj.models.NewType", NodeType.CLASS)
        imports: dict[str, dict[str, str]] = {}
        resolver = type_facts.TypeReferenceResolver(reg, imports, "proj")

        def restore_imports(module_qn: str) -> None:
            if module_qn == "proj.unchanged":
                imports[module_qn] = {
                    "Trigger": "proj.models.Trigger",
                    "Alias": "proj.models.NewType",
                }

        resolver.join_unparsed(
            {"proj.unchanged.fn", "proj.unchanged.fn1", "proj.unchanged.fn2"},
            restore_imports,
        )
        return resolver, MagicMock()

    res2, ing2 = _setup_unparsed()
    type_facts.emit_type_edges(
        [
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
        ],
        res2,
        ing2,
    )
    assert {
        call.args[2][2]
        for call in ing2.ensure_relationship_batch.call_args_list
        if call.args[1] == cs.RelationshipType.ACCEPTS
    } == {"proj.models.Trigger", "proj.models.NewType"}
    assert {
        (call.args[0][2], call.args[2][2])
        for call in ing2.ensure_relationship_batch.call_args_list
        if call.args[1] == cs.RelationshipType.RETURNS
    } == {("proj.unchanged.fn2", "proj.models.NewType")}

    # 3. Partial compound annotation miss is not cached under has_imports=True.
    res3, ing3 = _setup_unparsed()
    type_facts.emit_type_edges(
        [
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
        ],
        res3,
        ing3,
    )
    assert {
        call.args[2][2]
        for call in ing3.ensure_relationship_batch.call_args_list
        if call.args[1] == cs.RelationshipType.RETURNS
        and call.args[0][2] == "proj.unchanged.fn2"
    } == {"proj.models.NewType", "proj.models.Trigger"}


def test_lua_module_members_share_a_walk_until_a_relevant_edit(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    engine, registry = _make_type_inference(tmp_path)
    resolver = CallResolver(
        function_registry=registry,
        import_processor=engine.import_processor,
        type_inference=engine,
        class_inheritance={},
    )
    for n in range(200):
        registry.insert(f"proj.util.M.F{n}", NodeType.FUNCTION)
    registry.insert("proj.util", NodeType.MODULE)
    registry.insert("proj.util.M:run", NodeType.METHOD)
    registry.insert("proj.util.nested.M.run", NodeType.FUNCTION)
    registry.insert("proj.util.direct", NodeType.FUNCTION)
    walks = 0
    find = FunctionRegistryTrie.find_with_prefix

    def counted(self: FunctionRegistryTrie, prefix: str) -> list[tuple[str, NodeType]]:
        nonlocal walks
        walks += 1
        return find(self, prefix)

    monkeypatch.setattr(FunctionRegistryTrie, "find_with_prefix", counted)

    def lookup(name: str) -> tuple[str, str] | None:
        return resolver._try_resolve_package_member(
            "proj.util", name, cs.SupportedLanguage.LUA
        )

    for n in range(200):
        assert lookup(f"F{n}") == (NodeType.FUNCTION, f"proj.util.M.F{n}")
    assert lookup("run") == (NodeType.METHOD, "proj.util.M:run")
    assert lookup("direct") is None
    assert lookup("util") is None
    assert lookup("missing") is None
    registry.insert("proj.other.M.new", NodeType.FUNCTION)
    assert lookup("run") == (NodeType.METHOD, "proj.util.M:run")
    assert walks <= 1

    registry.insert("proj.util.A.run", NodeType.FUNCTION)
    assert lookup("run") == (NodeType.FUNCTION, "proj.util.A.run")
    assert resolver.last_resolution == cs.EdgeResolution.HEURISTIC
    del registry["proj.util.A.run"]
    assert lookup("run") == (NodeType.METHOD, "proj.util.M:run")
    del registry["proj.util.M:run"]
    assert lookup("run") is None
    registry.insert("proj.util.M:missing", NodeType.METHOD)
    assert lookup("missing") == (NodeType.METHOD, "proj.util.M:missing")


def _php_resolver(
    tmp_path: Path, namespaces: dict[str, str]
) -> tuple[CallResolver, FunctionRegistryTrie]:
    engine, registry = _make_type_inference(tmp_path)
    engine.import_processor.php_module_namespaces.update(namespaces)
    resolver = CallResolver(
        function_registry=registry,
        import_processor=engine.import_processor,
        type_inference=engine,
        class_inheritance={},
    )
    return resolver, registry


def test_php_namespace_imports_fold_each_module_namespace_once(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    modules = 200
    resolver, registry = _php_resolver(
        tmp_path, {f"proj.file_{i}": f"App.Ns{i}" for i in range(modules)}
    )
    for i in range(modules):
        registry.insert(f"proj.file_{i}.Box", NodeType.CLASS)
    folds = 0
    fold = call_resolver._php_fold

    def counted_fold(name: str) -> str:
        nonlocal folds
        folds += 1
        return fold(name)

    monkeypatch.setattr(call_resolver, "_php_fold", counted_fold)

    # Each reference names its class in another case, as PHP allows.
    resolved = [
        resolver._php_target_for_namespace_import(f"app.NS{i}.Box", NodeType.CLASS)
        for i in range(modules)
    ]

    assert resolved == [f"proj.file_{i}.Box" for i in range(modules)]
    # One fold per module and one per reference, not one per pair of them.
    assert folds <= 3 * modules


def test_php_namespace_a_file_left_no_longer_resolves(tmp_path: Path) -> None:
    resolver, registry = _php_resolver(tmp_path, {"proj.box": "App.Old"})
    registry.insert("proj.box.Box", NodeType.CLASS)
    assert (
        resolver._php_target_for_namespace_import("App.Old.Box", NodeType.CLASS)
        == "proj.box.Box"
    )

    # The file is parsed again with another `namespace` line.
    resolver.import_processor.php_module_namespaces["proj.box"] = "App.New"
    resolver.reset_resolution_caches()

    assert (
        resolver._php_target_for_namespace_import("App.Old.Box", NodeType.CLASS) is None
    )
    assert (
        resolver._php_target_for_namespace_import("App.New.Box", NodeType.CLASS)
        == "proj.box.Box"
    )
