# Same-named declarations in the structural (ast-grep) tier (issue #2589).
# Every Swift/Kotlin/Solidity definition used to be qualified `<module>.<name>`,
# so overloads, methods of different types and a top-level function sharing a
# name MERGEd onto one node carrying the last one's lines, methods hung off the
# Module instead of their type, and a Swift `extension T` rewrote T's Class
# node with the extension's location. These languages now name members the way
# the tree-sitter tier does: `<module>.<Type>.<member>` with DEFINES_METHOD
# from the type, nested functions under their enclosing function, and the
# function registry's `@line` variant for a true duplicate. Haskell equations
# in one local group are combined before naming its nested functions.


from __future__ import annotations

from pathlib import Path
from unittest.mock import MagicMock

from codebase_rag import constants as cs
from codebase_rag.graph_updater import GraphUpdater
from codebase_rag.parser_loader import load_parsers
from codebase_rag.parsers.ast_grep_tier import AstGrepTier, load_pattern_configs

PROJECT = "proj"


CLASS = cs.NodeLabel.CLASS.value


FUNCTION = cs.NodeLabel.FUNCTION.value


METHOD = cs.NodeLabel.METHOD.value


MODULE = cs.NodeLabel.MODULE.value


DEFINES = cs.RelationshipType.DEFINES.value


DEFINES_METHOD = cs.RelationshipType.DEFINES_METHOD.value


_DEFINITION_LABELS = {CLASS, FUNCTION, METHOD}


_CONTAINMENT = {DEFINES, DEFINES_METHOD}


Node = tuple[str, str, int]


Edge = tuple[str, str, str, str, str]


def _index(tmp_path: Path, name: str, source: str) -> tuple[MagicMock, str]:
    """Run the tier over one file; return the mock and the file's module qn."""
    (tmp_path / name).write_text(source, encoding="utf-8")
    mock = MagicMock()
    AstGrepTier(mock, tmp_path, PROJECT).process_file(tmp_path / name, {})
    stem, _, suffix = name.rpartition(".")
    return mock, f"{PROJECT}.{stem}_{suffix}"


def _short(qn: str, module_qn: str) -> str | None:
    """The qn below `module_qn`, `<module>` for the module, None if outside it."""
    if qn == module_qn:
        return "<module>"
    prefix = f"{module_qn}{cs.SEPARATOR_DOT}"
    return qn.removeprefix(prefix) if qn.startswith(prefix) else None


def _nodes(mock: MagicMock, module_qn: str) -> list[Node]:
    """(label, qn below the module, start line) per emission, repeats kept.

    A list rather than a set: two emissions of one qn are exactly the MERGE
    this issue is about, and a set would hide them.
    """
    nodes: list[Node] = []
    for c in mock.ensure_node_batch.call_args_list:
        if str(c.args[0]) not in _DEFINITION_LABELS:
            continue
        short = _short(c.args[1][cs.KEY_QUALIFIED_NAME], module_qn)
        if short is not None:
            nodes.append((str(c.args[0]), short, c.args[1][cs.KEY_START_LINE]))
    return nodes


def _edges(mock: MagicMock, module_qn: str) -> set[Edge]:
    edges: set[Edge] = set()
    for c in mock.ensure_relationship_batch.call_args_list:
        parent = _short(c.args[0][2], module_qn)
        child = _short(c.args[2][2], module_qn)
        if str(c.args[1]) in _CONTAINMENT and parent and child:
            edges.add(
                (str(c.args[0][0]), parent, str(c.args[1]), str(c.args[2][0]), child)
            )
    return edges


SESSION_SWIFT = """import Foundation

open class Session {
    let name: String
    init(name: String) { self.name = name }

    func request(_ url: String) -> String { url }
    func request(_ url: String, method: String) -> String { method + url }
    func download(_ url: String) -> String { url }
}

extension Session: CustomStringConvertible {
    public var description: String { name }
    func request(for id: Int) -> String { String(id) }
}

func request(_ s: Session) -> String { s.request("x") }
"""


def test_swift_overloads_members_and_top_level_stay_distinct(tmp_path: Path) -> None:
    mock, module_qn = _index(tmp_path, "Session.swift", SESSION_SWIFT)
    assert sorted(_nodes(mock, module_qn)) == sorted(
        [
            (CLASS, "Session", 3),
            (METHOD, "Session.init", 5),
            (METHOD, "Session.request", 7),
            (METHOD, "Session.request@8", 8),
            (METHOD, "Session.download", 9),
            (METHOD, "Session.request@14", 14),
            (FUNCTION, "request", 17),
        ]
    )


def test_swift_methods_and_extension_members_hang_off_their_class(
    tmp_path: Path,
) -> None:
    mock, module_qn = _index(tmp_path, "Session.swift", SESSION_SWIFT)
    assert _edges(mock, module_qn) == {
        (MODULE, "<module>", DEFINES, CLASS, "Session"),
        (CLASS, "Session", DEFINES_METHOD, METHOD, "Session.init"),
        (CLASS, "Session", DEFINES_METHOD, METHOD, "Session.request"),
        (CLASS, "Session", DEFINES_METHOD, METHOD, "Session.request@8"),
        (CLASS, "Session", DEFINES_METHOD, METHOD, "Session.download"),
        (CLASS, "Session", DEFINES_METHOD, METHOD, "Session.request@14"),
        (MODULE, "<module>", DEFINES, FUNCTION, "request"),
    }


CLIENT_KT = """package demo

class Client(val base: String) {
    fun get(path: String): String = base + path
    fun get(path: String, retries: Int): String = base + path + retries
    fun post(path: String): String = base + path
}

fun Client.get(id: Int): String = get("/" + id)

fun get(url: String): String = url
"""


def test_kotlin_overloads_extension_function_and_top_level_stay_distinct(
    tmp_path: Path,
) -> None:
    mock, module_qn = _index(tmp_path, "Client.kt", CLIENT_KT)
    assert sorted(_nodes(mock, module_qn)) == sorted(
        [
            (CLASS, "Client", 3),
            (METHOD, "Client.get", 4),
            (METHOD, "Client.get@5", 5),
            (METHOD, "Client.post", 6),
            (METHOD, "Client.get@9", 9),
            (FUNCTION, "get", 11),
        ]
    )


def test_kotlin_extension_function_attaches_to_its_receiver_class(
    tmp_path: Path,
) -> None:
    mock, module_qn = _index(tmp_path, "Client.kt", CLIENT_KT)
    assert _edges(mock, module_qn) == {
        (MODULE, "<module>", DEFINES, CLASS, "Client"),
        (CLASS, "Client", DEFINES_METHOD, METHOD, "Client.get"),
        (CLASS, "Client", DEFINES_METHOD, METHOD, "Client.get@5"),
        (CLASS, "Client", DEFINES_METHOD, METHOD, "Client.post"),
        (CLASS, "Client", DEFINES_METHOD, METHOD, "Client.get@9"),
        (MODULE, "<module>", DEFINES, FUNCTION, "get"),
    }


ERC721_SOL = """pragma solidity ^0.8.0;

contract ERC721 {
    constructor(string memory n) {}
    function safeTransferFrom(address from, address to, uint256 id) public {}
    function safeTransferFrom(address from, address to, uint256 id, bytes memory data) public {}
    modifier onlyOwner() { _; }
}
interface IERC721 { function safeTransferFrom(address from, address to, uint256 id) external; }
library Math { function add(uint a) internal pure returns (uint) { return a; } }
function add(uint a, uint b) pure returns (uint) { return a + b; }
"""


def test_solidity_overloads_stay_distinct_under_their_contract(
    tmp_path: Path,
) -> None:
    mock, module_qn = _index(tmp_path, "ERC721.sol", ERC721_SOL)
    assert sorted(_nodes(mock, module_qn)) == sorted(
        [
            (CLASS, "ERC721", 3),
            (METHOD, "ERC721.constructor", 4),
            (METHOD, "ERC721.safeTransferFrom", 5),
            (METHOD, "ERC721.safeTransferFrom@6", 6),
            (METHOD, "ERC721.onlyOwner", 7),
            (CLASS, "IERC721", 9),
            (METHOD, "IERC721.safeTransferFrom", 9),
            (CLASS, "Math", 10),
            (METHOD, "Math.add", 10),
            (FUNCTION, "add", 11),
        ]
    )
    edges = _edges(mock, module_qn)
    assert (
        CLASS,
        "ERC721",
        DEFINES_METHOD,
        METHOD,
        "ERC721.safeTransferFrom@6",
    ) in edges
    assert (CLASS, "IERC721", DEFINES_METHOD, METHOD, "IERC721.safeTransferFrom") in (
        edges
    )
    assert (MODULE, "<module>", DEFINES, FUNCTION, "add") in edges


NESTED_SWIFT = """class Outer {
    struct Inner {
        func deep() {}
    }
}
extension Outer.Inner {
    func more() {}
}
extension Array {
    func dedupe() -> [Element] { self }
}
extension Array {
    func dedupe(by key: Int) -> [Element] { self }
}
"""


RECEIVERS_KT = """fun Int.toPx(): Int = this
fun Float.toPx(): Float = this
fun <T> List<T>.second(): T = this[1]
fun String?.orBlank(): String = this ?: ""
"""


def test_nix_attribute_sets_qualify_members_without_emitting_types(
    tmp_path: Path,
) -> None:
    source = """{lib}: let
  str = { check = x: builtins.isString x; };
  int = rec { check = x: builtins.isInt x; };
  wrapped = lib.mkOptionType { config = { check = x: true; }; };
  listOf = elem: { check = x: elem.check x; nested = { check = x: true; }; };
in { inherit str int wrapped listOf; }
"""
    graph, module = _index(tmp_path, "types.nix", source)
    assert sorted(_nodes(graph, module)) == sorted(
        [
            (FUNCTION, "str.check", 2),
            (FUNCTION, "int.check", 3),
            (FUNCTION, "wrapped.config.check", 4),
            (FUNCTION, "listOf", 5),
            (FUNCTION, "listOf.check", 5),
            (FUNCTION, "listOf.nested.check", 5),
        ]
    )
    assert (MODULE, "<module>", DEFINES, FUNCTION, "str.check") in _edges(graph, module)
    assert (FUNCTION, "listOf", DEFINES, FUNCTION, "listOf.nested.check") in _edges(
        graph, module
    )
    assert [
        c.args[1][cs.KEY_NAME]
        for c in graph.ensure_node_batch.call_args_list
        if c.args[0] == FUNCTION
    ].count("check") == 5


def test_nix_anonymous_let_bindings_keep_distinct_locations(tmp_path: Path) -> None:
    source = """[
  (let check = x: true; in check)
  (let check = x: false; in check)
]"""
    graph, module = _index(tmp_path, "lets.nix", source)
    assert _nodes(graph, module) == [(FUNCTION, "check", 2), (FUNCTION, "check@3", 3)]


def test_nix_bindings_may_be_named_like_registry_bookkeeping(tmp_path: Path) -> None:
    source = """{
  outer = x: {
    __type__ = { check = y: y; };
    __qn__ = { check = y: y; };
  };
}"""
    graph, module = _index(tmp_path, "dunder.nix", source)
    assert sorted(_nodes(graph, module)) == [
        (FUNCTION, "outer", 2),
        (FUNCTION, "outer.__qn__.check", 4),
        (FUNCTION, "outer.__type__.check", 3),
    ]


def test_haskell_workers_own_all_their_equations(tmp_path: Path) -> None:
    source = """module Lib where
size = length
total = go 0
  where
    go acc [] = acc
    go acc (x:xs) = go (acc + x) xs
count = go 0
  where
    go n [] = n
    go n (_:xs) = go (n + 1) xs
render xs = let size ys = length ys in size xs
"""
    graph, module = _index(tmp_path, "Lib.hs", source)
    assert [
        (
            _short(d[cs.KEY_QUALIFIED_NAME], module),
            d[cs.KEY_START_LINE],
            d[cs.KEY_END_LINE],
        )
        for c in graph.ensure_node_batch.call_args_list
        if c.args[0] == FUNCTION
        for d in (c.args[1],)
    ] == [
        ("size", 2, 2),
        ("total", 3, 6),
        ("total.go", 5, 6),
        ("count", 7, 10),
        ("count.go", 9, 10),
        ("render", 11, 11),
        ("render.size", 11, 11),
    ]
    assert (FUNCTION, "count", DEFINES, FUNCTION, "count.go") in _edges(graph, module)


def test_haskell_equations_do_not_join_separate_local_binding_groups(
    tmp_path: Path,
) -> None:
    graph, module = _index(
        tmp_path,
        "Lib.hs",
        """module Lib where
outer [] = go 1 where go x = x
outer xs = let go y = length y in go xs
nested xs = let go a = let go b = b in go a in go xs
""",
    )
    assert _nodes(graph, module) == [
        (FUNCTION, "outer", 2),
        (FUNCTION, "outer.go", 2),
        (FUNCTION, "outer.go@3", 3),
        (FUNCTION, "nested", 4),
        (FUNCTION, "nested.go", 4),
        (FUNCTION, "nested.go.go", 4),
    ]


def test_only_the_three_named_languages_opt_in() -> None:
    scoped = {
        config.ast_grep_id
        for config in load_pattern_configs().values()
        if config.scoped_names
    }
    assert scoped == {
        "swift",
        "kotlin",
        "solidity",
        "nix",
        "haskell",
        "elixir",
        "ruby",
        "cobol",
        "fortran",
        "pli",
        "rpg",
        "perl",
    }


def test_every_definition_is_reachable_from_its_module(tmp_path: Path) -> None:
    # A file's re-parse deletes whatever its Module reaches over
    # DEFINES/DEFINES_METHOD; a node hung off a Class the file never emits
    # would outlive every re-index.
    for name, source in (
        ("Session.swift", SESSION_SWIFT),
        ("Nested.swift", NESTED_SWIFT),
        ("Client.kt", CLIENT_KT),
        ("Ext.kt", RECEIVERS_KT),
        ("ERC721.sol", ERC721_SOL),
    ):
        mock, module_qn = _index(tmp_path, name, source)
        children: dict[str, set[str]] = {}
        for _, parent, _, _, child in _edges(mock, module_qn):
            children.setdefault(parent, set()).add(child)
        reached: set[str] = set()
        frontier = ["<module>"]
        while frontier:
            for child in children.get(frontier.pop(), ()):
                if child not in reached:
                    reached.add(child)
                    frontier.append(child)
        emitted = {qn for _, qn, _ in _nodes(mock, module_qn)}
        assert emitted == reached, (name, emitted ^ reached)


PARITY_PY = """class Client:
    def get(self, path): return path
    def get(self, path, retries): return path
    def post(self, path): return path
def get(url): return url
def outer():
    def helper(): return 1
    return helper
"""


PARITY_KT = """class Client {
    fun get(path: String) = path
    fun get(path: String, retries: Int) = path
    fun post(path: String) = path }
fun get(url: String) = url
fun outer() {
    fun helper() = 1
}
"""


def test_names_match_the_tree_sitter_tier_for_the_same_shapes(
    tmp_path: Path,
) -> None:
    (tmp_path / "shapes.py").write_text(PARITY_PY, encoding="utf-8")
    (tmp_path / "shapes.kt").write_text(PARITY_KT, encoding="utf-8")
    parsers, queries = load_parsers()
    mock = MagicMock()
    GraphUpdater(
        ingestor=mock, repo_path=tmp_path, parsers=parsers, queries=queries
    ).run()
    modules = {
        c.args[1][cs.KEY_PATH]: c.args[1][cs.KEY_QUALIFIED_NAME]
        for c in mock.ensure_node_batch.call_args_list
        if str(c.args[0]) == MODULE
    }
    python_qn, kotlin_qn = modules["shapes.py"], modules["shapes.kt"]
    assert sorted(_nodes(mock, python_qn)) == sorted(
        [
            (CLASS, "Client", 1),
            (METHOD, "Client.get", 2),
            (METHOD, "Client.get@3", 3),
            (METHOD, "Client.post", 4),
            (FUNCTION, "get", 5),
            (FUNCTION, "outer", 6),
            (FUNCTION, "outer.helper", 7),
        ]
    )
    assert sorted(_nodes(mock, kotlin_qn)) == sorted(_nodes(mock, python_qn))
    assert _edges(mock, kotlin_qn) == _edges(mock, python_qn)


def test_solidity_types_events_and_errors_keep_their_owner(tmp_path: Path) -> None:
    mock, module_qn = _index(
        tmp_path,
        "Vault.sol",
        """pragma solidity ^0.8.20;
type Price is uint256;
error Unauthorized(address caller);
contract Vault {
    struct Account { uint256 balance; }
    enum State { Open, Closed }
    event Deposited(address who, uint256 amount);
    error Locked();
    function deposit() external payable { emit Deposited(msg.sender, msg.value); }
}
interface Other { event Deposited(address who); }
""",
    )
    assert sorted(_nodes(mock, module_qn)) == sorted(
        [
            (CLASS, "Price", 2),
            (FUNCTION, "Unauthorized", 3),
            (CLASS, "Vault", 4),
            (CLASS, "Vault.Account", 5),
            (CLASS, "Vault.State", 6),
            (METHOD, "Vault.Deposited", 7),
            (METHOD, "Vault.Locked", 8),
            (METHOD, "Vault.deposit", 9),
            (CLASS, "Other", 11),
            (METHOD, "Other.Deposited", 11),
        ]
    )
    assert {
        (MODULE, "<module>", DEFINES, CLASS, "Price"),
        (MODULE, "<module>", DEFINES, FUNCTION, "Unauthorized"),
        (MODULE, "<module>", DEFINES, CLASS, "Vault.Account"),
        (MODULE, "<module>", DEFINES, CLASS, "Vault.State"),
        (CLASS, "Vault", DEFINES_METHOD, METHOD, "Vault.Deposited"),
        (CLASS, "Vault", DEFINES_METHOD, METHOD, "Vault.Locked"),
        (CLASS, "Other", DEFINES_METHOD, METHOD, "Other.Deposited"),
    } <= _edges(mock, module_qn)
