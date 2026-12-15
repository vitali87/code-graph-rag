from collections import defaultdict
from collections.abc import Iterator

from codebase_rag.parsers.call_processor import CallProcessor

_Slot = tuple[str, str]


class _Sources(set[_Slot]):
    scans = 0

    def __iter__(self) -> Iterator[_Slot]:
        self.scans += 1
        return super().__iter__()


def test_reverse_chain_reads_each_forwarding_list_once() -> None:
    slots = [(f"wrap{i}", "cb") for i in range(33)]
    seeds = defaultdict(set, {slots[-1]: {"callback"}})
    sources = [_Sources([slot]) for slot in slots[1:]]
    edges = defaultdict(set, zip(slots[:-1], sources, strict=True))

    actual = CallProcessor._propagate_flow_bindings(seeds, edges)
    assert actual == dict.fromkeys(slots, {"callback"})
    assert sum(group.scans for group in sources) <= len(sources)


def test_only_reachable_callbacks_survive_a_cycle_and_a_removed_seed() -> None:
    a, b, c, d, e = [(name, "cb") for name in "abcde"]
    edges = defaultdict(set, {a: {b}, b: {a, c}, d: {d}, e: {("unknown", "cb")}})
    seeds = defaultdict(set, {a: {"first"}, c: {"second"}})
    both = {"first", "second"}
    assert CallProcessor._propagate_flow_bindings(seeds, edges) == {
        a: both,
        b: both,
        c: {"second"},
        d: set(),
        e: set(),
    }
    assert seeds[a] == {"first"}
    del seeds[c]
    assert CallProcessor._propagate_flow_bindings(seeds, edges) == {
        a: {"first"},
        b: {"first"},
        d: set(),
        e: set(),
    }
