"""A Python property invokes only the accessor used at each site (#2476)."""

from pathlib import Path
from unittest.mock import MagicMock

from codebase_rag import constants as cs
from codebase_rag.tests.conftest import create_and_run_updater, get_relationships
from codebase_rag.tests.test_incremental_interface_skip import (
    PROJECT,
    _calls,
    _clean,
    _edit_after_cache,
    _materialise,
    _sync,
    _updater,
)
from evals.cgr_graph import _StatefulIngestor

_ACCOUNT = """class Account:
    @property
    def balance(self): return self._balance
    @balance.setter
    def balance(self, amount): self._balance = amount
    @balance.deleter
    def balance(self): del self._balance
"""
_GET = "p.bank.Account.balance"
_SET = f"{_GET}@5"
_DELETE = f"{_GET}@7"


def _sites(path: Path, store: MagicMock, source: str) -> list[tuple[int, str, str]]:
    root = path / "p"
    root.mkdir()
    (root / "bank.py").write_text(source, encoding="utf-8")
    create_and_run_updater(root, store, skip_if_missing=cs.SupportedLanguage.PYTHON)
    return sorted(
        (
            edge.kwargs["properties"][cs.KEY_LINE],
            edge.args[2][2],
            edge.kwargs["properties"][cs.KEY_RESOLUTION],
        )
        for edge in get_relationships(store, cs.RelationshipType.CALLS)
        if ".balance" in edge.args[2][2]
    )


def test_each_read_write_update_and_delete_keeps_its_site(
    tmp_path: Path, mock_ingestor: MagicMock
) -> None:
    sites = _sites(
        tmp_path,
        mock_ingestor,
        _ACCOUNT
        + """def write(a: Account):
    a.balance = 5
def read(a: Account):
    return a.balance
def both():
    a = Account()
    a.balance = 7
    return a.balance
def update(a: Account):
    a.balance += 1
def clear(a: Account):
    del a.balance
""",
    )
    assert sites == [
        (9, _SET, "exact"),
        (11, _GET, "exact"),
        (14, _SET, "exact"),
        (15, _GET, "exact"),
        (17, _GET, "exact"),
        (17, _SET, "exact"),
        (19, _DELETE, "exact"),
    ]


def test_nested_targets_read_the_receiver_and_set_only_the_target(
    tmp_path: Path, mock_ingestor: MagicMock
) -> None:
    sites = _sites(
        tmp_path,
        mock_ingestor,
        _ACCOUNT
        + """def nested(a: Account, seq, ctx):
    a.balance, other = seq
    a.balance[0] = 0
    a.balance.item = 1
    del a.balance[0]
    del (a.balance), other
    (a.balance) += 2
    a.balance: int
    for a.balance in seq: pass
    with ctx as a.balance: pass
    a.balance = a.balance
""",
    )
    assert sites == [
        (9, _SET, "exact"),
        (10, _GET, "exact"),
        (11, _GET, "exact"),
        (12, _GET, "exact"),
        (13, _DELETE, "exact"),
        (14, _GET, "exact"),
        (14, _SET, "exact"),
        (16, _SET, "exact"),
        (17, _SET, "exact"),
        (18, _GET, "exact"),
        (18, _SET, "exact"),
    ]


def test_inherited_and_read_only_accessors(
    tmp_path: Path, mock_ingestor: MagicMock
) -> None:
    sites = _sites(
        tmp_path,
        mock_ingestor,
        _ACCOUNT
        + """class Bank(Account):
    def credit(self):
        self.balance += 1
        del self.balance
class Summary:
    @property
    def balance(self): return 0
    def reset(self):
        self.balance = 0
        del self.balance
        return self.balance
""",
    )
    assert sites == [
        (10, _GET, "exact"),
        (10, _SET, "exact"),
        (11, _DELETE, "exact"),
        (18, "p.bank.Summary.balance", "exact"),
    ]


def test_unchanged_accessors_are_restored_from_their_decorators(tmp_path: Path) -> None:
    root = tmp_path / PROJECT
    before = "from bank import Account\n\ndef use(a: Account):\n    return a.balance\n"
    after = before.replace("return a.balance", "a.balance = 7\n    del a.balance")
    parsed, synced = _sync(
        root, {"bank.py": _ACCOUNT, "use.py": before}, {"use.py": after}
    )
    assert parsed == {"use.py"}
    assert _calls(synced, "proj.use.use") == {
        "proj.bank.Account.balance@5",
        "proj.bank.Account.balance@7",
    }
    assert synced == _clean(root)


def test_replacing_a_getter_keeps_the_setter_and_the_new_getter(
    tmp_path: Path, mock_ingestor: MagicMock
) -> None:
    sites = _sites(
        tmp_path,
        mock_ingestor,
        _ACCOUNT
        + """    @balance.getter
    def balance(self): return self._balance + 1
def use(a: Account):
    a.balance = 0
    return a.balance
""",
    )
    assert sites == [(11, _SET, "exact"), (12, f"{_GET}@9", "exact")]


def test_a_new_property_drops_the_older_ones_accessors(
    tmp_path: Path, mock_ingestor: MagicMock
) -> None:
    sites = _sites(
        tmp_path,
        mock_ingestor,
        _ACCOUNT
        + """    @property
    def balance(self): return 0
    @balance.deleter
    def balance(self): pass
def use(a: Account):
    a.balance = 0
    del a.balance
    return a.balance
""",
    )
    assert sites == [(14, f"{_GET}@11", "exact"), (15, f"{_GET}@9", "exact")]


def test_a_scripts_accessors_are_restored_too(tmp_path: Path) -> None:
    # Only its first line says that `bank` is Python.
    root = tmp_path / PROJECT
    _materialise(root, {"bank": f"#!/usr/bin/env python3\n{_ACCOUNT}", "use.py": ""})
    store = _StatefulIngestor()
    _updater(store, root).run(force=True)
    _edit_after_cache(root, {"use.py": "x = 1\n"})
    updater = _updater(store, root)
    updater.run()
    assert updater._reparsed_file_keys == {"use.py"}
    balance = "proj.bank.script.Account.balance"
    assert [
        updater.function_registry.python_property_target(balance, role)
        for role in (
            cs.PY_PROPERTY_GETTER,
            cs.PY_PROPERTY_SETTER,
            cs.PY_PROPERTY_DELETER,
        )
    ] == [balance, f"{balance}@6", f"{balance}@8"]
