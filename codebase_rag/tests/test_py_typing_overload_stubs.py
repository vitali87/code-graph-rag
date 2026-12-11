# Python `@typing.overload` stubs (issue #2590). A stub has no runtime
# existence: the implementation that follows rebinds the name, so every call
# runs the implementation. Indexing each stub as its own definition gave the
# FIRST stub the bare qualified name (click's `decorators.command` answered
# `cgr graph definition` with a one-line `...`), pushed the implementation to
# `command@168`, and fanned every call out to all N+1 nodes as `overload`,
# which also made `rename` refuse. Stubs are now folded into the
# implementation the way C/C++ header prototypes are dropped beside their
# definition (issue #893); a stub with no implementation keeps its node.
from __future__ import annotations

import subprocess
import sys
from pathlib import Path
from unittest.mock import MagicMock

import pytest
from tree_sitter import Node

from codebase_rag import constants as cs
from codebase_rag.dead_code import collect_dead_code, default_dead_code_config
from codebase_rag.editing.rename import RenameRefused, rename
from codebase_rag.parser_loader import load_parsers
from codebase_rag.parsers.py.overloads import (
    folded_overload_stubs,
    overload_stub_names,
)
from codebase_rag.tests.conftest import create_and_run_updater
from codebase_rag.tests.test_edit_contract import PROJECT, _real_project

FUNCTION_MODULE = """{imports}


{deco}
def command(name: str) -> int: ...


{deco}
def command(name: None) -> int: ...


def command(name=None):
    def decorator(f):
        return f

    return decorator


def use():
    return command("x")
"""

METHOD_MODULE = """{imports}


class Box:
    {deco}
    def get(self, key: int) -> int: ...

    {deco}
    def get(self, key: str) -> str: ...

    def get(self, key):
        return key


def use():
    return Box().get(1)
"""


def _write(root: Path, text: str) -> Path:
    root.mkdir(parents=True, exist_ok=True)
    (root / "deco.py").write_text(text, encoding="utf-8")
    return root


def _line_of(text: str, needle: str) -> int:
    return text.splitlines().index(needle) + 1


def _defs(mock: MagicMock, label: cs.NodeLabel) -> dict[str, dict]:
    return {
        str(c.args[1][cs.KEY_QUALIFIED_NAME]): dict(c.args[1])
        for c in mock.ensure_node_batch.call_args_list
        if str(c.args[0]) == label.value
    }


def _edges(mock: MagicMock, rel: str) -> set[tuple[str, str, str | None]]:
    out: set[tuple[str, str, str | None]] = set()
    for c in mock.ensure_relationship_batch.call_args_list:
        if str(c.args[1]) != rel:
            continue
        props = (
            c.kwargs.get("properties") or (c.args[3] if len(c.args) > 3 else {}) or {}
        )
        resolution = props.get(cs.KEY_RESOLUTION)
        out.add(
            (
                str(c.args[0][2]),
                str(c.args[2][2]),
                str(resolution) if resolution is not None else None,
            )
        )
    return out


def _named[V](defs: dict[str, V], stem: str) -> dict[str, V]:
    # Every node for `stem`, its @line variants included.
    return {
        qn: props
        for qn, props in defs.items()
        if qn == stem or qn.startswith(f"{stem}{cs.DUP_QN_MARKER}")
    }


def _calls_from(mock: MagicMock, caller_suffix: str) -> set[tuple[str, str | None]]:
    return {
        (dst, how)
        for src, dst, how in _edges(mock, cs.RelationshipType.CALLS.value)
        if src.endswith(caller_suffix)
    }


# --- the implementation owns the bare name --------------------------------------


def test_function_method_and_stacked_decorator_overloads_fold(
    tmp_path: Path,
) -> None:
    spellings = (
        ("import typing as t", "@t.overload"),
        ("import typing", "@typing.overload"),
        ("from typing import overload", "@overload"),
        ("from typing import overload as ovl", "@ovl"),
        ("import typing_extensions as te", "@te.overload"),
        ("from typing_extensions import overload", "@overload"),
    )
    for idx, (imports, deco) in enumerate(spellings):
        text = FUNCTION_MODULE.format(imports=imports, deco=deco)
        root = _write(tmp_path / f"fn_{idx}" / "ovl", text)
        ing = MagicMock()
        create_and_run_updater(root, ing)

        functions = _defs(ing, cs.NodeLabel.FUNCTION)
        command = _named(functions, "ovl.deco.command")
        assert list(command) == ["ovl.deco.command"], (imports, sorted(command))
        impl = command["ovl.deco.command"]
        assert impl[cs.KEY_START_LINE] == _line_of(text, "def command(name=None):")
        assert impl[cs.KEY_END_LINE] == _line_of(text, "    return decorator")
        assert impl[cs.KEY_DECORATORS] == []
        assert _calls_from(ing, ".deco.use") == {
            ("ovl.deco.command", cs.EdgeResolution.EXACT.value)
        }
        defines = _edges(ing, cs.RelationshipType.DEFINES.value)
        assert ("ovl.deco.command", "ovl.deco.command.decorator", None) in defines

    for idx, (imports, deco) in enumerate(
        (
            ("import typing as t", "@t.overload"),
            ("from typing_extensions import overload", "@overload"),
        )
    ):
        text = METHOD_MODULE.format(imports=imports, deco=deco)
        root = _write(tmp_path / f"meth_{idx}" / "ovm", text)
        ing = MagicMock()
        create_and_run_updater(root, ing)

        methods = _named(_defs(ing, cs.NodeLabel.METHOD), "ovm.deco.Box.get")
        assert list(methods) == ["ovm.deco.Box.get"], sorted(methods)
        assert methods["ovm.deco.Box.get"][cs.KEY_START_LINE] == _line_of(
            text, "    def get(self, key):"
        )
        assert methods["ovm.deco.Box.get"][cs.KEY_DECORATORS] == []
        calls = _calls_from(ing, ".deco.use")
        assert ("ovm.deco.Box.get", cs.EdgeResolution.EXACT.value) in calls
        assert not any(
            dst.startswith(f"ovm.deco.Box.get{cs.DUP_QN_MARKER}") for dst, _ in calls
        )

    # Stacked `@overload` with `@staticmethod` / `@classmethod`.
    stacked = (
        "from typing import overload\n\n\n"
        "class Parser:\n"
        "    @overload\n    @staticmethod\n    def parse(raw: str) -> str: ...\n\n"
        "    @overload\n    @staticmethod\n    def parse(raw: bytes) -> bytes: ...\n\n"
        "    @staticmethod\n    def parse(raw):\n        return raw\n\n"
        "    @classmethod\n    @overload\n    def build(cls, raw: str) -> str: ...\n\n"
        "    @classmethod\n    @overload\n    def build(cls, raw: bytes) -> bytes: ...\n\n"
        "    @classmethod\n    def build(cls, raw):\n        return cls.parse(raw)\n"
    )
    root = _write(tmp_path / "stacked" / "ovs", stacked)
    ing = MagicMock()
    create_and_run_updater(root, ing)
    methods = _defs(ing, cs.NodeLabel.METHOD)
    parse = _named(methods, "ovs.deco.Parser.parse")
    build = _named(methods, "ovs.deco.Parser.build")
    assert list(parse) == ["ovs.deco.Parser.parse"]
    assert list(build) == ["ovs.deco.Parser.build"]
    assert parse["ovs.deco.Parser.parse"][cs.KEY_DECORATORS] == ["@staticmethod"]
    assert build["ovs.deco.Parser.build"][cs.KEY_DECORATORS] == ["@classmethod"]
    build_calls = _calls_from(ing, ".Parser.build")
    assert build_calls == {("ovs.deco.Parser.parse", cs.EdgeResolution.EXACT.value)}


def test_an_uncalled_overloaded_function_is_one_dead_candidate(
    temp_repo: Path,
) -> None:
    root = temp_repo / PROJECT
    root.mkdir()
    util = (
        FUNCTION_MODULE.format(imports="import typing as t", deco="@t.overload")
        .replace("def command(", "def _command(")
        .replace('    return command("x")\n', "    return 1\n")
    )
    store, _updater = _real_project(root, {"pkg/__init__.py": "", "pkg/util.py": util})
    config = default_dead_code_config(include_tests=False, include_classes=False)
    dead = {
        str(row[cs.KEY_QUALIFIED_NAME]): row.get(cs.KEY_START_LINE)
        for row in collect_dead_code(store, PROJECT, config)
    }
    assert _named(dead, f"{PROJECT}.pkg.util._command") == {
        f"{PROJECT}.pkg.util._command": _line_of(util, "def _command(name=None):")
    }, dead


# --- rename rewrites the stubs with the implementation -----------------------------


RENAME_UTIL = """import typing as t


@t.overload
def command(name: str) -> int: ...


@t.overload
def command(name: None) -> int: ...


def command(name=None):
    return 1 if name is None else 2


class Other:
    def command(self):
        return 3
"""

RENAME_APP = """from pkg.util import command


def run():
    return command() + command("x")
"""

RENAME_NESTED_UTIL = """import typing as t


def make():
    @t.overload
    def command(name: str) -> int: ...

    @t.overload
    def command(name: None) -> int: ...

    def command(name=None):
        return 1 if name is None else 2

    return command() + command("x")
"""


def test_rename_rewrites_stubs_and_preserves_unrelated_same_named_method(
    tmp_path: Path,
) -> None:
    variants = (
        ("alias", RENAME_UTIL),
        (
            "reimported",
            RENAME_UTIL.replace(
                "import typing as t\n",
                "import typing as t\n\nt = None\n\nimport typing as t\n",
            ),
        ),
        ("rebound_after", RENAME_UTIL + "\n\nt = None\n"),
        (
            "read_only_global",
            RENAME_UTIL + "\n\ndef _peek():\n    global t\n    return t\n",
        ),
    )
    for name, before in variants:
        root = tmp_path / name / PROJECT
        root.mkdir(parents=True)
        store, updater = _real_project(
            root,
            {"pkg/__init__.py": "", "pkg/util.py": before, "pkg/app.py": RENAME_APP},
        )
        report = rename(
            root,
            store.fetch_all,
            PROJECT,
            f"{PROJECT}.pkg.util.command",
            "cmd",
            reingest=updater.reingest,
        )
        assert report.applied, (name, report.message)
        assert report.ambiguous == ()
        assert report.verdict is not None
        assert report.verdict.ok
        util = (root / "pkg" / "util.py").read_text(encoding="utf-8")
        assert util.count("def cmd(") == 3, (name, util)
        assert "def command(self):" in util
        assert "\ndef command(" not in util
        assert (root / "pkg" / "app.py").read_text(
            encoding="utf-8"
        ) == RENAME_APP.replace("command", "cmd")
        if name == "alias":
            ran = subprocess.run(
                [sys.executable, "-c", "from pkg.app import run; print(run())"],
                cwd=root,
                capture_output=True,
                text=True,
                encoding="utf-8",
                check=False,
            )
            assert ran.stdout.strip() == "3", ran.stderr

    # Renaming the unrelated same-named method leaves the module stubs untouched.
    mroot = tmp_path / "same_named_method" / PROJECT
    mroot.mkdir(parents=True)
    mstore, mupdater = _real_project(
        mroot,
        {"pkg/__init__.py": "", "pkg/util.py": RENAME_UTIL, "pkg/app.py": RENAME_APP},
    )
    mreport = rename(
        mroot,
        mstore.fetch_all,
        PROJECT,
        f"{PROJECT}.pkg.util.Other.command",
        "cmd",
        reingest=mupdater.reingest,
    )
    assert mreport.applied, mreport.message
    assert (mroot / "pkg" / "util.py").read_text(
        encoding="utf-8"
    ) == RENAME_UTIL.replace("def command(self):", "def cmd(self):")

    # Nested overloaded function rename also rewrites its stubs.
    nroot = tmp_path / "nested_rename" / PROJECT
    nroot.mkdir(parents=True)
    nstore, nupdater = _real_project(
        nroot, {"pkg/__init__.py": "", "pkg/util.py": RENAME_NESTED_UTIL}
    )
    nreport = rename(
        nroot,
        nstore.fetch_all,
        PROJECT,
        f"{PROJECT}.pkg.util.make.command",
        "cmd",
        reingest=nupdater.reingest,
    )
    assert nreport.applied, nreport.message
    nutil = (nroot / "pkg" / "util.py").read_text(encoding="utf-8")
    assert nutil.count("def cmd(") == 3, nutil
    assert "def command(" not in nutil


# --- negative & binding-aware folding ------------------------------------------------


def _parse(text: str) -> Node:
    parsers, _queries = load_parsers()
    return parsers[cs.SupportedLanguage.PYTHON].parse(text.encode()).root_node


NOT_TYPING_AND_REBOUND = [
    ("def overload(fn):\n    return fn\n", "@overload"),
    ("import mylib as t", "@t.overload"),
    ("from mylib import overload", "@overload"),
    ("import typing", "@typing.no_type_check"),
    (
        "from typing import overload\n\n\ndef overload(fn):\n    return fn\n",
        "@overload",
    ),
    ("from typing import overload\n\n\nclass overload:\n    pass\n", "@overload"),
    ("import typing as t\n\nt = something\n", "@t.overload"),
    ("from typing import overload\n\noverload: object = something\n", "@overload"),
    ("from typing import overload\nfrom mylib import overload\n", "@overload"),
    (
        "from typing import overload\n\nfor overload in (identity,):\n    pass\n",
        "@overload",
    ),
    (
        "from typing import overload\n\nfor item in items:\n    if item:\n        overload = item\n",
        "@overload",
    ),
    (
        "try:\n    from typing import overload\nexcept ImportError:\n"
        "    def overload(fn):\n        return fn\n",
        "@overload",
    ),
    ("from typing import overload\n\noverload, other = identity, 1\n", "@overload"),
    ("from typing import overload\n\n*rest, overload = registry\n", "@overload"),
    ("from typing import overload\n\noverload |= registry\n", "@overload"),
    (
        "from typing import overload\n\nif (overload := identity):\n    pass\n",
        "@overload",
    ),
    (
        "from typing import overload\n\nhooks = [overload := hook for hook in registry]\n",
        "@overload",
    ),
    (
        "from typing import overload\n\nwith registry as (first, overload):\n    pass\n",
        "@overload",
    ),
    (
        "from typing import overload\n\ntry:\n    pass\nexcept LookupError as overload:\n    pass\n",
        "@overload",
    ),
    ("from typing import overload\nimport overload.helpers\n", "@overload"),
    ("from typing import overload\n\ntype overload = Callable\n", "@overload"),
    ("from typing import overload\n\ndel overload\n", "@overload"),
    (
        "from typing import overload\n\n\ndef reset():\n    global overload\n    overload = identity\n",
        "@overload",
    ),
    (
        "from typing import overload\n\n\nclass Holder:\n    global overload\n    overload = identity\n",
        "@overload",
    ),
]

LIVE_AT_THE_STUBS = [
    FUNCTION_MODULE.format(
        imports=(
            "from typing import overload\n\n\ndef overload(fn):\n    return fn\n"
            "\n\nfrom typing import overload"
        ),
        deco="@overload",
    ),
    FUNCTION_MODULE.format(imports="from typing import overload", deco="@overload")
    + "\n\ndef overload(fn):\n    return fn\n",
    FUNCTION_MODULE.format(
        imports=(
            "from typing import overload\n\n\nclass Holder:\n"
            "    overload = something\n\n\ndef helper():\n"
            "    overload = something\n    return overload"
        ),
        deco="@overload",
    ),
    FUNCTION_MODULE.format(
        imports=(
            "try:\n    from typing import overload\n"
            "except ImportError:\n    from typing_extensions import overload"
        ),
        deco="@overload",
    ),
    FUNCTION_MODULE.format(
        imports=(
            "from typing import TYPE_CHECKING\n\n"
            "if TYPE_CHECKING:\n    from typing import overload"
        ),
        deco="@overload",
    ),
    FUNCTION_MODULE.format(
        imports=(
            "from typing import overload\n\n\n"
            "def helper():\n    global overload\n    return overload"
        ),
        deco="@overload",
    ),
]


def test_non_typing_and_rebound_decorators_keep_every_definition(
    tmp_path: Path,
) -> None:
    # Verify graph-level preservation for representative non-typing and rebound cases.
    graph_cases = (
        ("local_def", NOT_TYPING_AND_REBOUND[0]),
        ("mylib_alias", NOT_TYPING_AND_REBOUND[1]),
        ("reassigned_alias", NOT_TYPING_AND_REBOUND[6]),
        ("compound_rebind", NOT_TYPING_AND_REBOUND[10]),
        ("global_rebind", NOT_TYPING_AND_REBOUND[-2]),
    )
    for name, (imports, deco) in graph_cases:
        text = FUNCTION_MODULE.format(imports=imports, deco=deco)
        root = _write(tmp_path / name / "neg", text)
        ing = MagicMock()
        create_and_run_updater(root, ing)

        command = _named(_defs(ing, cs.NodeLabel.FUNCTION), "neg.deco.command")
        first = _line_of(text, "def command(name: str) -> int: ...")
        second = _line_of(text, "def command(name: None) -> int: ...")
        impl = _line_of(text, "def command(name=None):")
        assert {qn: props[cs.KEY_START_LINE] for qn, props in command.items()} == {
            "neg.deco.command": first,
            f"neg.deco.command{cs.DUP_QN_MARKER}{second}": second,
            f"neg.deco.command{cs.DUP_QN_MARKER}{impl}": impl,
        }, name
        assert {dst for dst, _ in _calls_from(ing, ".deco.use")} == set(command)

    # Rebound in module or class body keeps every method definition.
    method_texts = (
        METHOD_MODULE.format(
            imports="from typing import overload\n\n\ndef overload(fn):\n    return fn\n",
            deco="@overload",
        ),
        METHOD_MODULE.format(
            imports="from typing import overload", deco="@overload"
        ).replace(
            "class Box:\n",
            "class Box:\n    def overload(fn):\n        return fn\n\n",
        ),
    )
    for idx, text in enumerate(method_texts):
        root = _write(tmp_path / f"rbm_{idx}" / "rbm", text)
        ing = MagicMock()
        create_and_run_updater(root, ing)
        get = _named(_defs(ing, cs.NodeLabel.METHOD), "rbm.deco.Box.get")
        assert len(get) == 3
        assert "rbm.deco.Box.get" in get

    # Every rebinding form agrees between indexing and rename stub lookup.
    for imports, deco in NOT_TYPING_AND_REBOUND:
        text = FUNCTION_MODULE.format(imports=imports, deco=deco)
        root = _parse(text)
        line = _line_of(text, "def command(name=None):") - 1
        token = root.descendant_for_point_range((line, 4), (line, 4))
        assert token is not None
        assert token.parent is not None
        assert len(folded_overload_stubs(root)) == 0, imports
        assert overload_stub_names(token.parent, root) == [], imports


def test_typing_overload_live_at_the_stubs_still_folds(tmp_path: Path) -> None:
    for idx, text in enumerate(LIVE_AT_THE_STUBS):
        root = _write(tmp_path / f"live_{idx}" / "live", text)
        ing = MagicMock()
        create_and_run_updater(root, ing)
        command = _named(_defs(ing, cs.NodeLabel.FUNCTION), "live.deco.command")
        assert list(command) == ["live.deco.command"], (idx, sorted(command))
        assert command["live.deco.command"][cs.KEY_START_LINE] == _line_of(
            text, "def command(name=None):"
        )
        assert _calls_from(ing, ".deco.use") == {
            ("live.deco.command", cs.EdgeResolution.EXACT.value)
        }

        parsed = _parse(text)
        line = _line_of(text, "def command(name=None):") - 1
        token = parsed.descendant_for_point_range((line, 4), (line, 4))
        assert token is not None
        assert token.parent is not None
        assert len(folded_overload_stubs(parsed)) == 2
        assert [
            n.start_point[0] for n in overload_stub_names(token.parent, parsed)
        ] == [
            _line_of(text, "def command(name: None) -> int: ...") - 1,
            _line_of(text, "def command(name: str) -> int: ...") - 1,
        ]


LOOP_BODY_STUBS = """from typing import overload

for {target} in (identity,):
    @overload
    def command(name: str) -> int: ...

    @overload
    def command(name: None) -> int: ...

    def command(name=None):
        return name
"""

LOOP_BODY_REBOUND = """from typing import overload

for item in items:
{before}
    @overload
    def command(name: str) -> int: ...

    @overload
    def command(name: None) -> int: ...

    def command(name=None):
        return name
{after}"""


def test_loop_and_match_case_rebindings_govern_folding() -> None:
    for target, stubs in (("overload", 0), ("item", 2)):
        assert (
            len(folded_overload_stubs(_parse(LOOP_BODY_STUBS.format(target=target))))
            == stubs
        )

    for before, after, stubs in (
        ("    if item:\n        overload = item\n", "", 0),
        ("    with registry as (first, overload):\n        pass\n", "", 0),
        ("", "    if item:\n        overload, other = item, 1\n", 0),
        (
            "    if item:\n        other, *rest = item\n",
            "    holder.overload = item\n",
            2,
        ),
    ):
        text = LOOP_BODY_REBOUND.format(before=before, after=after)
        root = _parse(text)
        assert len(folded_overload_stubs(root)) == stubs
        line = _line_of(text, "    def command(name=None):") - 1
        token = root.descendant_for_point_range((line, 8), (line, 8))
        assert token is not None
        assert token.parent is not None
        assert len(overload_stub_names(token.parent, root)) == stubs

    for pattern, stubs in (
        ("overload", 0),
        ("[first, *overload]", 0),
        ("{'k': overload}", 0),
        ("{**overload}", 0),
        ("Hook(k=overload)", 0),
        ("Hook() as overload", 0),
        ("overload.KIND", 2),
        ("Hook(overload=1)", 2),
        ("Hook(first, *rest)", 2),
    ):
        imports = (
            "from typing import overload\n\n"
            f"match registry:\n    case {pattern}:\n        pass"
        )
        root = _parse(FUNCTION_MODULE.format(imports=imports, deco="@overload"))
        assert len(folded_overload_stubs(root)) == stubs, pattern


NESTED_STUBS_MODULE = """from typing import overload


def outer():
{local}
    @overload
    def command(name: str) -> int: ...

    @overload
    def command(name: None) -> int: ...

    def command(name=None):
        return name

    return command("x")


class Holder:
    def method(self):
        class Box:
            @overload
            def get(self, key: int) -> int: ...

            @overload
            def get(self, key: str) -> str: ...

            def get(self, key):
                return key

        return Box().get(1)
{after}"""


def test_nested_stubs_follow_module_and_nonlocal_bindings(tmp_path: Path) -> None:
    cases = (
        ("only_typing", "", "", 1, 1),
        ("assigned_after", "", "\n\noverload = identity\n", 3, 3),
        (
            "global_rebind",
            "",
            "\n\ndef setup():\n    global overload\n    overload = identity\n",
            3,
            3,
        ),
        (
            "read_only_global",
            "",
            "\n\ndef helper():\n    global overload\n    return overload\n",
            1,
            1,
        ),
        (
            "nonlocal_rebind",
            "    from typing import overload\n\n    def rebind():\n"
            "        nonlocal overload\n        overload = identity\n\n    rebind()\n",
            "",
            3,
            3,
        ),
        (
            "local_shadows_module",
            "    from typing import overload\n",
            "\n\noverload = identity\n",
            1,
            3,
        ),
    )
    for name, local, after, commands, gets in cases:
        text = NESTED_STUBS_MODULE.format(local=local, after=after)
        root = _write(tmp_path / name / "nest", text)
        ing = MagicMock()
        create_and_run_updater(root, ing)
        command = _named(_defs(ing, cs.NodeLabel.FUNCTION), "nest.deco.outer.command")
        get = _named(_defs(ing, cs.NodeLabel.METHOD), "nest.deco.Holder.method.Box.get")
        assert len(command) == commands, (name, sorted(command))
        assert len(get) == gets, (name, sorted(get))

        parsed = _parse(text)
        command_stubs = 2 if commands == 1 else 0
        get_stubs = 2 if gets == 1 else 0
        assert len(folded_overload_stubs(parsed)) == command_stubs + get_stubs, name
        line = _line_of(text, "    def command(name=None):") - 1
        token = parsed.descendant_for_point_range((line, 8), (line, 8))
        assert token is not None
        assert token.parent is not None
        assert len(overload_stub_names(token.parent, parsed)) == command_stubs, name


def test_stubs_without_impl_late_stubs_plain_funcs_and_pyi_unchanged(
    tmp_path: Path,
) -> None:
    # Protocol stubs with no implementation keep all nodes.
    proto_text = (
        "from typing import Protocol, overload\n\n\n"
        "class Reader(Protocol):\n"
        "    @overload\n    def read(self, n: int) -> bytes: ...\n\n"
        "    @overload\n    def read(self, n: None) -> str: ...\n"
    )
    proto_ing = MagicMock()
    create_and_run_updater(_write(tmp_path / "p" / "proto", proto_text), proto_ing)
    read = _named(_defs(proto_ing, cs.NodeLabel.METHOD), "proto.deco.Reader.read")
    second = _line_of(proto_text, "    def read(self, n: None) -> str: ...")
    assert set(read) == {
        "proto.deco.Reader.read",
        f"proto.deco.Reader.read{cs.DUP_QN_MARKER}{second}",
    }

    # Stub written after implementation is not folded.
    late_text = (
        "from typing import overload\n\n\n"
        "def f(x):\n    return x\n\n\n"
        "@overload\ndef f(x: int) -> int: ...\n"
    )
    late_ing = MagicMock()
    create_and_run_updater(_write(tmp_path / "l" / "late", late_text), late_ing)
    f_nodes = _named(_defs(late_ing, cs.NodeLabel.FUNCTION), "late.deco.f")
    stub_line = _line_of(late_text, "def f(x: int) -> int: ...")
    assert set(f_nodes) == {"late.deco.f", f"late.deco.f{cs.DUP_QN_MARKER}{stub_line}"}

    # Plain and decorated single functions stay exact.
    plain_text = (
        "import functools\nfrom typing import overload\n\n\n"
        "def solo(x):\n    return x\n\n\n"
        "@functools.cache\ndef cached(x):\n    return x\n\n\n"
        "def use():\n    return solo(1) + cached(2)\n"
    )
    plain_ing = MagicMock()
    create_and_run_updater(_write(tmp_path / "s" / "plain", plain_text), plain_ing)
    assert _calls_from(plain_ing, ".deco.use") == {
        ("plain.deco.solo", cs.EdgeResolution.EXACT.value),
        ("plain.deco.cached", cs.EdgeResolution.EXACT.value),
    }

    # Sibling .pyi stub beside a .py implementation changes nothing.
    impl_text = "def helper(x):\n    return x\n\n\ndef use():\n    return helper(1)\n"
    stub_text = (
        "from typing import overload\n\n"
        "@overload\ndef helper(x: int) -> int: ...\n"
        "@overload\ndef helper(x: str) -> str: ...\n"
    )
    graphs = []
    for name, with_stub in (("bare", False), ("stubbed", True)):
        root = _write(tmp_path / name / "pkg", impl_text)
        if with_stub:
            (root / "deco.pyi").write_text(stub_text, encoding="utf-8")
        mock = MagicMock()
        create_and_run_updater(root, mock)
        graphs.append(
            (
                {
                    qn.removeprefix("pkg.")
                    for label in (cs.NodeLabel.FUNCTION, cs.NodeLabel.METHOD)
                    for qn in _defs(mock, label)
                },
                {
                    (src.removeprefix("pkg."), dst.removeprefix("pkg."), how)
                    for src, dst, how in _edges(mock, cs.RelationshipType.CALLS.value)
                },
            )
        )
    assert graphs[0] == graphs[1]
    assert graphs[0][0] == {"deco.helper", "deco.use"}


def test_rename_of_non_typing_or_rebound_duplicates_still_refuses(
    tmp_path: Path,
) -> None:
    module_cases = (
        ("mylib", RENAME_UTIL.replace("import typing as t", "import mylib as t")),
        (
            "reassigned",
            RENAME_UTIL.replace("import typing as t", "import typing as t\n\nt = None"),
        ),
        (
            "global_rebind",
            RENAME_UTIL + "\n\ndef _reset():\n    global t\n    t = None\n",
        ),
    )
    for name, util in module_cases:
        root = tmp_path / name / PROJECT
        root.mkdir(parents=True)
        store, _ = _real_project(
            root, {"pkg/__init__.py": "", "pkg/util.py": util, "pkg/app.py": RENAME_APP}
        )
        with pytest.raises(RenameRefused):
            rename(root, store.fetch_all, PROJECT, f"{PROJECT}.pkg.util.command", "cmd")
        assert (root / "pkg" / "util.py").read_text(encoding="utf-8") == util

    nested_util = RENAME_NESTED_UTIL + "\n\nt = None\n"
    nroot = tmp_path / "nested_refuse" / PROJECT
    nroot.mkdir(parents=True)
    nstore, _ = _real_project(
        nroot, {"pkg/__init__.py": "", "pkg/util.py": nested_util}
    )
    with pytest.raises(RenameRefused):
        rename(
            nroot, nstore.fetch_all, PROJECT, f"{PROJECT}.pkg.util.make.command", "cmd"
        )
    assert (nroot / "pkg" / "util.py").read_text(encoding="utf-8") == nested_util
