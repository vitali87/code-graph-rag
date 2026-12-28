"""Issue #4292: a direct star import resolves the receiver's class from the
star's module rather than a same-named class elsewhere in the project.
"""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest

from codebase_rag import constants as cs
from codebase_rag.parsers.py.utils import resolve_class_name
from codebase_rag.tests.test_rename_op import RecordedGraph, _index, _write

TRACE = """\
class Trace:
    def start(self):
        return 1
"""

SECOND_TRACE = """\
class Trace:
    def start(self):
        return 2
"""

EXCLUDED_TRACE = """\
__all__ = ["Other"]


class Other:
    pass


class Trace:
    def start(self):
        return 3
"""

PRIVATE_TRACE = """\
class _Trace:
    def start(self):
        return 4
"""

MAIN = """\
from pkg.trace import *


def main():
    t = Trace()
    t.start()
"""

MAIN_REEXPORT = """\
from pkg.reexport import *


def main():
    t = Trace()
    t.start()
"""

MAIN_EXCLUDED = """\
from pkg.excluded import *


def main():
    t = Trace()
    t.start()
"""

MAIN_LATEST_STAR = """\
from pkg.trace import *
from pkg.second import *


def main():
    t = Trace()
    t.start()
"""

MAIN_PRIVATE = """\
from pkg.private_trace import *


def main():
    t = _Trace()
    t.start()
"""

NESTED_LOCAL = """\
from helpers import *


class Container:
    class Base:
        pass

    class Child(Base):
        pass
"""

REAL_TRACE = """\
class Trace:
    def start(self):
        return 1
"""

WRONG_BINDING = """\
class Other:
    def start(self):
        return 2
"""

BARREL_TYPING = """\
from typing import TYPE_CHECKING

from real import Trace

if TYPE_CHECKING:
    from wrong import Other as Trace
"""

MAIN_TYPING_STAR = """\
from barrel_typing import *


def main():
    t = Trace()
    t.start()
"""

SHADOW_HELPERS = """\
class Base:
    pass
"""

NESTED_SHADOW = """\
from aaa_helpers import *


class Container:
    class Base:
        pass

    class Child(Base):
        pass
"""

REAL_BASE = """\
class Base:
    pass
"""

TYPING_FACADE = """\
class Base:
    pass
"""

MAIN_TYPING_DIRECT = """\
from typing import TYPE_CHECKING
from real_base import *

if TYPE_CHECKING:
    from typing_facade import *

class Child(Base):
    pass
"""

NESTED_EXPLICIT_IMPORT = """\
from real_base import Base


class Container:
    class Base:
        pass

    class Child(Base):
        pass
"""

NESTED_MODULE_BASE = """\
class Base:
    pass


class Container:
    class Base:
        pass

    class Child(Base):
        pass
"""

AAB_FIRST = """\
class Base:
    pass
"""

ZZZ_LAST = """\
class Base:
    pass
"""

MAIN_LATE_STAR = """\
from aab_first import *
from zzz_last import *

class Child(Base):
    pass
"""

OUTSIDE_STAR_FIRST = """\
from typing import *
from aab_first import *


class Child(Base):
    pass
"""

OUTSIDE_STAR_LAST = """\
from aab_first import *
from typing import *


class Child(Base):
    pass
"""

LATE_BEHIND_A_BARREL = """\
from aab_first import *
from aac_barrel import *


class Child(Base):
    pass
"""

TRIED_STAR = """\
try:
    from pkg.trace import *
except ImportError:
    pass


def main():
    t = Trace()
    t.start()
"""

ANNOTATION_ONLY_STAR = """\
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from pkg.trace import *


def main(t: "Trace"):
    t.start()
"""

ASSIGNED_TRACE = """\
def _make():
    return None


Trace = _make()
"""

MAIN_ASSIGNED = """\
from pkg.trace import *
from assigned_trace import *


def main():
    t = Trace()
    t.start()
"""


EXTERNAL_FIRST = """\
from typing import *
from a_local import *

class Child(Base):
    pass
"""

A_LOCAL_BASE = """\
class Base:
    pass
"""

MAIN_DEFERRED_ALIAS = """\
from a_local import *
from zzz_last import *
Alias = Base

class Child(Alias):
    pass
"""

MAIN_REBOUND_NAME = """\
from a_local import *

Base = make_base()


class Child(Base):
    pass
"""

BARREL_NESTED_STAR = """\
from aaa_helpers import *
from zzz_last import *
"""

MAIN_BARREL_STAR = """\
from barrel_nested import *

class Child(Base):
    pass
"""


@pytest.fixture(scope="module")
def graph(tmp_path_factory: pytest.TempPathFactory) -> RecordedGraph:
    root = tmp_path_factory.mktemp("directstar") / "directstar"
    _write(root, "pkg/__init__.py", "")
    _write(root, "pkg/trace.py", TRACE)
    _write(root, "pkg/second.py", SECOND_TRACE)
    _write(root, "pkg/excluded.py", EXCLUDED_TRACE)
    _write(root, "pkg/private_trace.py", PRIVATE_TRACE)
    _write(root, "pkg/reexport/__init__.py", "from .inner import *\n")
    _write(root, "pkg/reexport/inner.py", TRACE)
    _write(root, "old/__init__.py", "")
    _write(root, "old/trace.py", TRACE)
    _write(
        root,
        "old/private_trace.py",
        "class _Trace:\n    def start(self):\n        return 1\n",
    )
    _write(root, "main.py", MAIN)
    _write(root, "main_reexport.py", MAIN_REEXPORT)
    _write(root, "main_excluded.py", MAIN_EXCLUDED)
    _write(root, "main_latest.py", MAIN_LATEST_STAR)
    _write(root, "main_private.py", MAIN_PRIVATE)
    _write(root, "helpers.py", '"""No exports."""\n')
    _write(root, "nested_local.py", NESTED_LOCAL)
    _write(root, "real.py", REAL_TRACE)
    _write(root, "wrong.py", WRONG_BINDING)
    _write(root, "barrel_typing.py", BARREL_TYPING)
    _write(root, "main_typing_star.py", MAIN_TYPING_STAR)
    _write(root, "aaa_helpers.py", SHADOW_HELPERS)
    _write(root, "zzz_nested.py", NESTED_SHADOW)
    _write(root, "typing_facade.py", TYPING_FACADE)
    _write(root, "real_base.py", REAL_BASE)
    _write(root, "main_typing_direct.py", MAIN_TYPING_DIRECT)
    _write(root, "nested_explicit_import.py", NESTED_EXPLICIT_IMPORT)
    _write(root, "nested_module_base.py", NESTED_MODULE_BASE)
    _write(root, "aab_first.py", AAB_FIRST)
    _write(root, "zzz_last.py", ZZZ_LAST)
    _write(root, "main_late_star.py", MAIN_LATE_STAR)
    _write(root, "outside_star_first.py", OUTSIDE_STAR_FIRST)
    _write(root, "outside_star_last.py", OUTSIDE_STAR_LAST)
    _write(root, "aac_barrel.py", "from zzz_last import *\n")
    _write(root, "late_behind_a_barrel.py", LATE_BEHIND_A_BARREL)
    _write(root, "tried_star.py", TRIED_STAR)
    _write(root, "annotation_only_star.py", ANNOTATION_ONLY_STAR)
    _write(root, "assigned_trace.py", ASSIGNED_TRACE)
    _write(root, "main_assigned.py", MAIN_ASSIGNED)
    _write(root, "a_local.py", A_LOCAL_BASE)
    _write(root, "main_external_first.py", EXTERNAL_FIRST)
    _write(root, "main_deferred_alias.py", MAIN_DEFERRED_ALIAS)
    _write(root, "main_rebound_name.py", MAIN_REBOUND_NAME)
    _write(root, "barrel_nested.py", BARREL_NESTED_STAR)
    _write(root, "main_barrel_star.py", MAIN_BARREL_STAR)
    return _index(root, MagicMock())


def _callees(graph: RecordedGraph, caller: str) -> set[str]:
    prefix = f"{graph.project}."
    return {
        dst.removeprefix(prefix)
        for src, rel, dst, _props in graph.edges
        if rel == cs.RelationshipType.CALLS and src == f"{prefix}{caller}"
    }


def _inherits(graph: RecordedGraph) -> set[tuple[str, str]]:
    prefix = f"{graph.project}."
    return {
        (src.removeprefix(prefix), dst.removeprefix(prefix))
        for src, rel, dst, _props in graph.edges
        if rel == cs.RelationshipType.INHERITS
    }


def test_direct_star_import_binds_the_receiver_to_its_own_module(
    graph: RecordedGraph,
) -> None:
    callees = _callees(graph, "main.main")

    assert "pkg.trace.Trace.start" in callees
    assert "old.trace.Trace.start" not in callees


def test_direct_star_import_follows_reexport_chain(graph: RecordedGraph) -> None:
    callees = _callees(graph, "main_reexport.main")

    assert "pkg.reexport.inner.Trace.start" in callees
    assert "old.trace.Trace.start" not in callees


def test_latest_direct_star_import_wins_without_falling_back(
    graph: RecordedGraph,
) -> None:
    callees = _callees(graph, "main_latest.main")

    assert "pkg.second.Trace.start" in callees
    assert "pkg.trace.Trace.start" not in callees
    assert "old.trace.Trace.start" not in callees


def test_excluded_and_private_star_names_do_not_fall_back(
    graph: RecordedGraph,
) -> None:
    assert "old.trace.Trace.start" not in _callees(graph, "main_excluded.main")
    assert "pkg.excluded.Trace.start" not in _callees(graph, "main_excluded.main")
    assert "old.private_trace._Trace.start" not in _callees(graph, "main_private.main")
    assert "pkg.private_trace._Trace.start" not in _callees(graph, "main_private.main")


def test_same_module_nested_base_survives_unrelated_star_import(
    graph: RecordedGraph,
) -> None:
    prefix = f"{graph.project}."
    inherits = {
        (src.removeprefix(prefix), dst.removeprefix(prefix))
        for src, rel, dst, _props in graph.edges
        if rel == cs.RelationshipType.INHERITS
    }

    assert ("nested_local.Container.Child", "nested_local.Container.Base") in inherits


def test_dotted_class_names_skip_the_star_tier() -> None:
    class _Registry(dict[str, str]):
        def find_ending_with(self, class_name: str) -> list[str]:
            return [
                qualified_name
                for qualified_name in self
                if qualified_name.endswith(class_name)
            ]

        def is_nameable(self, _qualified_name: str) -> bool:
            return True

    registry = _Registry({"proj.pkg.Outer": "Class"})
    import_processor = SimpleNamespace(
        import_mapping={"proj.main": {"*proj.helpers": "proj.helpers"}},
        module_qn_to_file_path={"proj.main": Path("main.py")},
        python_star_rules=SimpleNamespace(exports={}, binding_order={}),
        python_runtime_exports={},
    )

    resolved = resolve_class_name("pkg.Outer", "proj.main", import_processor, registry)

    assert resolved == "proj.pkg.Outer"


def test_reexport_ignores_type_checking_only_binding(graph: RecordedGraph) -> None:
    callees = _callees(graph, "main_typing_star.main")

    assert "real.Trace.start" in callees
    assert "wrong.Other.start" not in callees


def test_nested_base_in_enclosing_class_wins_over_star_import(
    graph: RecordedGraph,
) -> None:
    prefix = f"{graph.project}."
    inherits = {
        (src.removeprefix(prefix), dst.removeprefix(prefix))
        for src, rel, dst, _props in graph.edges
        if rel == cs.RelationshipType.INHERITS
    }

    assert ("zzz_nested.Container.Child", "zzz_nested.Container.Base") in inherits
    assert ("zzz_nested.Container.Child", "aaa_helpers.Base") not in inherits


def test_type_checking_wildcard_does_not_shadow_direct_star(
    graph: RecordedGraph,
) -> None:
    inherits = _inherits(graph)

    assert ("main_typing_direct.Child", "real_base.Base") in inherits
    assert ("main_typing_direct.Child", "typing_facade.Base") not in inherits


def test_enclosing_class_wins_over_module_import_and_class(
    graph: RecordedGraph,
) -> None:
    inherits = _inherits(graph)

    assert (
        "nested_explicit_import.Container.Child",
        "nested_explicit_import.Container.Base",
    ) in inherits
    assert ("nested_explicit_import.Container.Child", "real_base.Base") not in inherits
    assert (
        "nested_module_base.Container.Child",
        "nested_module_base.Container.Base",
    ) in inherits
    assert ("nested_module_base.Container.Child", "nested_module_base.Base") not in (
        inherits
    )


def test_unindexed_later_star_defers_instead_of_using_earlier_star(
    graph: RecordedGraph,
) -> None:
    inherits = _inherits(graph)

    assert ("main_late_star.Child", "zzz_last.Base") in inherits
    assert ("main_late_star.Child", "aab_first.Base") not in inherits


@pytest.mark.parametrize("module", ["outside_star_first", "outside_star_last"])
def test_a_star_from_outside_the_project_hides_no_other(
    graph: RecordedGraph, module: str
) -> None:
    assert (f"{module}.Child", "aab_first.Base") in _inherits(graph)


def test_a_later_star_wins_when_its_barrel_leads_to_a_file_parsed_after(
    graph: RecordedGraph,
) -> None:
    inherits = _inherits(graph)

    assert ("late_behind_a_barrel.Child", "zzz_last.Base") in inherits
    assert ("late_behind_a_barrel.Child", "aab_first.Base") not in inherits


@pytest.mark.parametrize("module", ["tried_star", "annotation_only_star"])
def test_a_star_that_may_not_run_still_names_its_class(
    graph: RecordedGraph, module: str
) -> None:
    callees = _callees(graph, f"{module}.main")

    assert "pkg.trace.Trace.start" in callees
    assert "old.trace.Trace.start" not in callees


def test_a_later_star_that_binds_no_class_takes_the_name(
    graph: RecordedGraph,
) -> None:
    callees = _callees(graph, "main_assigned.main")

    assert not {callee for callee in callees if callee.endswith("Trace.start")}


def test_earlier_unindexed_star_does_not_block_later_local_star(
    graph: RecordedGraph,
) -> None:
    inherits = _inherits(graph)

    assert ("main_external_first.Child", "a_local.Base") in inherits


def test_deferred_alias_waits_for_later_unindexed_star(
    graph: RecordedGraph,
) -> None:
    inherits = _inherits(graph)

    assert ("main_deferred_alias.Child", "zzz_last.Base") in inherits
    assert ("main_deferred_alias.Child", "a_local.Base") not in inherits


def test_a_name_the_module_binds_below_its_star_is_not_the_stars(
    graph: RecordedGraph,
) -> None:
    inherits = _inherits(graph)

    assert ("main_rebound_name.Child", "a_local.Base") not in inherits


def test_reexport_waits_for_unindexed_star_in_selected_source(
    graph: RecordedGraph,
) -> None:
    inherits = _inherits(graph)

    assert ("main_barrel_star.Child", "zzz_last.Base") in inherits
    assert ("main_barrel_star.Child", "aaa_helpers.Base") not in inherits
