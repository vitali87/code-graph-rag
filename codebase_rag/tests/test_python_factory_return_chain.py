# A Python chained call on a free-function factory receiver
# (`get_resolver()._is_callback(name)`, django's urls/base.py) uses the factory's
# return as its receiver. Without inferring that return type the final method
# binds to nothing and the class's methods report dead (django
# URLResolver._is_callback). cgr must infer the return type (annotation first,
# then return-statement analysis, transitively through factory hops).
from pathlib import Path

from evals.cgr_graph import _capture


def _calls(tmp_path: Path) -> set[tuple[str, str]]:
    ingestor = _capture(tmp_path, "proj")
    return {
        (str(from_val), str(to_val))
        for _fl, from_val, rel, _tl, to_val in ingestor.rels
        if rel == "CALLS"
    }


def _make(root: Path, files: dict[str, str]) -> None:
    pkg = root / "app"
    pkg.mkdir(parents=True, exist_ok=True)
    (pkg / "__init__.py").write_text("", encoding="utf-8")
    for name, body in files.items():
        (pkg / name).write_text(body, encoding="utf-8")


_DECOY = "class Aaa:\n    def run(self):\n        pass\n"
_WIDGET = "class Widget:\n    def run(self):\n        pass\n"


def test_same_module_and_annotated_factory_return_chains(tmp_path: Path) -> None:
    # Free factory, local-var return, local-var assignment, annotated return,
    # and Optional annotated return all resolve to Widget.run (never decoy Aaa.run).
    positive_cases = {
        "free_factory": (
            f"{_DECOY}{_WIDGET}\n"
            "def make_widget():\n    return Widget()\n\n"
            "def driver():\n    make_widget().run()\n"
        ),
        "annotated": (
            f"{_DECOY}{_WIDGET}\n_CACHE = {{}}\n\n"
            "def make_widget(key) -> Widget:\n    return _CACHE[key]\n\n"
            "def driver():\n    make_widget(1).run()\n"
        ),
        "optional_annotated": (
            f"{_DECOY}{_WIDGET}\n_CACHE = {{}}\n\n"
            "def make_widget(key) -> Widget | None:\n    return _CACHE.get(key)\n\n"
            "def driver():\n    make_widget(1).run()\n"
        ),
        "local_var_assign": (
            f"{_DECOY}{_WIDGET}\n"
            "def make_widget():\n    return Widget()\n\n"
            "def driver():\n    r = make_widget()\n    r.run()\n"
        ),
        "return_local_var": (
            f"{_DECOY}{_WIDGET}\n"
            "def make_widget():\n    w = Widget()\n    return w\n\n"
            "def driver():\n    make_widget().run()\n"
        ),
    }
    for name, source in positive_cases.items():
        case_dir = tmp_path / name
        _make(case_dir, {"widgets.py": source})
        calls = _calls(case_dir)
        assert ("proj.app.widgets.driver", "proj.app.widgets.Widget.run") in calls, (
            name,
            sorted(c for c in calls if "run" in c[1]),
        )
        assert ("proj.app.widgets.driver", "proj.app.widgets.Aaa.run") not in calls, (
            name
        )

    # Opaque unannotated factory must DROP rather than fall back to decoy Aaa.run.
    opaque_dir = tmp_path / "opaque"
    _make(
        opaque_dir,
        {
            "widgets.py": (
                f"{_DECOY}_CACHE = {{}}\n\n"
                "def make_widget(key):\n    return _CACHE[key]\n\n"
                "def driver():\n    make_widget(1).run()\n"
            )
        },
    )
    calls = _calls(opaque_dir)
    assert ("proj.app.widgets.driver", "proj.app.widgets.Aaa.run") not in calls


def test_imported_and_reexported_factory_return_chains(tmp_path: Path) -> None:
    # Direct cross-module import: return type resolves in the factory's scope.
    imp_dir = tmp_path / "imported"
    _make(
        imp_dir,
        {
            "widgets.py": f"{_DECOY}{_WIDGET}\ndef make_widget():\n    return Widget()\n",
            "driver.py": (
                "from app.widgets import make_widget\n\n"
                "def driver():\n    make_widget().run()\n"
            ),
        },
    )
    calls = _calls(imp_dir)
    assert ("proj.app.driver.driver", "proj.app.widgets.Widget.run") in calls
    assert ("proj.app.driver.driver", "proj.app.widgets.Aaa.run") not in calls

    # Package re-export chain (`from app import get_resolver` -> `__init__` -> `.resolver`).
    reexp_dir = tmp_path / "reexported"
    _make(
        reexp_dir,
        {
            "resolver.py": (
                "class Aaa:\n    def _is_callback(self, name):\n        pass\n\n"
                "class URLResolver:\n"
                "    def _is_callback(self, name):\n        return name\n\n"
                "def get_resolver(urlconf=None):\n    return URLResolver()\n"
            ),
            "checks.py": (
                "from app import get_resolver\n\n"
                "def check_url(name):\n    return get_resolver()._is_callback(name)\n"
            ),
        },
    )
    (reexp_dir / "app" / "__init__.py").write_text(
        "from app.resolver import get_resolver\n", encoding="utf-8"
    )
    calls = _calls(reexp_dir)
    assert (
        "proj.app.checks.check_url",
        "proj.app.resolver.URLResolver._is_callback",
    ) in calls
    assert (
        "proj.app.checks.check_url",
        "proj.app.resolver.Aaa._is_callback",
    ) not in calls


def test_two_hop_factory_chain_resolves(tmp_path: Path) -> None:
    # Exact django shape: get_resolver delegates to a cached inner factory
    # that constructs URLResolver; inference follows the hop transitively.
    _make(
        tmp_path,
        {
            "resolver.py": (
                "import functools\n\n"
                "class Aaa:\n    def _is_callback(self, name):\n        pass\n\n"
                "class URLResolver:\n"
                "    def _is_callback(self, name):\n        return name\n\n"
                "@functools.cache\n"
                "def _get_cached_resolver(urlconf=None):\n"
                "    return URLResolver()\n\n"
                "def get_resolver(urlconf=None):\n"
                "    return _get_cached_resolver(urlconf)\n"
            ),
            "checks.py": (
                "from app.resolver import get_resolver\n\n"
                "def check_url(name):\n    return get_resolver()._is_callback(name)\n"
            ),
        },
    )
    calls = _calls(tmp_path)
    assert (
        "proj.app.checks.check_url",
        "proj.app.resolver.URLResolver._is_callback",
    ) in calls
    assert (
        "proj.app.checks.check_url",
        "proj.app.resolver.Aaa._is_callback",
    ) not in calls


def test_self_annotated_classmethod_factory_resolves(tmp_path: Path) -> None:
    # `-> Self` on a classmethod factory names the enclosing class as a full
    # qn, so a cross-module `Widget.create().run()` chain resolves without a
    # caller-scope class lookup.
    _make(
        tmp_path,
        {
            "widgets.py": (
                f"{_DECOY}from typing import Self\n\n"
                "class Widget:\n"
                "    @classmethod\n"
                "    def create(cls) -> Self:\n        return cls()\n\n"
                "    def run(self):\n        pass\n"
            ),
            "driver.py": (
                "from app.widgets import Widget\n\n"
                "def driver():\n    Widget.create().run()\n"
            ),
        },
    )
    calls = _calls(tmp_path)
    assert ("proj.app.driver.driver", "proj.app.widgets.Widget.run") in calls
    assert ("proj.app.driver.driver", "proj.app.widgets.Aaa.run") not in calls
