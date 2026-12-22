"""The structural delta reports a change to how a definition is called.

Adding `@property` to a method, dropping `@staticmethod`, a TypeScript
`get` or `static`, a Java `static` or a narrower visibility breaks every
caller written the old way, while the body and the parameters stay as they
were. The delta read neither decorators nor modifiers, so `cgr check
--fail-on-found` reported `changed: []` and exit 0 (issue #3259).
"""

from __future__ import annotations

import os
import shutil
import subprocess
import sys
from collections.abc import Callable
from pathlib import Path

import pytest

from codebase_rag import constants as cs
from codebase_rag.graph_updater import GraphUpdater
from codebase_rag.parser_loader import load_parsers
from codebase_rag.structural_check import run_check
from codebase_rag.structural_delta import (
    CallSite,
    ConventionChange,
    Definition,
    StructuralDelta,
    _convention,
    _convention_verdict,
    _SiteForm,
    has_findings,
    observe,
)
from evals.cgr_graph import _StatefulIngestor

PROJECT = "cc"

_TSC = shutil.which("tsc")
_JAVAC = shutil.which("javac")
needs_tsc = pytest.mark.skipif(_TSC is None, reason="tsc is not installed")
needs_javac = pytest.mark.skipif(_JAVAC is None, reason="javac is not installed")

CART_PY = (
    "class Cart:\n"
    "    def __init__(self):\n        self.items = [1, 2]\n\n"
    "    def total(self):\n        return sum(self.items)\n\n"
    "    @staticmethod\n    def tax(x):\n        return x * 2\n\n"
    "    @classmethod\n    def make(cls):\n        return 'made'\n"
)
SHOP_PY = (
    "from cart import Cart\n\n\n"
    "def subtotal():\n    return Cart().total()\n\n\n"
    "def vat():\n    return Cart().tax(3)\n\n\n"
    "def vat_through_class():\n    return Cart.tax(4)\n\n\n"
    "def fresh():\n    return Cart.make()\n\n\n"
    "def fresh_from_instance():\n    return Cart().make()\n"
)


def _index(root: Path, files: dict[str, str]) -> tuple[_StatefulIngestor, GraphUpdater]:
    for rel, text in files.items():
        (root / rel).parent.mkdir(parents=True, exist_ok=True)
        (root / rel).write_text(text, encoding="utf-8")
    store = _StatefulIngestor()
    parsers, queries = load_parsers()
    updater = GraphUpdater(
        ingestor=store,
        repo_path=root,
        parsers=parsers,
        queries=queries,
        project_name=PROJECT,
    )
    updater.run(force=True)
    return store, updater


def _edit(root: Path, files: dict[str, str], rel: str, edited: str) -> StructuralDelta:
    store, updater = _index(root, files)
    (root / rel).write_text(edited, encoding="utf-8")
    return observe(
        store.fetch_all,
        PROJECT,
        [rel],
        lambda: updater.reingest([rel]),
        repo_root=root,
    )


def _verdicts(delta: StructuralDelta, name: str) -> dict[str, str]:
    change = _change(delta, name)
    return {
        site["caller"].rsplit(".", 1)[-1]: site["verdict"] for site in change["sites"]
    }


def _change(delta: StructuralDelta, name: str) -> ConventionChange:
    (change,) = [
        c
        for c in delta["convention_changes"]
        if c["qualified_name"].partition("(")[0].endswith(f".{name}")
    ]
    return change


def _python(root: Path, *calls: str) -> list[str]:
    errors = []
    for call in calls:
        result = subprocess.run(
            [sys.executable, "-B", "-c", f"import shop; shop.{call}()"],
            cwd=root,
            capture_output=True,
            text=True,
            encoding=cs.ENCODING_UTF8,
            check=False,
        )
        errors.append(result.stderr.strip().splitlines()[-1] if result.stderr else "")
    return errors


# --- Python ------------------------------------------------------------------


def test_the_issue_repro_is_changed_and_breaks_its_callers(temp_repo: Path) -> None:
    edited = CART_PY.replace(
        "    def total(self):", "    @property\n    def total(self):"
    ).replace("    @staticmethod\n", "")

    delta = _edit(
        temp_repo, {"cart.py": CART_PY, "shop.py": SHOP_PY}, "cart.py", edited
    )

    assert delta["symbols"]["changed"] == [
        f"{PROJECT}.cart.Cart.tax",
        f"{PROJECT}.cart.Cart.total",
    ]
    total = _change(delta, "total")
    assert total["changes"] == [cs.DELTA_CONVENTION_BECAME_ACCESSOR]
    assert total["before"] == []
    assert total["after"] == ["@property"]
    # One site per call, though the graph drew it before and after the edit.
    assert len(total["sites"]) == 1
    assert _verdicts(delta, "total") == {"subtotal": cs.DELTA_CONVENTION_CALLS_ACCESSOR}
    assert _change(delta, "tax")["changes"] == [cs.DELTA_CONVENTION_NO_LONGER_STATIC]
    # `Cart().tax(3)` now binds the instance to `x`; `Cart.tax(4)` still
    # reaches the plain function and passes it 4.
    assert _verdicts(delta, "tax") == {
        "vat": cs.DELTA_CONVENTION_REBOUND,
        "vat_through_class": cs.DELTA_ARITY_OK,
    }
    assert has_findings(delta)
    # What Python itself says about the edited tree.
    subtotal, vat, through_class = _python(
        temp_repo, "subtotal", "vat", "vat_through_class"
    )
    assert "'int' object is not callable" in subtotal
    assert "takes 1 positional argument but 2 were given" in vat
    assert through_class == ""


def test_a_classmethod_made_an_instance_method_breaks_its_class_calls(
    temp_repo: Path,
) -> None:
    edited = CART_PY.replace("    @classmethod\n", "")

    delta = _edit(
        temp_repo, {"cart.py": CART_PY, "shop.py": SHOP_PY}, "cart.py", edited
    )

    assert _change(delta, "make")["changes"] == [
        cs.DELTA_CONVENTION_NO_LONGER_CLASSMETHOD
    ]
    # Negative: through an instance the receiver is still bound.
    assert _verdicts(delta, "make") == {
        "fresh": cs.DELTA_CONVENTION_REBOUND,
        "fresh_from_instance": cs.DELTA_ARITY_OK,
    }
    assert has_findings(delta)
    fresh, from_instance = _python(temp_repo, "fresh", "fresh_from_instance")
    assert "missing 1 required positional argument" in fresh
    assert from_instance == ""


def test_a_property_made_a_method_breaks_its_reads(temp_repo: Path) -> None:
    cart = CART_PY.replace(
        "    def total(self):", "    @property\n    def total(self):"
    )
    shop = SHOP_PY.replace("Cart().total()", "Cart().total + 1")

    delta = _edit(temp_repo, {"cart.py": cart, "shop.py": shop}, "cart.py", CART_PY)

    assert _change(delta, "total")["changes"] == [
        cs.DELTA_CONVENTION_NO_LONGER_ACCESSOR
    ]
    assert _verdicts(delta, "total") == {"subtotal": cs.DELTA_CONVENTION_READS_METHOD}
    assert has_findings(delta)


def test_a_static_method_that_drops_its_self_keeps_its_callers(
    temp_repo: Path,
) -> None:
    # Negative: `def tax(self, x)` becoming `@staticmethod def tax(x)` is
    # the refactor that keeps `Cart().tax(3)` passing 3 as `x`.
    cart = CART_PY.replace(
        "    @staticmethod\n    def tax(x):", "    def tax(self, x):"
    )

    delta = _edit(temp_repo, {"cart.py": cart, "shop.py": SHOP_PY}, "cart.py", CART_PY)

    assert f"{PROJECT}.cart.Cart.tax" in delta["symbols"]["changed"]
    assert _verdicts(delta, "tax")["vat"] == cs.DELTA_ARITY_OK
    assert not has_findings(delta)


@pytest.mark.parametrize(
    "decorate",
    [
        pytest.param(
            lambda text: text.replace(
                "    def total(self):",
                "    @functools.lru_cache(maxsize=None)\n    def total(self):",
            ).replace("class Cart:", "import functools\n\n\nclass Cart:"),
            id="cache-decorator",
        ),
        pytest.param(
            lambda text: text.replace(
                "        return x * 2", "        return x * 2  # vat"
            ),
            id="comment-only",
        ),
    ],
)
def test_a_change_that_keeps_the_convention_is_no_finding(
    temp_repo: Path, decorate: Callable[[str], str]
) -> None:
    # Negative: a decorator that leaves the call form alone, or a comment.
    delta = _edit(
        temp_repo,
        {"cart.py": CART_PY, "shop.py": SHOP_PY},
        "cart.py",
        decorate(CART_PY),
    )

    assert delta["convention_changes"] == []
    assert not has_findings(delta)


def test_self_rebinds_where_cls_does_not() -> None:
    # Through `self` the receiver is now bound as `x`; through `cls` the
    # plain function still takes 4 as `x`.
    plain = _method("tax", "cart.py", ("x",))
    static = plain._replace(decorators=("@staticmethod",))
    old, new = _convention(static), _convention(plain)
    assert old is not None
    assert new is not None
    site = _call("cart.py", 1, 0, plain)

    verdicts = [
        _convention_verdict(site, static, plain, old, new, _SiteForm(True, receiver))
        for receiver in (cs.DELTA_RECEIVER_INSTANCE, cs.DELTA_RECEIVER_CLASS)
    ]

    assert verdicts == [cs.DELTA_CONVENTION_REBOUND, cs.DELTA_ARITY_OK]


def _method(name: str, path: str, params: tuple[str, ...]) -> Definition:
    return Definition(
        label=cs.NodeLabel.METHOD.value,
        qualified_name=f"{PROJECT}.cart.Cart.{name}",
        name=name,
        path=path,
        start_line=1,
        end_line=2,
        positional_params=params,
        fingerprint="",
        fingerprint_nodes=0,
        branches=frozenset(),
        decorators=(),
        modifiers=(),
    )


def _call(path: str, line: int, col: int, callee: Definition) -> CallSite:
    return CallSite(
        caller=f"{PROJECT}.shop.caller",
        caller_path=path,
        rel=cs.RelationshipType.CALLS.value,
        resolution=cs.EdgeResolution.EXACT.value,
        spread_args=False,
        call_qualifier=None,
        callee=callee.qualified_name,
        callee_path=callee.path,
        line=line,
        col=col,
        arg_count=0,
        kwarg_names=(),
        star_args=False,
    )


def test_a_local_bound_once_from_the_class_is_rebound(temp_repo: Path) -> None:
    # `c = Cart()` is how Python code usually holds an instance: a name its
    # function binds once, from the class itself, holds one wherever it is
    # read, so `c.tax(3)` binds it as `Cart().tax(3)` does (PR #3311 review).
    shop = (
        "from cart import Cart\n\n\n"
        "def via_local():\n    c = Cart()\n    return c.tax(3)\n\n\n"
        "def via_annotated():\n    c: Cart = Cart()\n    return c.tax(3)\n"
    )
    edited = CART_PY.replace("    @staticmethod\n", "")

    delta = _edit(temp_repo, {"cart.py": CART_PY, "shop.py": shop}, "cart.py", edited)

    assert _verdicts(delta, "tax") == {
        "via_local": cs.DELTA_CONVENTION_REBOUND,
        "via_annotated": cs.DELTA_CONVENTION_REBOUND,
    }
    assert has_findings(delta)
    for error in _python(temp_repo, "via_local", "via_annotated"):
        assert "takes 1 positional argument but 2 were given" in error


def test_a_route_decorator_change_is_a_changed_symbol(temp_repo: Path) -> None:
    app = (
        "from flask import Flask\n\napp = Flask(__name__)\n\n\n"
        "@app.route('/x', methods=['DELETE'])\ndef drop():\n    return 'ok'\n"
    )

    delta = _edit(
        temp_repo, {"app.py": app}, "app.py", app.replace("'DELETE'", "'GET'")
    )

    assert delta["symbols"]["changed"] == [f"{PROJECT}.app.drop"]
    assert delta["convention_changes"] == []


def test_cgr_check_fails_on_the_issue_repro(temp_repo: Path) -> None:
    root = temp_repo
    store, _updater = _index(root, {"cart.py": CART_PY, "shop.py": SHOP_PY})
    for args in (
        ["init", "-q"],
        ["add", "-A"],
        ["-c", "user.email=x@x", "-c", "user.name=x", "commit", "-qm", "init"],
    ):
        subprocess.run(["git", *args], cwd=root, check=True, capture_output=True)
    (root / "cart.py").write_text(
        CART_PY.replace("    def total(self):", "    @property\n    def total(self):"),
        encoding="utf-8",
    )
    parsers, queries = load_parsers()

    delta = run_check(root, "HEAD", PROJECT, store, parsers, queries)

    assert delta["symbols"]["changed"] == [f"{PROJECT}.cart.Cart.total"]
    assert _verdicts(delta, "total") == {"subtotal": cs.DELTA_CONVENTION_CALLS_ACCESSOR}
    assert has_findings(delta)


# --- TypeScript ---------------------------------------------------------------

CART_TS = """export class Cart {
  items: number[] = [1, 2];

  total(): number {
    return this.items.length;
  }

  static tax(x: number): number {
    return x * 2;
  }

  static twice(x: number): number {
    return this.tax(x) * 2;
  }

  scale(x: number): number {
    return x * this.total();
  }

  peek(): number {
    return this.secret();
  }

  secret(): number {
    return 1;
  }

  shared(): number {
    return 2;
  }
}
"""
SHOP_TS = """import { Cart } from "./cart";

export function subtotal(): number {
  return new Cart().total();
}

export function vat(): number {
  return Cart.tax(3);
}

export function scaled(): number {
  return new Cart().scale(2);
}

export function reveal(): number {
  return new Cart().secret();
}

export class Sub extends Cart {
  viaSub(): number {
    return this.shared();
  }
}
"""


def _tsc(root: Path) -> str:
    assert _TSC is not None
    result = subprocess.run(
        [_TSC, "--noEmit", "--strict", "--target", "es2022", "cart.ts", "shop.ts"],
        cwd=root,
        capture_output=True,
        text=True,
        encoding=cs.ENCODING_UTF8,
        check=False,
    )
    return result.stdout


@needs_tsc
def test_typescript_get_and_static_flips_break_their_callers(
    temp_repo: Path,
) -> None:
    edited = (
        CART_TS.replace("  total(): number {", "  get total(): number {")
        .replace("  static tax(", "  tax(")
        .replace("x * this.total()", "x * this.total")
    )
    files = {"cart.ts": CART_TS, "shop.ts": SHOP_TS}

    delta = _edit(temp_repo, files, "cart.ts", edited)

    assert _change(delta, "total")["changes"] == [cs.DELTA_CONVENTION_BECAME_ACCESSOR]
    # `scale` now reads the getter, which the edit wrote; a read of what was
    # a method claims nothing, as in Python.
    assert _verdicts(delta, "total") == {
        "scale": cs.DELTA_ARITY_UNKNOWN,
        "subtotal": cs.DELTA_CONVENTION_CALLS_ACCESSOR,
    }
    assert _change(delta, "tax")["changes"] == [cs.DELTA_CONVENTION_NO_LONGER_STATIC]
    # `this` in a static method is the class.
    assert _verdicts(delta, "tax") == {
        "twice": cs.DELTA_CONVENTION_NEEDS_INSTANCE,
        "vat": cs.DELTA_CONVENTION_NEEDS_INSTANCE,
    }
    assert has_findings(delta)
    errors = _tsc(temp_repo)
    assert "TS6234" in errors, errors
    assert "TS2339" in errors, errors


@needs_tsc
def test_typescript_private_breaks_only_callers_outside_the_class(
    temp_repo: Path,
) -> None:
    edited = CART_TS.replace("  secret(): number {", "  private secret(): number {")

    delta = _edit(
        temp_repo, {"cart.ts": CART_TS, "shop.ts": SHOP_TS}, "cart.ts", edited
    )

    assert _change(delta, "secret")["changes"] == [
        cs.DELTA_CONVENTION_VISIBILITY_NARROWED
    ]
    # Negative: `this.secret()` inside the class keeps its access.
    assert _verdicts(delta, "secret") == {
        "peek": cs.DELTA_ARITY_OK,
        "reveal": cs.DELTA_CONVENTION_INACCESSIBLE,
    }
    errors = _tsc(temp_repo)
    assert "TS2341" in errors, errors
    assert errors.count("error TS") == 1, errors


# --- Java ---------------------------------------------------------------------

CART_JAVA = """public class Cart {
  public static int tax(int x) { return x * 2; }
  public static int twice(int x) { return tax(x) * 2; }
  public int viaThis() { return this.tax(1); }
  public int total() { return 3; }
  public int scale(int x) { return x * total(); }
}
"""
SHOP_JAVA = """public class Shop {
  public int vat() { return Cart.tax(3); }
  public int sub() {
    Cart c = new Cart();
    return c.total();
  }
  public int scaled() {
    Cart c = new Cart();
    return c.scale(2);
  }
}
"""


def _javac(root: Path) -> str:
    assert _JAVAC is not None
    result = subprocess.run(
        [_JAVAC, "-d", str(root.parent / "classes"), "Cart.java", "Shop.java"],
        cwd=root,
        capture_output=True,
        text=True,
        encoding=cs.ENCODING_UTF8,
        check=False,
        # A set JAVA_TOOL_OPTIONS makes the JVM announce itself on stderr.
        env={k: v for k, v in os.environ.items() if k != "JAVA_TOOL_OPTIONS"},
    )
    return result.stderr


@needs_javac
def test_java_static_removed_and_private_break_their_callers(
    temp_repo: Path,
) -> None:
    edited = CART_JAVA.replace("public static int tax", "public int tax").replace(
        "public int total()", "private int total()"
    )

    delta = _edit(
        temp_repo, {"Cart.java": CART_JAVA, "Shop.java": SHOP_JAVA}, "Cart.java", edited
    )

    # A bare `tax(x)` in a static method names the class; `this.tax(1)` an
    # instance, which still reaches it.
    assert _verdicts(delta, "tax") == {
        "twice(int)": cs.DELTA_CONVENTION_NEEDS_INSTANCE,
        "vat()": cs.DELTA_CONVENTION_NEEDS_INSTANCE,
        "viaThis()": cs.DELTA_ARITY_OK,
    }
    assert _change(delta, "total")["changes"] == [
        cs.DELTA_CONVENTION_VISIBILITY_NARROWED
    ]
    # The bare `total()` inside the class keeps its access.
    assert _verdicts(delta, "total") == {
        "scale(int)": cs.DELTA_ARITY_OK,
        "sub()": cs.DELTA_CONVENTION_INACCESSIBLE,
    }
    assert has_findings(delta)
    errors = _javac(temp_repo)
    assert "non-static method tax(int)" in errors
    assert "has private access" in errors


@pytest.mark.parametrize(
    ("receiver", "parameter", "verdict"),
    [
        ("b", "b: any", cs.DELTA_ARITY_UNKNOWN),
        ("b", "b", cs.DELTA_ARITY_UNKNOWN),
        ("a", "b: any", cs.DELTA_CONVENTION_INACCESSIBLE),
    ],
)
def test_an_edited_member_call_needs_its_new_binding(
    temp_repo: Path, receiver: str, parameter: str, verdict: str
) -> None:
    cart = (
        "export class Cart {\n  scale(x: number): number {\n    return x * 2;\n  }\n}\n"
    )
    shop = (
        'import { Cart } from "./cart";\n\n'
        f"export function via({parameter}) {{\n"
        "  const a = new Cart();\n  return a.scale(2);\n}\n"
    )
    files = {"cart.ts": cart, "shop.ts": shop}
    store, updater = _index(temp_repo, files)
    (temp_repo / "cart.ts").write_text(
        cart.replace("  scale(", "  private scale("), encoding="utf-8"
    )
    (temp_repo / "shop.ts").write_text(
        "\n" + shop.replace("return a.scale", f"return {receiver}.scale"),
        encoding="utf-8",
    )
    delta = observe(
        store.fetch_all,
        PROJECT,
        list(files),
        lambda: updater.reingest(list(files)),
        repo_root=temp_repo,
    )
    assert _verdicts(delta, "scale") == {"via": verdict}
    assert has_findings(delta) == (verdict == cs.DELTA_CONVENTION_INACCESSIBLE)


@pytest.mark.parametrize(
    ("before_body", "after_shop", "verdict"),
    [
        pytest.param(
            "def subtotal():\n    return Cart().total + 1\n",
            "from cart import Cart\n\n\ndef subtotal():\n    return Cart().total + 1\n",
            cs.DELTA_CONVENTION_READS_METHOD,
            id="unchanged-construction-in-edited-file",
        ),
        pytest.param(
            "def subtotal():\n    c = Cart()\n    return c.total + 1\n",
            "from cart import Cart\n\n\ndef subtotal():\n    c = Cart()\n    return c.total + 1\n",
            cs.DELTA_CONVENTION_READS_METHOD,
            id="unchanged-sole-local-in-edited-file",
        ),
        pytest.param(
            "def subtotal():\n    return Cart().total + 1\n",
            "from other import Cart\n\n\ndef subtotal():\n    return Cart().total + 1\n",
            cs.DELTA_ARITY_UNKNOWN,
            id="rebound-import-downgrades",
        ),
        pytest.param(
            "def subtotal():\n    return Cart().total + 1\n",
            "from cart import Cart\nCart = object\n\ndef subtotal():\n    return Cart().total + 1\n",
            cs.DELTA_ARITY_UNKNOWN,
            id="shadowed-class-downgrades",
        ),
        pytest.param(
            "def subtotal():\n    return Cart().total + 1\n",
            "from cart import Cart\n\n\ndef other():\n    Cart = object\n    return Cart\n\n\ndef subtotal():\n    return Cart().total + 1\n",
            cs.DELTA_CONVENTION_READS_METHOD,
            id="sibling-local-binding-keeps-reads-method",
        ),
        pytest.param(
            "def subtotal():\n    return Cart().total + 1\n",
            "from cart import Cart\n\n\ndef mutate():\n    global Cart\n    Cart = object\n\n\ndef subtotal():\n    return Cart().total + 1\n",
            cs.DELTA_ARITY_UNKNOWN,
            id="sibling-global-mutation-downgrades",
        ),
    ],
)
def test_property_to_method_in_edited_caller_file_reestablishes_explicit_receiver(
    temp_repo: Path, before_body: str, after_shop: str, verdict: str
) -> None:
    cart = CART_PY.replace(
        "    def total(self):", "    @property\n    def total(self):"
    )
    other = "class Cart:\n    total = 1\n"
    before_shop = f"from cart import Cart\n\n{before_body}"
    files = {"cart.py": cart, "other.py": other, "shop.py": before_shop}
    store, updater = _index(temp_repo, files)
    (temp_repo / "cart.py").write_text(CART_PY, encoding="utf-8")
    (temp_repo / "shop.py").write_text(after_shop, encoding="utf-8")
    changed = ["cart.py", "shop.py"]
    delta = observe(
        store.fetch_all,
        PROJECT,
        changed,
        lambda: updater.reingest(changed),
        repo_root=temp_repo,
    )
    assert _verdicts(delta, "total") == {"subtotal": verdict}
    assert has_findings(delta) == (verdict == cs.DELTA_CONVENTION_READS_METHOD)


@pytest.mark.parametrize(
    ("source", "site_line", "class_line", "import_line", "expected"),
    [
        pytest.param(
            "class Cart:\n    pass\n\nx: int\n\ndef f():\n    return Cart()\n",
            7,
            1,
            None,
            True,
            id="top-level-class-with-bare-annotation",
        ),
        pytest.param(
            "class Cart:\n    pass\n\nclass Outer:\n    def m(self):\n        return Cart()\n",
            6,
            1,
            None,
            True,
            id="class-method-reads-top-level-class",
        ),
        pytest.param(
            "from cart import Cart\nfrom other import helper\nfn = lambda x: Cart()\n",
            3,
            None,
            1,
            True,
            id="lambda-and-unrelated-import",
        ),
        pytest.param(
            "from cart import Cart\nfrom other import *\ndef f():\n    return Cart()\n",
            4,
            None,
            1,
            False,
            id="wildcard-import-invalidates",
        ),
        pytest.param(
            "from cart import Cart\nxs = [Cart := object for _ in range(1)]\ndef f():\n    return Cart()\n",
            4,
            None,
            1,
            False,
            id="comprehension-walrus-invalidates",
        ),
        pytest.param(
            "from cart import Cart\ndef f(Cart):\n    return Cart()\n",
            3,
            None,
            1,
            False,
            id="parameter-shadowing-invalidates",
        ),
        pytest.param(
            "from cart import Cart\ndef f():\n    return [Cart() for Cart in range(1)]\n",
            3,
            None,
            1,
            False,
            id="enclosing-comprehension-target-invalidates",
        ),
        pytest.param(
            "class Cart:\n    pass\n",
            2,
            99,
            None,
            False,
            id="mismatched-class-line",
        ),
        pytest.param(
            "from cart import Cart\n",
            1,
            None,
            99,
            False,
            id="mismatched-import-line",
        ),
    ],
)
def test_py_name_is_uniquely_bound_scopes_and_edge_cases(
    source: str,
    site_line: int,
    class_line: int | None,
    import_line: int | None,
    expected: bool,
) -> None:
    import ast

    from codebase_rag.structural_delta import _py_name_is_uniquely_bound

    parsed = ast.parse(source)
    result = _py_name_is_uniquely_bound(
        parsed,
        "Cart",
        site_line,
        class_line=class_line,
        import_line=import_line,
    )
    assert result is expected
