"""Issue #2736: functions a framework or the interpreter registers by decorator
are not dead code.

The default root decorators covered `route`, `task`, `fixture`, `command` and
the rest, but not Celery's `@shared_task`, Flask's `@app.errorhandler` and
request hooks, FastAPI's `@app.exception_handler` / `@app.middleware`,
`@atexit.register`, Django's `@receiver` or SQLAlchemy's
`@event.listens_for`. A private handler registered that way has no caller in
the code and was reported dead. A `functools.singledispatch` implementation
(`@generic.register`) is live exactly when its generic is.
"""

from __future__ import annotations

from pathlib import Path

import pytest

from codebase_rag.dead_code import default_dead_code_config, normalize_decorator_root
from evals.dead_code import cgr_dead_code

PROJECT = "proj"


def _dead(
    tmp_path: Path, source: str, decorator_roots: tuple[str, ...] = ()
) -> set[str]:
    root = tmp_path / PROJECT
    root.mkdir()
    (root / "app.py").write_text(source, encoding="utf-8")
    config = default_dead_code_config(False, False)
    # As `--decorator-root` adds them (cli._dead_code_config).
    config = config._replace(
        root_decorators=config.root_decorators
        | {normalize_decorator_root(d) for d in decorator_roots}
    )
    dead = cgr_dead_code(root, PROJECT, config)
    return {qn.removeprefix(f"{PROJECT}.app.") for qn in dead}


@pytest.mark.parametrize(
    "decorator",
    [
        "@shared_task",
        "@app.errorhandler(404)",
        "@app.before_request",
        "@app.after_request",
        "@app.teardown_request",
        "@bp.before_app_request",
        "@api.exception_handler(ValueError)",
        '@api.middleware("http")',
        "@atexit.register",
        "@admin.register(Author)",
        "@receiver(post_save)",
        '@event.listens_for(Engine, "connect")',
    ],
)
def test_a_registered_private_handler_is_not_dead(
    tmp_path: Path, decorator: str
) -> None:
    source = f"{decorator}\ndef _handler(*args):\n    return 1\n"

    assert "_handler" not in _dead(tmp_path, source)


SINGLEDISPATCH = """import functools


@functools.singledispatch
def _render(obj):
    return str(obj)


@_render.register
def _render_int(obj: int):
    return f"int:{obj}"


@_render.register(float)
def _render_float(obj):
    return f"float:{obj}"
"""

USED = "\n\ndef show(x):\n    return _render(x)\n"


def test_a_singledispatch_implementation_lives_with_its_live_generic(
    tmp_path: Path,
) -> None:
    dead = _dead(tmp_path, SINGLEDISPATCH + USED)

    assert not {"_render", "_render_int", "_render_float"} & dead


# Negative: what must not change.


def test_the_implementations_of_a_dead_generic_stay_dead(tmp_path: Path) -> None:
    dead = _dead(tmp_path, SINGLEDISPATCH)

    assert {"_render", "_render_int", "_render_float"} <= dead


@pytest.mark.parametrize(
    "decorator",
    [
        "@functools.lru_cache",
        "@staticmethod_like",
        "@my.decorates",
        # The project's own registry: only `atexit` and Django's `admin` are
        # rooted by default, and `--decorator-root registry.register` adds it.
        "@registry.register",
        "@myatexit.register",
    ],
)
def test_an_unrelated_decorator_does_not_root(tmp_path: Path, decorator: str) -> None:
    source = f"{decorator}\ndef _handler(*args):\n    return 1\n"

    assert "_handler" in _dead(tmp_path, source)
