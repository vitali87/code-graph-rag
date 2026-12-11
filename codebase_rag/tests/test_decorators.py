from __future__ import annotations

import asyncio
from pathlib import Path
from unittest.mock import patch

import pytest

from codebase_rag.decorators import (
    async_timing_decorator,
    depth_guard,
    ensure_loaded,
    log_operation,
    mcp_try_except,
    recursion_guard,
    validate_project_path,
)


def test_ensure_loaded_and_log_operation() -> None:
    call_order: list[str] = []

    class MockLoader:
        def __init__(self) -> None:
            self._loaded = False

        def _ensure_loaded(self) -> None:
            self._loaded = True
            call_order.append("ensure_loaded")

        @ensure_loaded
        def get_data(self) -> str:
            call_order.append("get_data")
            return "data"

        @property
        @ensure_loaded
        def value(self) -> str:
            return "test"

    loader = MockLoader()
    assert not loader._loaded
    assert loader.value == "test"
    assert loader._loaded
    assert loader.get_data() == "data"
    assert call_order == ["ensure_loaded", "ensure_loaded", "get_data"]
    assert MockLoader.get_data.__name__ == "get_data"

    with patch("codebase_rag.decorators.logger") as mock_logger:

        @log_operation("Starting...", "Finished!")
        def named_op() -> str:
            return "result"

        assert named_op() == "result"
        assert named_op.__name__ == "named_op"
        assert [c[0][0] for c in mock_logger.info.call_args_list] == [
            "Starting...",
            "Finished!",
        ]


def test_async_timing_decorator() -> None:
    with patch("codebase_rag.decorators.logger") as mock_logger:

        @async_timing_decorator
        async def async_add(a: int, b: int) -> int:
            return a + b

        @async_timing_decorator
        async def async_failing() -> None:
            raise ValueError("async error")

        assert async_add.__name__ == "async_add"
        assert asyncio.run(async_add(2, 3)) == 5
        mock_logger.info.assert_called_once()
        assert "async_add" in mock_logger.info.call_args[0][0]

        _arg_1 = async_failing()
        with pytest.raises(ValueError, match="async error"):
            asyncio.run(_arg_1)


def test_validate_project_path() -> None:
    class ResultType:
        def __init__(self, file_path: str, error_message: str | None = None) -> None:
            self.file_path = file_path
            self.error_message = error_message

    class MockService:
        project_root = Path("/project")

        @validate_project_path(ResultType, "file_path")
        async def read(self, file_path: Path) -> ResultType:
            return ResultType(file_path=str(file_path))

        @validate_project_path(ResultType, "file_path")
        async def save(self, content: str, file_path: Path) -> ResultType:
            return ResultType(file_path=str(file_path))

    service = MockService()
    with patch.object(Path, "resolve", return_value=Path("/project/src/file.py")):
        valid = asyncio.run(service.read(file_path="src/file.py"))
        assert valid.error_message is None
        saved = asyncio.run(service.save("my content", "src/file.py"))
        assert saved.error_message is None
        assert "file.py" in saved.file_path

    outside = asyncio.run(service.read(file_path="../etc/passwd"))
    assert outside.error_message is not None
    assert "outside" in outside.error_message.lower()

    bad_type = asyncio.run(service.read(file_path=123))  # type: ignore[arg-type]
    assert bad_type.error_message is not None


def test_recursion_guard() -> None:
    calls: list[str] = []
    received_kwargs: list[dict[str, str | None]] = []

    def kw_key(self: object, a: str, b: str, **kwargs: str | None) -> str:
        received_kwargs.append(dict(kwargs))
        return f"{a}:{b}"

    class Analyzer:
        def __init__(self) -> None:
            self.n = 0

        @recursion_guard(key_func=lambda self, key, **_: key)
        def analyze(self, key: str, *, fail: bool = False) -> str | None:
            self.n += 1
            calls.append(key)
            if fail:
                raise ValueError("boom")
            if key == "recurse" and self.n < 5:
                return self.analyze(key)
            return f"result_{key}"

        @recursion_guard(key_func=lambda self, key: key, guard_name="shared")
        def shared_a(self, key: str) -> str | None:
            calls.append(f"sa:{key}")
            return self.shared_b(key)

        @recursion_guard(key_func=lambda self, key: key, guard_name="shared")
        def shared_b(self, key: str) -> str | None:
            calls.append(f"sb:{key}")
            return self.shared_a(key)

        @recursion_guard(key_func=lambda self, key: key, guard_name="guard_a")
        def sep_a(self, key: str) -> str | None:
            calls.append(f"a:{key}")
            return self.sep_b(key)

        @recursion_guard(key_func=lambda self, key: key, guard_name="guard_b")
        def sep_b(self, key: str) -> str | None:
            calls.append(f"b:{key}")
            return self.sep_a(key)

        @recursion_guard(key_func=kw_key)
        def process(self, a: str, b: str, optional: str | None = None) -> str | None:
            if optional == "loop":
                return self.process(a, b, optional=optional)
            return "done"

    analyzer = Analyzer()
    assert analyzer.analyze("recurse") is None
    assert analyzer.n == 1
    assert analyzer.analyze("k1") == "result_k1"
    assert analyzer.analyze("k1") == "result_k1"
    assert analyzer.analyze("k2") == "result_k2"

    with pytest.raises(ValueError, match="boom"):
        analyzer.analyze("k1", fail=True)
    assert analyzer.analyze("k1") == "result_k1"

    calls.clear()
    assert analyzer.shared_a("t") is None
    assert calls == ["sa:t"]
    calls.clear()
    assert analyzer.sep_a("t") is None
    assert calls == ["a:t", "b:t"]

    assert analyzer.process("x", "y", optional="z") == "done"
    assert received_kwargs == [{"optional": "z"}]
    assert analyzer.process("x", "y", optional="loop") is None


def test_mcp_try_except() -> None:
    @mcp_try_except(lambda e: f"error: {e}")
    async def handler(a: int, b: str, exc: BaseException | None = None) -> str:
        if exc is not None:
            raise exc
        return f"{a}-{b}"

    @mcp_try_except(lambda msg: {"error": msg, "status": "failed"})
    async def dict_handler() -> dict[str, str]:
        raise RuntimeError("db error")

    assert handler.__name__ == "handler"
    assert asyncio.run(handler(1, "test")) == "1-test"
    assert asyncio.run(handler(1, "x", ValueError("bad"))) == "error: bad"
    assert asyncio.run(dict_handler()) == {"error": "db error", "status": "failed"}

    for fatal in (KeyboardInterrupt(), SystemExit(1), asyncio.CancelledError()):
        _arg_1 = handler(0, "x", fatal)
        with pytest.raises(type(fatal)):
            asyncio.run(_arg_1)


def test_depth_guard() -> None:
    @depth_guard(max_depth=3, guard_name="_test_depth_guard_limit")
    def descend(n: int) -> int | None:
        if n == 0:
            return 0
        inner = descend(n - 1)
        return None if inner is None else inner + 1

    assert descend(2) == 2
    assert descend(10) is None
    assert descend(2) == 2

    @depth_guard(max_depth=4, guard_name="_test_depth_guard_shared")
    def ping(n: int) -> int | None:
        return 0 if n == 0 else pong(n - 1)

    @depth_guard(max_depth=4, guard_name="_test_depth_guard_shared")
    def pong(n: int) -> int | None:
        return 0 if n == 0 else ping(n - 1)

    assert ping(3) == 0
    assert ping(4) is None
