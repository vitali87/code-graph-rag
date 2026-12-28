"""The LuaLS stdio subset used by the indexer. Only one request is in flight."""

from __future__ import annotations

import json
import os
import subprocess
from collections.abc import Generator
from contextlib import contextmanager
from pathlib import Path
from threading import Timer
from typing import IO, NamedTuple
from urllib.parse import unquote

from loguru import logger
from pydantic import JsonValue

from ..scip.index import Positions

type _Message = dict[str, JsonValue]
_TIMEOUT = 90
_EXIT_TIMEOUT = 1
_MAX_MESSAGE = 8 * 1024 * 1024
_HEADER = b"Content-Length"
_UTF16 = "utf-16"
_VERSION = "2.0"
DEFINITION = "textDocument/definition"
TYPE_DEFINITION = "textDocument/typeDefinition"


class Location(NamedTuple):
    uri: str
    row: int
    column: int


class Client:
    def __init__(self, writer: IO[bytes], reader: IO[bytes]) -> None:
        self.writer = writer
        self.reader = reader
        self.positions: dict[str, Positions] = {}
        self.number = 0

    def _send(self, message: _Message) -> None:
        message["jsonrpc"] = _VERSION
        data = json.dumps(message, ensure_ascii=False).encode()
        self.writer.write(_HEADER + b": %d\r\n\r\n" % len(data) + data)
        self.writer.flush()

    def _read(self) -> _Message:
        size = 0
        for _ in range(16):
            line = self.reader.readline(1024)
            if not line:
                raise EOFError
            if line == b"\r\n":
                break
            name, _, value = line.partition(b":")
            if name.lower() == _HEADER.lower():
                size = int(value)
        else:
            raise ValueError
        if not 0 < size <= _MAX_MESSAGE:
            raise ValueError
        message: _Message = json.loads(self.reader.read(size))
        if not isinstance(message, dict):
            raise ValueError
        return message

    def _request(self, method: str, params: _Message) -> JsonValue:
        self.number += 1
        self._send({"method": method, "params": params, "id": self.number})
        while True:
            message = self._read()
            if "method" in message:
                if "id" in message:
                    self._answer(message)
                continue
            if message.get("id") != self.number or "error" in message:
                raise ValueError
            return message.get("result")

    def _answer(self, message: _Message) -> None:
        method = message["method"]
        params = message.get("params")
        if method == "workspace/configuration" and isinstance(params, dict):
            items = params.get("items")
            if isinstance(items, list):
                self._send({"id": message["id"], "result": [{} for _ in items]})
                return
        if method == "window/workDoneProgress/create":
            self._send({"id": message["id"], "result": None})
            return
        self._send(
            {
                "id": message["id"],
                "error": {"code": -32601, "message": "Method not supported"},
            }
        )

    def initialize(self, root: Path) -> None:
        info = self._request(
            "initialize",
            {
                "rootUri": root.as_uri(),
                "processId": os.getpid(),
                "capabilities": {
                    "offsetEncoding": [_UTF16],
                    "general": {"positionEncodings": [_UTF16]},
                },
            },
        )
        caps = info.get("capabilities") if isinstance(info, dict) else None
        # LuaLS 3.x counts Unicode scalars for its UTF-8 option. Request
        # standard UTF-16 instead and translate both sides of the lookup.
        if (
            not isinstance(caps, dict)
            or caps.get("positionEncoding", caps.get("offsetEncoding", _UTF16))
            != _UTF16
        ):
            raise ValueError
        self._send({"method": "initialized", "params": {}})

    def open_document(self, uri: str, text: str) -> None:
        self.positions[unquote(uri)] = Positions.utf16(uri, text.encode())
        self._send(
            {
                "method": "textDocument/didOpen",
                "params": {
                    "textDocument": {
                        "uri": uri,
                        "languageId": "lua",
                        "version": 1,
                        "text": text,
                    }
                },
            }
        )

    def lookup(
        self, method: str, uri: str, row: int, column: int
    ) -> tuple[Location, ...]:
        """Every place the server names, or none once one of them is unusable."""
        raw = self.positions[unquote(uri)].lines[row]
        if not raw.isascii():
            column = len(raw[:column].decode().encode("utf-16-le")) // 2
        result = self._request(
            method,
            {
                "textDocument": {"uri": uri},
                "position": {"line": row, "character": column},
            },
        )
        places = [
            self._location(place)
            for place in (result if isinstance(result, list) else [result])
        ]
        found = tuple(place for place in places if place is not None)
        return found if len(found) == len(places) else ()

    def _location(self, result: JsonValue) -> Location | None:
        if not isinstance(result, dict):
            return None
        target = result.get("uri", result.get("targetUri"))
        span = result.get("range", result.get("targetSelectionRange"))
        start = span.get("start") if isinstance(span, dict) else None
        if not isinstance(start, dict) or not isinstance(target, str):
            return None
        line, col = start.get("line"), start.get("character")
        if type(line) is not int or type(col) is not int or min(line, col) < 0:
            return None
        uri = unquote(target)
        if positions := self.positions.get(uri):
            point = positions.point(line, col)
            if point is None:
                return None
            col = point.col
        return Location(uri, line, col)

    def shutdown(self) -> None:
        self._request("shutdown", {})
        self._send({"method": "exit", "params": {}})


def _close(client: Client, process: subprocess.Popen[bytes]) -> None:
    # Every answer is in by now, so a server that does not leave when asked
    # (LuaLS 3.18 stays on after `exit`) costs none: the caller kills it.
    try:
        client.shutdown()
        client.writer.close()
        process.wait(timeout=_EXIT_TIMEOUT)
    except (OSError, ValueError, EOFError, subprocess.SubprocessError) as error:
        logger.debug("LuaLS did not exit by itself: {error}", error=repr(error))


@contextmanager
def session(binary: str, root: Path, meta: Path) -> Generator[Client]:
    args = [
        binary,
        f"--logpath={root.parent / 'log'}",
        f"--metapath={meta}",
        "--locale=en-us",
    ]
    with subprocess.Popen(
        args,
        cwd=root.parent,
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.DEVNULL,
    ) as process:
        assert process.stdin is not None and process.stdout is not None
        timer = Timer(_TIMEOUT, process.kill)
        timer.start()
        try:
            client = Client(process.stdin, process.stdout)
            client.initialize(root)
            yield client
            _close(client, process)
        finally:
            timer.cancel()
            if process.poll() is None:
                process.kill()
