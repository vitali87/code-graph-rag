#!/usr/bin/env python3
"""Refuse a macOS library whose string table dyld will not map.

macOS 27 loads a library only when its symbol string table starts on an
8-byte boundary, and older releases load it either way. The `strip` rustc runs
leaves the table wherever the symbols end, on a 4-byte boundary about half the
time, so a wheel could pass its tests on an older runner and still not import
on a user's Mac. rust/cgr_graph_rs/build.rs has the linker strip instead; this
checks what came out.

Takes libraries or wheels. Exit status: 0 when every library in them is
aligned, 1 when one is not or cannot be read as a Mach-O library.
"""

from __future__ import annotations

import struct
import sys
import zipfile
from collections.abc import Iterator
from pathlib import Path

MH_MAGIC_64 = 0xFEEDFACF
FAT_MAGIC = 0xCAFEBABE
LC_SYMTAB = 0x2
ALIGNMENT = 8
WHEEL_SUFFIX = ".whl"
LIBRARY_SUFFIXES = (".so", ".dylib")

MISALIGNED = (
    "{name}: string table at offset {offset}, not a multiple of 8: macOS 27 refuses it."
)
UNREADABLE = "{name}: {error}"
NOTHING = "No library to check in: {names}"
ALIGNED = "{name}: string table aligned."


def string_table_offsets(data: bytes) -> list[int]:
    """The string table's offset in each architecture `data` holds."""
    if data[:4] == struct.pack(">I", FAT_MAGIC):
        (count,) = struct.unpack_from(">I", data, 4)
        slices = [struct.unpack_from(">IIIII", data, 8 + 20 * i) for i in range(count)]
        return [
            _string_table_offset(data[offset : offset + size])
            for _cpu, _sub, offset, size, _align in slices
        ]
    return [_string_table_offset(data)]


def _string_table_offset(data: bytes) -> int:
    magic, _cpu, _sub, _type, commands, _size, _flags, _pad = struct.unpack_from(
        "<IIIIIIII", data
    )
    if magic != MH_MAGIC_64:
        raise ValueError("not a 64-bit Mach-O library")
    position = 32
    for _ in range(commands):
        command, size = struct.unpack_from("<II", data, position)
        if command == LC_SYMTAB:
            return struct.unpack_from("<IIIIII", data, position)[4]
        position += size
    raise ValueError("no symbol table")


def _libraries(path: Path) -> Iterator[tuple[str, bytes]]:
    if path.suffix != WHEEL_SUFFIX:
        yield path.name, path.read_bytes()
        return
    with zipfile.ZipFile(path) as wheel:
        for name in wheel.namelist():
            if name.endswith(LIBRARY_SUFFIXES):
                yield f"{path.name}/{name}", wheel.read(name)


def _problem(name: str, data: bytes) -> str | None:
    try:
        offsets = string_table_offsets(data)
    except (struct.error, ValueError) as error:
        return UNREADABLE.format(name=name, error=error)
    for offset in offsets:
        if offset % ALIGNMENT:
            return MISALIGNED.format(name=name, offset=offset)
    return None


def main(arguments: list[str]) -> int:
    checked = 0
    failed = False
    for argument in arguments:
        for name, data in _libraries(Path(argument)):
            checked += 1
            if problem := _problem(name, data):
                failed = True
                print(problem, file=sys.stderr)  # noqa: T201
            else:
                print(ALIGNED.format(name=name))  # noqa: T201
    if not checked:
        print(NOTHING.format(names=" ".join(arguments)), file=sys.stderr)  # noqa: T201
        return 1
    return int(failed)


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
