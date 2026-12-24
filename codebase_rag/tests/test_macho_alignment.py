"""scripts/check_macho_alignment.py: a macOS library dyld would refuse fails
the wheel build, whatever macOS the runner has."""

from __future__ import annotations

import struct
import zipfile
from pathlib import Path

import pytest

from scripts import check_macho_alignment as check

ARM64 = 0x0100000C
X86_64 = 0x01000007


def _thin(stroff: int, *, cpu: int = ARM64, symtab: bool = True) -> bytes:
    # One unrelated load command first: the table is found by its type.
    uuid = struct.pack("<II16x", 0x1B, 24)
    table = struct.pack("<IIIIII", check.LC_SYMTAB, 24, 4096, 1, stroff, 64)
    commands = [uuid, table] if symtab else [uuid]
    body = b"".join(commands)
    header = struct.pack(
        "<IIIIIIII", check.MH_MAGIC_64, cpu, 0, 6, len(commands), len(body), 0, 0
    )
    return (header + body).ljust(512, b"\0")


def _universal(*slices: bytes) -> bytes:
    offset = 4096
    header = struct.pack(">II", check.FAT_MAGIC, len(slices))
    body = b""
    for data in slices:
        cpu = struct.unpack_from("<I", data, 4)[0]
        header += struct.pack(">IIIII", cpu, 0, offset + len(body), len(data), 12)
        body += data
    return header.ljust(offset, b"\0") + body


def _library(tmp_path: Path, data: bytes) -> Path:
    path = tmp_path / "cgr_graph_rs.abi3.so"
    path.write_bytes(data)
    return path


def _wheel(tmp_path: Path, data: bytes | None) -> Path:
    path = tmp_path / "cgr_graph_rs-0.1.0-cp312-abi3-macosx_11_0_arm64.whl"
    with zipfile.ZipFile(path, "w") as wheel:
        wheel.writestr("cgr_graph_rs/__init__.py", "")
        if data is not None:
            wheel.writestr("cgr_graph_rs/cgr_graph_rs.abi3.so", data)
    return path


@pytest.mark.parametrize("package", [_library, _wheel])
def test_an_aligned_library_passes(package, tmp_path: Path) -> None:
    assert check.main([str(package(tmp_path, _thin(8192)))]) == 0


@pytest.mark.parametrize("package", [_library, _wheel])
@pytest.mark.parametrize("stroff", [8193, 8196, 8199])
def test_a_misaligned_string_table_is_refused(
    package, stroff: int, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    assert check.main([str(package(tmp_path, _thin(stroff)))]) == 1
    assert str(stroff) in capsys.readouterr().err


@pytest.mark.parametrize("misaligned", [0, 1])
def test_either_half_of_a_universal_library_is_enough_to_refuse_it(
    misaligned: int, tmp_path: Path
) -> None:
    offsets = [8192, 8192]
    assert check.main([str(_library(tmp_path, _universal(*map(_thin, offsets))))]) == 0
    offsets[misaligned] = 8196
    slices = [
        _thin(offsets[0], cpu=X86_64),
        _thin(offsets[1], cpu=ARM64),
    ]
    assert check.main([str(_library(tmp_path, _universal(*slices)))]) == 1


@pytest.mark.parametrize(
    "data",
    [b"", b"\x7fELF" + bytes(64), _thin(8192)[:40], _thin(8192, symtab=False)],
    ids=["empty", "elf", "cut short", "no symbol table"],
)
def test_what_cannot_be_checked_is_refused(data: bytes, tmp_path: Path) -> None:
    assert check.main([str(_library(tmp_path, data))]) == 1


def test_a_wheel_without_a_library_is_refused(tmp_path: Path) -> None:
    assert check.main([str(_wheel(tmp_path, None))]) == 1


def test_naming_nothing_is_refused() -> None:
    assert check.main([]) == 1
