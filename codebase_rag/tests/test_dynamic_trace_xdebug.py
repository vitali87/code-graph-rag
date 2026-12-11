"""Xdebug computerized trace conversion, gzip decompression caps, and live PHP/PHPUnit runs."""

from __future__ import annotations

import gzip
import shutil
import subprocess
import textwrap
from pathlib import Path

import pytest

from codebase_rag import constants as cs
from codebase_rag.trace.records import TraceFormatError, read_trace_file
from codebase_rag.trace.xdebug import convert_xdebug_trace

_HEADER = "Version: 3.5.3\nFile format: 4\nTRACE START [2026-08-14 02:07:42]\n"
_FOOTER = "\t\t\t0.001855\t479056\nTRACE END   [2026-08-14 02:07:42]\n"


def _php_with_xdebug() -> str | None:
    php = shutil.which("php")
    if php is None:
        return None
    try:
        probe = subprocess.run(
            [php, "-r", 'echo extension_loaded("xdebug") ? "yes" : "no";'],
            capture_output=True,
            text=True,
            encoding=cs.ENCODING_UTF8,
            check=False,
            timeout=15,
        )
    except (subprocess.TimeoutExpired, OSError):
        return None
    return php if probe.stdout.strip() == "yes" else None


def _entry(
    level: int, fn_id: int, name: str, user_defined: int, inc: str, fn: str, line: int
) -> str:
    return f"{level}\t{fn_id}\t0\t0.001\t480000\t{name}\t{user_defined}\t{inc}\t{fn}\t{line}\t0"


def _exit(level: int, fn_id: int) -> str:
    return f"{level}\t{fn_id}\t1\t0.002\t480000"


def _sample_trace(repo: str) -> str:
    main = f"{repo}/main.php"
    registry = f"{repo}/src/Registry.php"
    rows = [
        _entry(1, 0, "{main}", 1, "", main, 0),
        _entry(2, 1, "require", 1, registry, main, 3),
        _exit(2, 1),
        _entry(2, 2, "describeAnimal", 1, "", main, 20),
        _entry(3, 3, r"App\Services\Dog->sound", 1, "", main, 13),
        _exit(3, 3),
        _exit(2, 2),
        _entry(2, 4, "describeAnimal", 1, "", main, 20),
        _entry(3, 5, r"App\Services\Cat->sound", 1, "", main, 13),
        _exit(3, 5),
        _exit(2, 4),
        _entry(2, 6, r"App\Services\Registry::handle", 1, "", main, 23),
        _entry(3, 7, "call_user_func", 0, "", registry, 16),
        _entry(4, 8, r"App\Services\Registry::greet", 1, "", registry, 16),
        _exit(4, 8),
        _exit(3, 7),
        _exit(2, 6),
        _exit(1, 0),
    ]
    return _HEADER + "\n".join(rows) + "\n" + _FOOTER


def test_xdebug_conversion_receivers_gzip_and_error_guards(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    repo = tmp_path.as_posix()
    text = _sample_trace(repo)
    plain = tmp_path / "run.xt"
    plain.write_text(text, encoding="utf-8")
    out = tmp_path / "trace.jsonl"
    count = convert_xdebug_trace(plain, output=out, workload="phpunit")
    hdr, recs = read_trace_file(out)
    recs = list(recs)
    assert hdr.language == cs.TRACE_LANGUAGE_PHP and count == len(recs)
    edges = {(r.caller.qualname, r.callee.qualname): r for r in recs}

    # Exact counts, internal call_user_func seen through, require excluded, toplevel/callsite/callee file recovered, receivers.
    assert edges[("describeAnimal", r"App\Services\Dog->sound")].count == 1
    assert edges[("{main}", "describeAnimal")].count == 2
    assert (r"App\Services\Registry::handle", r"App\Services\Registry::greet") in edges
    assert not any("call_user_func" in e or "require" in e for e in edges)
    assert all(
        r.caller.path == f"{repo}/main.php"
        for r in recs
        if r.caller.qualname == "{main}"
    )
    assert (
        edges[("describeAnimal", r"App\Services\Dog->sound")].caller.path,
        edges[("describeAnimal", r"App\Services\Dog->sound")].caller.line,
    ) == (f"{repo}/main.php", 13)
    assert (
        edges[("{main}", r"App\Services\Registry::handle")].callee.path,
        edges[("{main}", r"App\Services\Registry::handle")].callee.line,
    ) == (f"{repo}/src/Registry.php", 16)
    assert edges[("describeAnimal", r"App\Services\Dog->sound")].receiver_types == (
        "Dog",
    )
    assert edges[("describeAnimal", r"App\Services\Cat->sound")].receiver_types == (
        "Cat",
    )
    assert edges[("{main}", r"App\Services\Registry::handle")].receiver_types == ()
    assert all(r.workloads == ("phpunit",) for r in recs)

    # Gzipped trace produces identical records.
    gz = tmp_path / "run.xt.gz"
    gz.write_bytes(gzip.compress(text.encode(cs.ENCODING_UTF8)))
    gz_out = tmp_path / "gz.jsonl"
    assert convert_xdebug_trace(gz, output=gz_out, workload="phpunit") == count
    assert list(read_trace_file(gz_out)[1]) == recs

    # Malformed plain/gz, truncated gz, and gzip bomb are rejected.
    bad = tmp_path / "bad.xt"
    bad.write_text("not an xdebug trace\n", encoding="utf-8")
    with pytest.raises(ValueError):
        convert_xdebug_trace(bad, output=tmp_path / "x.jsonl")

    bad_gz = tmp_path / "bad.xt.gz"
    bad_gz.write_bytes(gzip.compress(b"not an xdebug trace\n"))
    with pytest.raises(TraceFormatError, match="File format: 4"):
        convert_xdebug_trace(bad_gz, output=tmp_path / "x.jsonl")

    trunc = tmp_path / "trunc.xt.gz"
    raw_gz = gz.read_bytes()
    trunc.write_bytes(raw_gz[: len(raw_gz) // 2])
    with pytest.raises(TraceFormatError, match="truncated or corrupt"):
        convert_xdebug_trace(trunc, output=tmp_path / "x.jsonl")

    limit = 64 * 1024
    monkeypatch.setattr(cs, "TRACE_MAX_DECOMPRESSED_BYTES", limit)
    bomb = tmp_path / "bomb.xt.gz"
    bomb.write_bytes(gzip.compress(bytes(limit * 64)))
    with pytest.raises(TraceFormatError, match="gunzip it"):
        convert_xdebug_trace(bomb, output=tmp_path / "x.jsonl")


_php = _php_with_xdebug()
_phpunit = shutil.which("phpunit")


@pytest.mark.slow
@pytest.mark.skipif(_php is None, reason="php with the Xdebug extension is unavailable")
def test_live_xdebug_and_phpunit_capture_dynamic_dispatch(tmp_path: Path) -> None:
    assert _php is not None
    (tmp_path / "app.php").write_text(
        textwrap.dedent("""\
            <?php
            interface Animal { public function sound(): string; }
            class Dog implements Animal { public function sound(): string { return "woof"; } }
            class Cat implements Animal { public function sound(): string { return "meow"; } }
            trait TGreeter { public function greet(): string { return get_class($this); } }
            class Service { use TGreeter; }
            function dispatch(Animal $a): string { return $a->sound(); }
            function run(): void {
                foreach ([new Dog(), new Cat(), new Dog()] as $a) { dispatch($a); }
                (new Service())->greet();
            }
            run();
            """),
        encoding="utf-8",
    )
    subprocess.run(
        [
            _php,
            "-d",
            "xdebug.mode=trace",
            "-d",
            "xdebug.start_with_request=yes",
            "-d",
            "xdebug.trace_format=1",
            "-d",
            "xdebug.output_dir=.",
            "-d",
            "xdebug.trace_output_name=run",
            "app.php",
        ],
        check=True,
        capture_output=True,
        cwd=tmp_path,
    )
    out = tmp_path / "trace.jsonl"
    assert (
        convert_xdebug_trace(
            next(tmp_path.glob("run.xt*")), output=out, workload="phpunit"
        )
        > 0
    )
    edges = {(r.caller.qualname, r.callee.qualname): r for r in read_trace_file(out)[1]}
    assert edges[("dispatch", "Dog->sound")].count == 2 and edges[
        ("dispatch", "Dog->sound")
    ].receiver_types == ("Dog",)
    assert edges[("dispatch", "Cat->sound")].receiver_types == ("Cat",)
    assert edges[("run", "Service->greet")].receiver_types == ("Service",)
