"""Fuzz harness smoke, seed decoding, and fault-detection contracts."""

from __future__ import annotations

import contextlib
import importlib.util
import os
import shlex
import struct
import sys
from collections.abc import Callable
from pathlib import Path
from types import ModuleType
from typing import Any

import pytest

FUZZ_DIR = Path(__file__).resolve().parents[2] / "fuzz"
_KNOWN_DEFECT_SEEDS = {
    "edge_truncated_identifier.bin",
    "edge_truncated_identifier_tail.bin",
}
_EDIT_KINDS = 10
_RECOVERY_SOURCES = {
    "c_sharp": (
        b"public interface ILogger {\n    void M()\n#if NET\n"
        b"        => Impl()\n#endif\n    ;\n    void N() { }\n}\n",
        "_blank_csharp_directives",
    ),
    "cpp": (b"class Foo {\n public:\n  MY_EXPORT\n  void f();\n};\n", "_blank"),
    "c": (b"API_EXPORT\nint f(void) { return 0; }\n", "_blank"),
}


class _StubProvider:
    """Faithful port of atheris FuzzedDataProvider methods used by the harnesses."""

    def __init__(self, data: bytes) -> None:
        self._data = data
        self._front = 0
        self._remaining = len(data)

    def _advance(self, count: int) -> None:
        count = min(count, self._remaining)
        self._front += count
        self._remaining -= count

    def remaining_bytes(self) -> int:
        return self._remaining

    def ConsumeIntInRange(self, low: int, high: int) -> int:  # noqa: N802
        if low == high:
            return low
        span = high - low
        bits = span.bit_length()
        result = 0
        offset = 0
        while offset < bits and (span >> offset) > 0 and self._remaining != 0:
            self._remaining -= 1
            result = (result << 8) | self._data[self._front + self._remaining]
            offset += 8
        return low + (result % (span + 1))

    def ConsumeBool(self) -> bool:  # noqa: N802
        return bool(self.ConsumeIntInRange(0, 1))

    def ConsumeBytes(self, count: int) -> bytes:  # noqa: N802
        count = min(count, self._remaining)
        out = self._data[self._front : self._front + count]
        self._advance(count)
        return out

    def ConsumeUnicodeNoSurrogates(self, count: int) -> str:  # noqa: N802
        if count == 0 or self._remaining == 0:
            return ""
        if self._remaining == 1:
            self._advance(1)
            return ""
        spec = self._data[self._front]
        self._advance(1)
        if spec & 1:
            take = min(count, self._remaining)
            buf = bytes(b & 0x7F for b in self._data[self._front : self._front + take])
            self._advance(take)
            return buf.decode("ascii")
        if spec & 2:
            take = min(count * 2, self._remaining)
            even = take & ~1
            values = struct.unpack(
                f"<{even // 2}H", self._data[self._front : self._front + even]
            )
            self._advance(take)
            return "".join(
                chr(v - 0xD800 if 0xD800 <= v < 0xE000 else v) for v in values
            )
        take = min(count * 4, self._remaining)
        groups = take & ~3
        values = struct.unpack(
            f"<{groups // 4}I", self._data[self._front : self._front + groups]
        )
        self._advance(take)
        out = []
        for value in values:
            value &= 0x1FFFFF
            if value & 0x100000:
                value &= ~0x0F0000
            if 0xD800 <= value < 0xE000:
                value -= 0xD800
            out.append(chr(value))
        return "".join(out)


def _stub_atheris() -> ModuleType:
    module = ModuleType("atheris")

    @contextlib.contextmanager
    def instrument_imports() -> Any:
        yield

    module.instrument_imports = instrument_imports  # type: ignore[attr-defined]
    module.instrument_func = lambda func: func  # type: ignore[attr-defined]
    module.FuzzedDataProvider = _StubProvider  # type: ignore[attr-defined]
    module.Setup = lambda *a, **k: None  # type: ignore[attr-defined]
    module.Fuzz = lambda *a, **k: None  # type: ignore[attr-defined]
    return module


def import_harness_module(name: str) -> ModuleType:
    path = FUZZ_DIR / f"{name}.py"
    assert path.exists(), f"harness {name} is missing from {FUZZ_DIR}"
    original = sys.modules.get("atheris")
    original_env = {key: os.environ.get(key) for key in ("PYDANTIC_DISABLE_PLUGINS",)}
    sys.modules["atheris"] = _stub_atheris()
    try:
        spec = importlib.util.spec_from_file_location(f"_fuzz_{name}", path)
        assert spec is not None
        assert spec.loader is not None
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        return module
    finally:
        if original is None:
            sys.modules.pop("atheris", None)
        else:
            sys.modules["atheris"] = original
        for key, value in original_env.items():
            if value is None:
                os.environ.pop(key, None)
            else:
                os.environ[key] = value


@pytest.fixture(scope="module")
def corpus_builder() -> ModuleType:
    spec = importlib.util.spec_from_file_location(
        "_fuzz_build_corpus", FUZZ_DIR / "build_corpus.py"
    )
    assert spec is not None
    assert spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.fixture(scope="module")
def parse_harness() -> ModuleType:
    return import_harness_module("fuzz_parse_source")


@pytest.fixture(scope="module")
def shell_harness() -> ModuleType:
    return import_harness_module("fuzz_shell_command")


@pytest.fixture(scope="module")
def cypher_harness() -> ModuleType:
    return import_harness_module("fuzz_cypher_guard")


@pytest.fixture(scope="module")
def dependency_harness() -> ModuleType:
    return import_harness_module("fuzz_dependency_manifest")


def _selecting(harness: ModuleType, language: str, source: bytes) -> bytes | None:
    names = [str(each) for each in harness._LANGUAGES]
    if language not in names:
        return None
    if len(names) == 1:
        return source
    return source + bytes([names.index(language)])


def test_parse_harness_seeds_oracles_recovery_and_query_slots(
    parse_harness: ModuleType,
    corpus_builder: ModuleType,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from codebase_rag import constants as cs
    from codebase_rag import query_predicates
    from codebase_rag.language_spec import LANGUAGE_FQN_SPECS
    from codebase_rag.parsers.cpp import preproc_recovery
    from codebase_rag.types_defs import LanguageQueries

    corpus = FUZZ_DIR / "corpus" / "fuzz_parse_source"
    seeds = sorted(corpus.iterdir())
    assert seeds
    for seed in seeds:
        parse_harness.fuzz_parse_source(seed.read_bytes())

    languages = [str(lang) for lang in parse_harness._LANGUAGES]

    # Known open-defect seeds still trip the truncation oracle.
    for name in sorted(_KNOWN_DEFECT_SEEDS):
        raw = (corpus / name).read_bytes()
        payload = (
            raw
            if len(languages) == 1
            else raw[:-1] + bytes([languages.index(cs.SupportedLanguage.PYTHON)])
        )
        parse_harness._TRUNCATED_NAMES.clear()
        parse_harness.fuzz_parse_source(payload)
        assert parse_harness._TRUNCATED_NAMES, name

    # Truncated names across available grammars, valid non-ASCII identifiers, U+FFFD (Lua), and cap bound.
    for lang_name, src in [
        ("PYTHON", b"def al\xffpha():\n    return 1\n"),
        ("LUA", b"function al\xffpha() return 1 end\n"),
        ("JS", b"function al\xffpha() { return 1; }\n"),
    ]:
        lang = getattr(cs.SupportedLanguage, lang_name)
        if lang in parse_harness._PARSERS:
            parse_harness._TRUNCATED_NAMES.clear()
            tree = parse_harness._PARSERS[lang].parse(src)
            parse_harness._extract_names(lang, tree.root_node, src)
            assert parse_harness._TRUNCATED_NAMES, lang_name

    if cs.SupportedLanguage.LUA in parse_harness._PARSERS:
        lua = cs.SupportedLanguage.LUA
        for src, expect_flag in [
            (b"function Greeter.greet(n) return n end\n", False),
            (b"function Greeter.gr\xffeet(n) return n end\n", True),
        ]:
            parse_harness._TRUNCATED_NAMES.clear()
            parse_harness._extract_names(
                lua, parse_harness._PARSERS[lua].parse(src).root_node, src
            )
            assert bool(parse_harness._TRUNCATED_NAMES) is expect_flag

    py = cs.SupportedLanguage.PYTHON
    for ident in ("alpha", "caf\u00e9", "\u00e9lan", "\u51fd\u6570"):
        src = f"def {ident}():\n    return 1\n".encode()
        parse_harness._TRUNCATED_NAMES.clear()
        parse_harness._extract_names(
            py, parse_harness._PARSERS[py].parse(src).root_node, src
        )
        assert not parse_harness._TRUNCATED_NAMES, ident

    for lead in (b"\n", b"\n\n\n", b"    \n\t"):
        if payload := _selecting(
            parse_harness, "python", lead + b"def al\xffpha():\n    pass\n"
        ):
            parse_harness._TRUNCATED_NAMES.clear()
            parse_harness.fuzz_parse_source(payload)
            assert parse_harness._TRUNCATED_NAMES
        if payload := _selecting(
            parse_harness, "python", lead + "def caf\u00e9():\n    pass\n".encode()
        ):
            parse_harness._TRUNCATED_NAMES.clear()
            parse_harness.fuzz_parse_source(payload)
            assert not parse_harness._TRUNCATED_NAMES

    # Cap bound on distinct truncated names.
    parse_harness._TRUNCATED_NAMES.clear()
    limit = parse_harness._TRUNCATED_NAME_LIMIT
    for idx in range(limit + 30):
        src = f"def na{idx}me():\n    return 1\n".encode().replace(b"na", b"n\xffa", 1)
        parse_harness._extract_names(
            py, parse_harness._PARSERS[py].parse(src).root_node, src
        )
    assert 0 < len(parse_harness._TRUNCATED_NAMES) <= limit

    # Planted fault in get_name surfaces.
    orig_spec = LANGUAGE_FQN_SPECS[py]
    LANGUAGE_FQN_SPECS[py] = orig_spec._replace(
        get_name=lambda n: (
            (_ for _ in ()).throw(IndexError("planted"))
            if n.type == "function_definition"
            else orig_spec.get_name(n)
        )
    )
    try:
        src = b"def f():\n    return 1\n"
        _arg_1 = parse_harness._PARSERS[py].parse(src).root_node
        with pytest.raises(IndexError, match="planted"):
            parse_harness._extract_names(py, _arg_1, src)
    finally:
        LANGUAGE_FQN_SPECS[py] = orig_spec

    # Preproc recovery retries & recovered-tree offset alignment.
    for lang, (src, retry_name) in _RECOVERY_SOURCES.items():
        if (payload := _selecting(parse_harness, lang, src)) is None:
            continue
        real_retry = getattr(preproc_recovery, retry_name)
        hits: list[bool] = []
        monkeypatch.setattr(
            preproc_recovery,
            retry_name,
            lambda *a, _r=real_retry: (hits.append(True), _r(*a))[1],
        )
        parse_harness.fuzz_parse_source(payload)
        assert hits, lang
        monkeypatch.setattr(preproc_recovery, retry_name, real_retry)

    if (
        cs_payload := _selecting(
            parse_harness,
            "c_sharp",
            (
                "class K {\n    void M()\n#if X\n        => Impl()\n#endif\n    ;\n    // "
                + "\u00e9" * 12
                + "\nvoid N() { }\n}\n"
            ).encode(),
        )
    ) is not None:
        parse_harness._TRUNCATED_NAMES.clear()
        parse_harness.fuzz_parse_source(cs_payload)
        assert not parse_harness._TRUNCATED_NAMES

    # Every compiled query slot is executed.
    slots = [k for k, h in LanguageQueries.__annotations__.items() if "Query" in str(h)]
    real_cursor = parse_harness.QueryCursor
    seen_q: set[int] = set()
    monkeypatch.setattr(
        parse_harness, "QueryCursor", lambda q: (seen_q.add(id(q)), real_cursor(q))[1]
    )
    for lang in parse_harness._LANGUAGES:
        seen_q.clear()
        if payload := _selecting(parse_harness, str(lang), b"x\n"):
            parse_harness.fuzz_parse_source(payload)
        queries = parse_harness._QUERIES[lang]
        assert not [
            s
            for s in slots
            if queries.get(s) is not None and id(queries[s]) not in seen_q
        ], lang
    monkeypatch.setattr(parse_harness, "QueryCursor", real_cursor)

    # Edge, language-named, predicate, and recovery seeds reach intended targets when grammars installed.
    named = [s for s in seeds if not s.stem.startswith(("edge_", "repro_"))]
    if all(s.stem in languages for s in named):
        for seed in named:
            p = _StubProvider(seed.read_bytes())
            idx = p.ConsumeIntInRange(0, len(languages) - 1)
            src = p.ConsumeBytes(p.remaining_bytes())
            assert languages[idx] == seed.stem
            assert src
            assert src.decode("utf-8", "replace")[0].isprintable()

        targeted = (
            corpus_builder.RECOVERY_EDGE_CASES | corpus_builder.PREDICATE_EDGE_CASES
        )
        for name in targeted:
            assert (corpus / f"edge_{name}.bin").exists(), name
        for seed in sorted(corpus.glob("edge_*.bin")):
            expected = targeted.get(seed.stem.removeprefix("edge_"), ("python", b""))[0]
            if expected in languages:
                p = _StubProvider(seed.read_bytes())
                assert languages[p.ConsumeIntInRange(0, len(languages) - 1)] == expected

    real_pred = query_predicates.query_predicate
    for name, (lang, raw) in corpus_builder.PREDICATE_EDGE_CASES.items():
        if lang not in parse_harness._PARSERS:
            continue
        bad_seen: list[bytes] = []

        def _spy(
            pred: str, args: list[tuple[str, str]], pi: int, caps: dict[str, list[Any]]
        ) -> bool:
            if pred.startswith(cs.QUERY_PREDICATE_REWRITE_PREFIX):
                for val, kind in args:
                    if kind == cs.QUERY_PREDICATE_ARG_CAPTURE:
                        for node in caps.get(val, []):
                            try:
                                (node.text or b"").decode()
                            except UnicodeDecodeError:
                                bad_seen.append(node.text or b"")
            return real_pred(pred, args, pi, caps)

        monkeypatch.setattr(query_predicates, "query_predicate", _spy)
        parse_harness.fuzz_parse_source((corpus / f"edge_{name}.bin").read_bytes())
        assert bad_seen, name
        monkeypatch.setattr(query_predicates, "query_predicate", real_pred)

    for name, (lang, raw) in corpus_builder.RECOVERY_EDGE_CASES.items():
        if lang in parse_harness._PARSERS:
            parser = parse_harness._PARSERS[lang]
            assert (
                preproc_recovery.parse_with_preproc_recovery(
                    parser, raw, lang
                ).root_node.text
                != parser.parse(raw).root_node.text
            ), name


def test_shell_harness_seeds_invariants_and_fault_detection(
    shell_harness: ModuleType,
    corpus_builder: ModuleType,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from codebase_rag.config import AppConfig

    corpus = FUZZ_DIR / "corpus" / "fuzz_shell_command"
    seeds = sorted(corpus.iterdir())
    assert seeds
    for seed in seeds:
        shell_harness.fuzz_shell_command(seed.read_bytes())

    # Seed decoding & coverage of all suffixes/operators/verdict prefixes.
    table = corpus_builder.SHELL_SEEDS
    assert {s.stem for s in seeds} == set(table)
    for name, expected in table.items():
        p = _StubProvider((corpus / f"{name}.bin").read_bytes())
        sc = p.ConsumeIntInRange(0, shell_harness.SUFFIX_CHOICES - 1)
        rs = p.ConsumeIntInRange(0, shell_harness.RESPELL_SEEDS)
        cmd = p.ConsumeUnicodeNoSurrogates(shell_harness.MAX_COMMAND_CHARS)
        actual = (cmd, sc, rs)
        assert actual == expected, name
    assert {
        c % len(shell_harness.STRUCTURAL_SUFFIXES) for _, c, _ in table.values()
    } == set(range(len(shell_harness.STRUCTURAL_SUFFIXES)))
    assert {
        c // len(shell_harness.STRUCTURAL_SUFFIXES) for _, c, _ in table.values()
    } == set(range(len(shell_harness.OPERATORS)))

    strict, yolo, root = (
        shell_harness.STRICT,
        shell_harness.YOLO,
        shell_harness.SANDBOX_ROOT,
    )
    for name, (cmd, _, _) in table.items():
        if any(
            lk in cmd and not (root / lk).is_symlink()
            for lk in ("linked_dir", "linked_file", "-linked", "inner_link", "loop")
        ):
            continue
        allowed, yolo_ok = strict.refusal(cmd) is None, yolo.refusal(cmd) is None
        if name.startswith("allowed_"):
            assert allowed, name
        elif name.startswith("nonint_"):
            assert allowed, name
            assert shell_harness._noninteractive_denial(cmd, root) is not None, name
        elif name.startswith("yolo_only_"):
            assert not allowed, name
            assert yolo_ok, name
        else:
            assert not allowed, name
            assert not yolo_ok, name

    # Settings defaults, confinement oracle, and respelling round-trip.
    fields = AppConfig.model_fields
    assert (
        shell_harness.APPROVAL_FREE_PROGRAMS
        == fields["SHELL_READ_ONLY_COMMANDS"].default
    )
    assert shell_harness.NONINTERACTIVE_PROGRAMS == (
        fields["SHELL_READ_ONLY_COMMANDS"].default
        | fields["SHELL_NONINTERACTIVE_READ_COMMANDS"].default
    )
    assert fields["SHELL_SAFE_GIT_SUBCOMMANDS"].default == frozenset()
    for esc in ("/etc/passwd", "../outside/secret.txt", "sub/../../outside"):
        assert not shell_harness._contained(esc)
    for ins in ("data.txt", "sub/../data.txt", "not-yet-created", ".", "a\x00b"):
        assert shell_harness._contained(ins)
    argv = ["rm", "-rf", "a b", "it's", 'q"x', "back\\slash", "", "-"]
    for style in range(shell_harness.RESPELL_STYLES):
        assert (
            shlex.split(" ".join(shell_harness._respell_token(t, style) for t in argv))
            == argv
        )

    def _drive(cmd: str, sc: int = 0, rs: int = 0) -> None:
        shell_harness.fuzz_shell_command(corpus_builder.encode_shell_seed(cmd, sc, rs))

    # Control: unplanted commands pass across suffix choices.
    for cmd in (
        "ls",
        "perl -e 1",
        "rm ../outside_project",
        "git status",
        "xargs ls",
        "cat /etc/passwd",
        "echo hi > out.txt",
    ):
        _drive(cmd, 0, 0)

    # Planted faults are detected by the harness.
    orig_screen = shell_harness.ShellCommander._screen
    with monkeypatch.context() as mp:
        mp.setattr(
            shell_harness.ShellCommander,
            "_screen",
            lambda self, c: (
                (_ for _ in ()).throw(ValueError("planted"))
                if "boom" in c
                else orig_screen(self, c)
            ),
        )
        with pytest.raises(AssertionError, match="default screen .*raised ValueError"):
            _drive("echo boom")

    with monkeypatch.context() as mp:
        mp.setattr(shell_harness, "_requires_approval", lambda _c: False)
        with pytest.raises(AssertionError, match="runs without approval"):
            _drive("ls")

    with monkeypatch.context() as mp:
        mp.setattr(shell_harness, "_noninteractive_denial", lambda *_: None)
        with pytest.raises(AssertionError, match="escapes the project root"):
            _drive("cat /etc/passwd")
        with pytest.raises(AssertionError, match="non-read-only program"):
            _drive("git status")

    with monkeypatch.context() as mp:
        mp.setattr(
            shell_harness.ShellCommander,
            "_screen",
            lambda self, c: (
                (None, shell_harness._parse_command(c))
                if "&&" in c
                else orig_screen(self, c)
            ),
        )
        with pytest.raises(AssertionError, match="suffix laundering"):
            _drive("echo hi", sc=0)

    with monkeypatch.context() as mp:
        mp.setattr(
            shell_harness.ShellCommander,
            "_screen",
            lambda self, c: (
                (None, shell_harness._parse_command(c))
                if c.startswith("xargs ")
                else orig_screen(self, c)
            ),
        )
        with pytest.raises(AssertionError, match="allows the wrapping"):
            _drive("rm ../outside_project")

    with monkeypatch.context() as mp:
        mp.setattr(
            shell_harness.ShellCommander,
            "_screen",
            lambda self, c: (
                ("planted refusal", []) if "'" in c else orig_screen(self, c)
            ),
        )
        with pytest.raises(AssertionError, match="flipped the default screen"):
            _drive("ls x", rs=1)


def test_incremental_harness_seeds_plans_and_closed_defect_detection(
    corpus_builder: ModuleType, monkeypatch: pytest.MonkeyPatch
) -> None:
    harness = import_harness_module("fuzz_incremental_update")
    assert harness.EDIT_KINDS == _EDIT_KINDS
    corpus = FUZZ_DIR / "corpus" / "fuzz_incremental_update"
    seeds = sorted(corpus.iterdir())
    assert seeds
    for seed in seeds:
        harness.fuzz_incremental_update(seed.read_bytes())

    corpus_builder._check_editable_matches_harness()
    with monkeypatch.context() as mp:
        mp.setattr(corpus_builder, "EDIT_KINDS", _EDIT_KINDS - 1)
        with pytest.raises(SystemExit, match="EDIT_KINDS"):
            corpus_builder._check_editable_matches_harness()

    editable = (
        "main.py",
        "pkg/__init__.py",
        "pkg/app.py",
        "pkg/unrelated.py",
        "pkg/util.py",
    )
    expected_plans = {
        "truncate": [("main.py", 0)],
        "splice": [("pkg/app.py", 1)],
        "rewrite": [("pkg/app.py", 2)],
        "empty_file": [("pkg/app.py", 3)],
        "delete": [("pkg/util.py", 4)],
        "delete_recreate": [("pkg/app.py", 5)],
        "append_call": [("pkg/util.py", 6)],
        "multi_edit": [("pkg/util.py", 0), ("pkg/app.py", 4), ("main.py", 6)],
        "new_file": [("pkg/util.py", 7)],
        "rename": [("pkg/util.py", 8)],
        "move_to_new_dir": [("pkg/util.py", 9)],
    }
    seen_kinds: set[int] = set()
    for stem, plan in expected_plans.items():
        p = _StubProvider((corpus / f"{stem}.bin").read_bytes())
        p.ConsumeBool()
        count = p.ConsumeIntInRange(1, 3)
        decoded = [
            (
                editable[p.ConsumeIntInRange(0, len(editable) - 1)],
                p.ConsumeIntInRange(0, _EDIT_KINDS - 1),
            )
            for _ in range(count)
        ]
        assert decoded == plan, stem
        seen_kinds.update(k for _, k in decoded)
    assert seen_kinds == set(range(_EDIT_KINDS))

    # File create/rename/move, delete-then-rename skip, and #1799 atomic-save race reach reingest as expected.
    real_reingest = harness.GraphUpdater.reingest
    for seed_name, exp_paths, exp_del, expect_del_on_disk in [
        ("new_file.bin", ["pkg/util_new.py"], [], False),
        ("rename.bin", ["pkg/util_renamed.py"], ["pkg/util.py"], False),
        ("move_to_new_dir.bin", ["pkg/moved/util.py"], ["pkg/util.py"], False),
        ("delete_then_rename.bin", [], ["pkg/util.py"], False),
        ("repro_1799_deleted_but_present.bin", None, None, True),
    ]:
        seen: dict[str, Any] = {}

        def _spy(
            self: Any, paths: Any, deleted: Any = (), before_write: Any = None
        ) -> Any:
            seen["paths"] = sorted(map(str, paths))
            seen["deleted"] = sorted(map(str, deleted))
            seen["del_present"] = {
                str(d): (self.repo_path / str(d)).is_file() for d in deleted
            }
            return real_reingest(
                self, paths, deleted=deleted, before_write=before_write
            )

        with monkeypatch.context() as mp:
            mp.setattr(harness.GraphUpdater, "reingest", _spy)
            harness.fuzz_incremental_update((corpus / seed_name).read_bytes())
        if exp_paths is not None:
            assert (seen["paths"], seen["deleted"]) == (exp_paths, exp_del), seed_name
        if expect_del_on_disk:
            assert any(seen["del_present"].values()), seed_name

    # Replanting closed defects (#1794, #1798) fails the differential oracle.
    def _plant_stale_edge(u: Any) -> None:
        u.ingestor.ensure_relationship_batch(
            ("Function", "qualified_name", "proj.main.main"),
            "CALLS",
            ("Function", "qualified_name", "proj.pkg.app.run"),
        )

    def _plant_pkg(u: Any) -> None:
        u.ingestor.ensure_node_batch(
            "Package", {"qualified_name": "proj.pkg", "name": "pkg"}
        )

    for seed_name, planter, named in [
        (
            "repro_1794_truncated_to_no_definitions.bin",
            _plant_stale_edge,
            "proj.main.main",
        ),
        ("repro_1798_init_deleted.bin", _plant_pkg, "'Package', 'proj.pkg'"),
    ]:
        with monkeypatch.context() as mp:
            mp.setattr(
                harness.GraphUpdater,
                "reingest",
                lambda self, paths, deleted=(), before_write=None, _p=planter: (
                    res := real_reingest(
                        self, paths, deleted=deleted, before_write=before_write
                    ),
                    _p(self),
                    res,
                )[2],
            )
            _arg_1 = (corpus / seed_name).read_bytes()
            with pytest.raises(AssertionError, match="reingest disagreed") as exc:
                harness.fuzz_incremental_update(_arg_1)
            assert named in str(exc.value)


def test_cypher_harness_seeds_layout_and_fault_detection(
    cypher_harness: ModuleType,
    corpus_builder: ModuleType,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from codebase_rag.services import llm

    h, b = cypher_harness, corpus_builder
    h.fuzz_cypher_guard(b"")
    corpus = FUZZ_DIR / "corpus" / "fuzz_cypher_guard"
    seeds = sorted(corpus.glob("*.bin"))
    assert seeds
    for seed in seeds:
        h.fuzz_cypher_guard(seed.read_bytes())

    # Builder/harness layout agreement & max payload check.
    assert (b.CYPHER_HEADER, b.CYPHER_MAX_PAYLOAD) == (h.HEADER, h.MAX_PAYLOAD)
    assert b.CYPHER_MODES == {
        "raw": h.MODE_RAW,
        "query": h.MODE_QUERY,
        "plan": h.MODE_PLAN,
    }
    assert b.CYPHER_TOKEN_KINDS == tuple(f.__name__[1:] for f in h.TOKEN_KINDS)
    with pytest.raises(ValueError, match="payload"):
        b.cypher_record(0, 0, 0, b"x" * (b.CYPHER_MAX_PAYLOAD + 1))

    # Every seed selects the mode its prefix names and bypass seeds hold backtick specials.
    modes = {"raw": h.MODE_RAW, "query": h.MODE_QUERY, "plan": h.MODE_PLAN}
    for seed in seeds:
        data = seed.read_bytes()
        assert data[0] % h.MODES == modes[seed.stem.split("_", 1)[0]], seed.stem
    for name, ch in [
        ("query_unbounded_bracket_in_backtick_name", "]"),
        ("query_bounded_star_in_backtick_name", "*"),
    ]:
        q, _, _ = h.build_query((corpus / f"{name}.bin").read_bytes()[1:])
        assert any(ch in n for n in q.split(h.cs.CYPHER_BACKTICK)[1::2]), name

    # Planted broken guards, read-refusing plan check, backtick range check, and unexpected exceptions.
    def _accept(*_: Any) -> None:
        return None

    for seed_name, attr, broken, msg in [
        (
            "query_inert_literals_and_comments",
            "mask_literals_and_comments",
            lambda q, **_: q,
            "masked",
        ),
        (
            "query_keyword_split_by_block_comment",
            "_validate_cypher_read_only",
            _accept,
            "write keyword accepted",
        ),
        (
            "query_procedure_denied_backticked",
            "_validate_call_procedures",
            _accept,
            "disallowed procedure accepted",
        ),
        (
            "query_unbounded_bracket_in_backtick_name",
            "_validate_no_unbounded_paths",
            _accept,
            "unbounded path accepted",
        ),
        (
            "plan_writes_create_and_detach_delete",
            "check_plan",
            _accept,
            "writing plan was accepted",
        ),
        ("plan_refused_empty", "check_plan", _accept, "empty plan was accepted"),
        (
            "plan_reads_scans_and_allowed_procedure",
            "memgraph_plan_operators",
            lambda rows: [],
            "memgraph parsed",
        ),
        (
            "plan_reads_scans_and_allowed_procedure",
            "neo4j_plan_operators",
            lambda pairs: [],
            "neo4j parsed",
        ),
        (
            "raw_fenced_response",
            "_clean_cypher_response",
            lambda text: text,
            "terminator",
        ),
    ]:
        data = (corpus / f"{seed_name}.bin").read_bytes()
        with monkeypatch.context() as mp:
            mp.setattr(h, attr, broken)
            with pytest.raises(AssertionError, match=msg):
                h.fuzz_cypher_guard(data)

    with monkeypatch.context() as mp:
        mp.setattr(
            h,
            "check_plan",
            lambda _ops, q: (_ for _ in ()).throw(h.ex.ReadOnlyQueryError(q)),
        )
        _arg_1 = (corpus / "plan_reads_scans_and_allowed_procedure.bin").read_bytes()
        with pytest.raises(AssertionError, match="read-only plan was refused"):
            h.fuzz_cypher_guard(_arg_1)

    unquoting = llm.mask_literals_and_comments
    with monkeypatch.context() as mp:
        mp.setattr(llm, "mask_literals_and_comments", lambda q, **_: unquoting(q))
        _arg_1 = (corpus / "query_unbounded_bracket_in_backtick_name.bin").read_bytes()
        with pytest.raises(AssertionError, match="unbounded path accepted"):
            h.fuzz_cypher_guard(_arg_1)
        _arg_1 = (corpus / "query_bounded_star_in_backtick_name.bin").read_bytes()
        with pytest.raises(AssertionError, match="bounded path rejected"):
            h.fuzz_cypher_guard(_arg_1)

    with monkeypatch.context() as mp:
        mp.setattr(h, "VALIDATORS", (lambda q: (_ for _ in ()).throw(IndexError(q)),))
        _arg_1 = (corpus / "raw_fenced_response.bin").read_bytes()
        with pytest.raises(IndexError):
            h.fuzz_cypher_guard(_arg_1)


def test_dependency_harness_seeds_layout_and_fault_detection(
    dependency_harness: ModuleType,
    corpus_builder: ModuleType,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from codebase_rag.models import Dependency
    from codebase_rag.parsers import dependency_parser

    h, b = dependency_harness, corpus_builder
    h.fuzz_dependency_manifest(b"")
    h.fuzz_dependency_manifest(b"\x01")
    corpus = FUZZ_DIR / "corpus" / "fuzz_dependency_manifest"
    seeds = sorted(corpus.glob("*.bin"))
    assert seeds
    for seed in seeds:
        h.fuzz_dependency_manifest(seed.read_bytes())

    assert (b.DEPENDENCY_HEADER, b.DEPENDENCY_MAX_PAYLOAD) == (h.HEADER, h.MAX_PAYLOAD)
    assert [m for m, _ in b.DEPENDENCY_MANIFESTS.values()] == list(h.MANIFESTS)
    with pytest.raises(ValueError, match="payload"):
        b.dependency_record(0, 0, 0, b"x" * (b.DEPENDENCY_MAX_PAYLOAD + 1))

    modes = {"raw": h.MODE_RAW, "manifest": h.MODE_MANIFEST}
    for seed in seeds:
        mode, token, _ = seed.stem.split("_", 2)
        data = seed.read_bytes()
        assert data[0] % h.MODES == modes[mode]
        assert (
            h.MANIFESTS[data[1] % len(h.MANIFESTS)] == b.DEPENDENCY_MANIFESTS[token][0]
        )

    # Planted broken parsers & logger restoration.
    real_read = h.read_manifest
    mutations: list[tuple[str, Callable[[list[Any]], list[Any]], str]] = [
        (
            "manifest_packagejson_every_shape",
            lambda f: [*f, Dependency("x", "")],
            "reported",
        ),
        ("manifest_gomod_every_shape", lambda f: f[:-1], "reported"),
        (
            "manifest_csproj_every_shape",
            lambda f: [Dependency(d.name, d.spec + "!", d.properties) for d in f],
            "reported",
        ),
        (
            "manifest_cargo_every_shape",
            lambda f: [Dependency(d.name, 7, d.properties) for d in f],
            "wrong type",
        ),  # type: ignore[arg-type]
        (
            "manifest_pyproject_every_shape",
            lambda f: [Dependency(d.name, d.spec, {"group": 1}) for d in f],
            "wrong type",
        ),  # type: ignore[dict-item]
        (
            "manifest_requirements_every_shape",
            lambda f: (dependency_parser.logger.error("boom"), f)[1],
            "well-formed manifest failed",
        ),
    ]
    for seed_name, mutate, msg in mutations:
        data = (corpus / f"{seed_name}.bin").read_bytes()
        with monkeypatch.context() as mp:
            mp.setattr(
                h,
                "read_manifest",
                lambda p, _m=mutate: (parsed := real_read(p))._replace(
                    dependencies=_m(parsed.dependencies)
                ),
            )
            with pytest.raises(AssertionError, match=msg):
                h.fuzz_dependency_manifest(data)

    # String-as-list defect & parser logger restored after OSError.
    with monkeypatch.context() as mp:
        mp.setattr(
            h.dependency_parser,
            "_lines",
            lambda v: list(v) if isinstance(v, list | str) else [],
        )
        _arg_1 = (corpus / "manifest_pyproject_wrong_sections.bin").read_bytes()
        with pytest.raises(AssertionError, match="reported"):
            h.fuzz_dependency_manifest(_arg_1)

    real_logger = h.dependency_parser.logger
    with monkeypatch.context() as mp:
        mp.setattr(h, "read_manifest", lambda p: (_ for _ in ()).throw(OSError(p)))
        _arg_1 = (corpus / "manifest_gomod_every_shape.bin").read_bytes()
        with pytest.raises(OSError):
            h.fuzz_dependency_manifest(_arg_1)
    assert h.dependency_parser.logger is real_logger


def test_every_harness_silences_logging_and_build_script_bundles_deps() -> None:
    from loguru import logger

    from codebase_rag.constants.embedded_graph import EG_RUST_MODULE

    for name in (
        "fuzz_parse_source",
        "fuzz_shell_command",
        "fuzz_incremental_update",
        "fuzz_cypher_guard",
        "fuzz_dependency_manifest",
    ):
        harness = import_harness_module(name)
        captured: list[str] = []
        sink = logger.add(captured.append, level="DEBUG")
        try:
            harness.main()
            exec(
                "logger.warning('probe')",
                {"__name__": "codebase_rag.probe", "logger": logger},
            )  # noqa: S102
            assert not captured, f"{name}.main() leaves production logging on"
        finally:
            logger.enable("codebase_rag")
            logger.remove(sink)

    build_code = "\n".join(
        line
        for line in (FUZZ_DIR.parent / ".clusterfuzzlite" / "build.sh")
        .read_text()
        .splitlines()
        if not line.lstrip().startswith("#")
    )
    assert f"--collect-all={EG_RUST_MODULE}" in build_code
    if "evals" in (FUZZ_DIR / "fuzz_incremental_update.py").read_text():
        assert "export PYTHONPATH=" in build_code
        assert "--paths" in build_code
        pyproject = (FUZZ_DIR.parent / "pyproject.toml").read_text()
        include_line = next(
            ln for ln in pyproject.splitlines() if ln.strip().startswith("include =")
        )
        assert "evals" not in include_line
