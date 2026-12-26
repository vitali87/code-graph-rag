"""Performance suite: two cgr installs timed on large pinned repositories.

Each repository in evals/performance_repos.json is fetched at its pinned commit
and put through what a user waits for, by the `cgr` command itself: a first
index into an empty graph, a second sync with nothing to do, and
`cgr graph tests-reaching` on the most called function. Both installs run on
the same machine, taking turns, and their graphs must be the same line for
line, so a speedup that loses part of the graph does not pass for one.

    uv run python -m evals.performance run django rails \\
        --cgr base=/path/to/main/.venv/bin/cgr --cgr head=.venv/bin/cgr
    uv run python -m evals.performance report evals/results/performance/*.json

CPU time is what the report compares: it moves far less than wall-clock time
when the machine is shared.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import shlex
import signal
import subprocess
import sys
import tempfile
from collections import Counter
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path

from loguru import logger

from codebase_rag import constants as cs
from codebase_rag.canonical_graph import (
    canonical,
    difference,
    read_graph,
    write_graph,
)
from codebase_rag.types_defs import ReferenceRepo
from scripts.reference_graphs import _index_env, cgr_command, fetch

from . import constants as ec
from . import logs as ls
from .types_defs import PerfRepo, PerfResult, PerfSample, PerfSide, PerfSideResult

_MANIFEST = Path(__file__).parent / ec.PERF_MANIFEST
_LAUNCHER = Path(__file__).parent / ec.PERF_LAUNCHER
_DEFAULT_CACHE = Path.home() / ".cache" / ec.PERF_CACHE_DIRNAME
_MIB = 1024 * 1024
_CALLABLE_LABELS = frozenset({cs.NodeLabel.FUNCTION.value, cs.NodeLabel.METHOD.value})


class CommandFailed(Exception):
    """A cgr command that exited with an error or ran past the limit."""


def load_manifest(path: Path = _MANIFEST) -> list[PerfRepo]:
    repos: list[PerfRepo] = json.loads(path.read_text(encoding=cs.ENCODING_UTF8))
    return repos


def _language_of_extension() -> dict[str, str]:
    """What cgr indexes a file as, by its extension, over every tier."""
    from codebase_rag.language_spec import LANGUAGE_SPECS
    from codebase_rag.parsers.ast_grep_tier import structural_tier_languages
    from codebase_rag.parsers.document_tier import DOCUMENT_EXTENSIONS

    languages = {
        extension: str(language)
        for language, spec in LANGUAGE_SPECS.items()
        for extension in spec.file_extensions
    }
    for name, extensions in structural_tier_languages().items():
        languages.update(dict.fromkeys(extensions, name))
    languages.update(dict.fromkeys(DOCUMENT_EXTENSIONS, cs.DOCUMENT_TIER_LANGUAGE))
    return languages


def uncovered_languages(repos: Sequence[PerfRepo]) -> list[str]:
    """The languages cgr indexes that no repository is here for."""
    covered = {language for repo in repos for language in repo["languages"]}
    return sorted(set(_language_of_extension().values()) - covered)


def _measure(
    command: Sequence[str], env: Mapping[str, str], work: Path, timeout_s: int
) -> PerfSample:
    """Run one command to its end and read what the kernel charged it for."""
    log = work / ec.PERF_LOG_FILE
    used = work / ec.PERF_USAGE_FILE
    used.unlink(missing_ok=True)
    with log.open("wb") as output:
        process = subprocess.Popen(
            [sys.executable, "-I", "-S", str(_LAUNCHER), str(used), *command],
            cwd=work,
            env=env,
            stdin=subprocess.DEVNULL,
            stdout=output,
            stderr=subprocess.STDOUT,
            # A group of its own, so the limit also ends what cgr started.
            start_new_session=True,
        )
        try:
            code = process.wait(timeout=timeout_s)
        except subprocess.TimeoutExpired as expired:
            raise CommandFailed(
                ls.PERF_TIMED_OUT.format(command=shlex.join(command), limit=timeout_s)
            ) from expired
        finally:
            if process.returncode is None:
                os.killpg(process.pid, signal.SIGKILL)
                process.wait()
    if code != 0:
        text = log.read_text(encoding=cs.ENCODING_UTF8, errors="replace")
        raise CommandFailed(
            ls.PERF_COMMAND_FAILED.format(
                command=shlex.join(command),
                code=code,
                output=text[-ec.PERF_ERROR_CHARS :].strip(),
            )
        )
    sample: PerfSample = json.loads(used.read_text(encoding=cs.ENCODING_UTF8))
    return sample


def _fields(line: str) -> list[str]:
    # A canonical line's fields: JSON escapes a tab, so none holds one.
    return line.split(cs.REFERENCE_FIELD_SEPARATOR)


def _most_called(lines: Sequence[str]) -> str:
    """The function or method with the most call edges, first by name of those
    that tie: the one whose callers are the most work to walk."""
    calls: Counter[str] = Counter()
    for line in lines:
        fields = _fields(line)
        if fields[0] != cs.REFERENCE_EDGE_TAG:
            continue
        # E, type, the caller's label and key, the callee's label and key.
        _, kind, _, _, label, key, *_ = fields
        if kind == cs.RelationshipType.CALLS and label in _CALLABLE_LABELS:
            calls[json.loads(key)] += 1
    return min(calls, key=lambda name: (-calls[name], name), default="")


def _modules_by_language(lines: Sequence[str]) -> dict[str, int]:
    language_of = _language_of_extension()
    counts: Counter[str] = Counter()
    for line in lines:
        fields = _fields(line)
        if fields[:2] != [cs.REFERENCE_NODE_TAG, cs.NodeLabel.MODULE.value]:
            continue
        suffix = Path(json.loads(fields[3]).get(cs.KEY_PATH) or "").suffix
        if (language := language_of.get(suffix)) is not None:
            counts[language] += 1
    return dict(sorted(counts.items()))


def _graph_mib(home: Path) -> float:
    return sum(f.stat().st_size for f in home.rglob("*") if f.is_file()) / _MIB


class _Visit:
    """One side's turn in a round: an install, its empty home and its commands."""

    def __init__(
        self, side: PerfSide, repo: PerfRepo, checkout: Path, work: Path, limit: int
    ) -> None:
        self.side = side
        self.repo = repo
        self.checkout = checkout.resolve()
        self.work = work
        self.limit = limit
        self.home = work / "home"
        self.home.mkdir()
        self.env = _index_env(self.home, None)

    def _run(self, *args: str) -> PerfSample:
        return _measure([*self.side.command, *args], self.env, self.work, self.limit)

    def sync(self) -> PerfSample:
        return self._run(
            *ec.PERF_START_ARGS,
            ec.PERF_ARG_REPO_PATH,
            str(self.checkout),
            ec.PERF_ARG_PROJECT_NAME,
            self.repo["name"],
        )

    def query(self, qualified_name: str) -> PerfSample:
        return self._run(
            *ec.PERF_QUERY_ARGS,
            qualified_name,
            ec.PERF_ARG_PROJECT,
            self.repo["name"],
        )

    def graph(self) -> list[str]:
        """The graph as sorted lines, by `cgr export` and not from the graph
        file, whose layout is one of the things a speedup may change."""
        out = self.work / ec.PERF_EXPORT_FILE
        self._run(*ec.PERF_EXPORT_ARGS, str(out))
        if not out.is_file():
            raise CommandFailed(ls.PERF_NO_EXPORT.format(label=self.side.label))
        export = json.loads(out.read_text(encoding=cs.ENCODING_UTF8))
        out.unlink()
        return canonical(export, self.checkout)


class _Run:
    """One repository's result as its visits fill it in."""

    def __init__(
        self,
        repo: PerfRepo,
        checkout: Path,
        sides: Sequence[PerfSide],
        limit: int,
        scratch: Path,
    ) -> None:
        self.repo = repo
        self.checkout = checkout
        self.limit = limit
        self.scratch = scratch
        self.result = PerfResult(
            name=repo["name"],
            commit=repo["commit"],
            claimed=repo["languages"],
            languages={},
            nodes=0,
            edges=0,
            query="",
            differing_lines=0,
            difference=[],
            sides={
                side.label: PerfSideResult(samples={}, graph_mib=0.0, error="")
                for side in sides
            },
        )
        # The first graph read, on disk: a large one in memory would take from
        # what the other side's index has.
        self.graph_file = scratch / "first.graph"

    def _record(self, side: PerfSide, stage: ec.PerfStage, sample: PerfSample) -> None:
        samples = self.result["sides"][side.label]["samples"]
        samples.setdefault(stage.value, []).append(sample)
        logger.info(
            ls.PERF_STAGE_DONE.format(
                name=self.repo["name"],
                label=side.label,
                stage=stage.value,
                cpu=sample["cpu_s"],
                rss=sample["rss_mib"],
            )
        )

    def _time(
        self, side: PerfSide, stage: ec.PerfStage, command: Callable[[], PerfSample]
    ) -> None:
        for _ in range(ec.PERF_SHORT_REPEATS):
            sample = command()
            self._record(side, stage, sample)
            if sample["wall_s"] > ec.PERF_SHORT_COMMAND_S:
                break

    def longest_index_s(self) -> float:
        return max(
            (
                sample["wall_s"]
                for side in self.result["sides"].values()
                for sample in side["samples"].get(ec.PerfStage.INDEX.value, [])
            ),
            default=0.0,
        )

    def _read_graph(self, visit: _Visit) -> None:
        lines = visit.graph()
        if self.graph_file.exists():
            differing = difference(read_graph(self.graph_file), lines)
            self.result["differing_lines"] = len(differing)
            self.result["difference"] = differing[: ec.PERF_DIFFERENCE_LINES]
            return
        write_graph(self.graph_file, lines)
        nodes = sum(line.startswith(cs.REFERENCE_NODE_TAG) for line in lines)
        self.result["nodes"] = nodes
        self.result["edges"] = len(lines) - nodes
        self.result["languages"] = _modules_by_language(lines)
        self.result["query"] = _most_called(lines)

    def visit(self, side: PerfSide, first: bool) -> None:
        """Index into an empty graph, sync again, ask; the first visit of a
        side also reads its graph. A side that failed is not tried again."""
        state = self.result["sides"][side.label]
        if state["error"]:
            return
        with tempfile.TemporaryDirectory(dir=self.scratch) as tmp:
            visit = _Visit(side, self.repo, self.checkout, Path(tmp), self.limit)
            try:
                self._record(side, ec.PerfStage.INDEX, visit.sync())
                state["graph_mib"] = _graph_mib(visit.home)
                self._time(side, ec.PerfStage.SYNC, visit.sync)
                if first:
                    self._read_graph(visit)
                if self.result["query"]:
                    query = self.result["query"]
                    self._time(side, ec.PerfStage.QUERY, lambda: visit.query(query))
            except CommandFailed as error:
                state["error"] = str(error)


def run_repo(
    repo: PerfRepo,
    checkout: Path,
    sides: Sequence[PerfSide],
    rounds: int,
    timeout_s: int,
) -> PerfResult:
    with tempfile.TemporaryDirectory(prefix=ec.PERF_SCRATCH_PREFIX) as scratch:
        run = _Run(repo, checkout, sides, timeout_s, Path(scratch))
        for number in range(rounds):
            # Swapped each round, so a machine that slows down as it warms up
            # does not always slow the same side.
            for side in sides if number % 2 == 0 else reversed(sides):
                logger.info(
                    ls.PERF_ROUND.format(
                        name=repo["name"],
                        round=number + 1,
                        rounds=rounds,
                        label=side.label,
                    )
                )
                run.visit(side, first=number == 0)
            if run.longest_index_s() > ec.PERF_LONG_INDEX_S:
                break
    return run.result


def problems(result: PerfResult) -> list[str]:
    """What makes this result a failure, whatever its times are."""
    name = result["name"]
    found = [
        ls.PERF_PROBLEM_ERROR.format(name=name, label=label, error=side["error"])
        for label, side in result["sides"].items()
        if side["error"]
    ]
    if result["differing_lines"]:
        found.append(
            ls.PERF_PROBLEM_GRAPH.format(name=name, count=result["differing_lines"])
        )
    unseen = [lang for lang in result["claimed"] if not result["languages"].get(lang)]
    # An install that failed may have left no graph to look in, and its error
    # says so. Two that built an empty one agree, and that is not a pass.
    if unseen and (result["nodes"] or not found):
        found.append(
            ls.PERF_PROBLEM_LANGUAGES.format(name=name, languages=", ".join(unseen))
        )
    return found


def _labels(results: Sequence[PerfResult]) -> list[str]:
    """The installs the report is about, in the order its cells have them."""
    return max((list(result["sides"]) for result in results), key=len, default=[])


def _other_installs(results: Sequence[PerfResult]) -> list[str]:
    """The results that timed other installs than the report is about."""
    labels = _labels(results)
    return [
        ls.PERF_PROBLEM_SIDES.format(
            name=result["name"],
            sides=", ".join(result["sides"]),
            expected=", ".join(labels),
        )
        for result in results
        if set(result["sides"]) != set(labels)
    ]


def _figure(
    result: PerfResult, label: str, stage: ec.PerfStage, field: str
) -> float | None:
    side = result["sides"].get(label)
    samples = side["samples"].get(stage.value, []) if side else []
    if field == "rss_mib":
        # The most: a system short of memory compresses some of a process's,
        # which can only make it read lower than it is.
        return max((sample["rss_mib"] for sample in samples), default=None)
    return min((sample["cpu_s"] for sample in samples), default=None)


def _noise(result: PerfResult) -> float:
    rounds = min(
        len(side["samples"].get(ec.PerfStage.INDEX.value, []))
        for side in result["sides"].values()
    )
    return ec.PERF_NOISE if rounds > 1 else ec.PERF_NOISE_ONE_ROUND


def _compared(
    values: Sequence[float | None], unit: str, noise: float
) -> tuple[str, float | None]:
    """A cell's text and, with a value on both sides, the ratio in it."""
    texts = [ec.PERF_NO_VALUE if v is None else f"{v:.1f}{unit}" for v in values]
    if len(values) != 2 or not values[0] or not values[1]:
        return ec.PERF_ARROW.join(texts), None
    ratio = values[1] / values[0]
    mark = ""
    if ratio > 1 + noise:
        mark = f" {ec.PERF_WORSE_MARK}"
    elif ratio < 1 - noise:
        mark = f" {ec.PERF_BETTER_MARK}"
    return f"{ec.PERF_ARROW.join(texts)} ({ratio:.2f}x){mark}", ratio


_COLUMNS = (
    (ec.PerfStage.INDEX, "cpu_s", " s"),
    (ec.PerfStage.INDEX, "rss_mib", " MiB"),
    (ec.PerfStage.SYNC, "cpu_s", " s"),
    (ec.PerfStage.QUERY, "cpu_s", " s"),
)


def _graphs(result: PerfResult) -> str:
    if len(result["sides"]) < 2 or any(s["error"] for s in result["sides"].values()):
        return ec.PERF_ONE_GRAPH
    if result["differing_lines"]:
        return ec.PERF_DIFFERENT_GRAPH.format(count=result["differing_lines"])
    return ec.PERF_SAME_GRAPH


def report(results: Sequence[PerfResult], missing: Sequence[str] = ()) -> str:
    """The results as one Markdown table, then every problem in them."""
    ordered = sorted(results, key=lambda result: result["name"])
    # By label and not by place: each result keeps the order of its own run.
    labels = _labels(ordered)
    ratios: list[list[float]] = [[] for _ in _COLUMNS]
    rows: list[str] = []
    for result in ordered:
        cells = [
            f"`{result['name']}`",
            f"{result['nodes']:,} nodes, {result['edges']:,} edges",
        ]
        for column, (stage, field, unit) in enumerate(_COLUMNS):
            values = [_figure(result, label, stage, field) for label in labels]
            text, ratio = _compared(values, unit, _noise(result))
            cells.append(text)
            if ratio is not None:
                ratios[column].append(ratio)
        rows.append(f"| {' | '.join([*cells, _graphs(result)])} |")
    overall = [
        f"{math.exp(sum(map(math.log, column)) / len(column)):.2f}x"
        if column
        else ec.PERF_NO_VALUE
        for column in ratios
    ]
    rows.append(f"| {' | '.join([ec.PERF_OVERALL, '', *overall, ''])} |")
    found = [problem for result in ordered for problem in problems(result)]
    found.extend(_other_installs(ordered))
    found.extend(ls.PERF_PROBLEM_MISSING.format(name=name) for name in missing)
    legend = (
        ec.PERF_LEGEND_COMPARED.format(sides=ec.PERF_ARROW.join(labels))
        if len(labels) == 2
        else ec.PERF_LEGEND
    )
    parts = [ec.PERF_TITLE, "", ec.PERF_HEADER, ec.PERF_RULE, *rows, "", legend]
    if found:
        parts += ["", ec.PERF_PROBLEMS_TITLE, "", *(f"- {text}" for text in found)]
    for result in ordered:
        if result["difference"]:
            title = ec.PERF_DIFFERENCE_TITLE.format(name=result["name"])
            parts += ["", title, "", "```", *result["difference"], "```"]
    return "\n".join(parts) + "\n"


def report_files(files: Sequence[Path], out: Path, expected: Sequence[str]) -> int:
    """Write the report of `files`; 1 when it holds a problem or a repository
    of `expected` left no result."""
    results: list[PerfResult] = [
        json.loads(path.read_text(encoding=cs.ENCODING_UTF8)) for path in files
    ]
    missing = sorted(set(expected) - {result["name"] for result in results})
    text = report(results, missing)
    if not results:
        text += f"\n- {ls.PERF_PROBLEM_NO_RESULTS}\n"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(text, encoding=cs.ENCODING_UTF8)
    sys.stdout.write(text)
    found = _other_installs(results) or any(problems(result) for result in results)
    return 1 if found or missing or not results else 0


def _side(text: str) -> PerfSide:
    label, separator, command = text.partition(ec.PERF_SIDE_SEPARATOR)
    if not (label and separator and command.strip()):
        raise argparse.ArgumentTypeError(ls.PERF_BAD_SIDE.format(text=text))
    return PerfSide(label=label, command=cgr_command(command))


def _positive(text: str) -> int:
    if not text.isdecimal() or int(text) == 0:
        raise argparse.ArgumentTypeError(ls.PERF_NOT_POSITIVE.format(text=text))
    return int(text)


def _run_command(args: argparse.Namespace, parser: argparse.ArgumentParser) -> int:
    sides: list[PerfSide] = args.cgr or [_side(ec.PERF_DEFAULT_CGR)]
    if len(sides) > 2 or len({side.label for side in sides}) != len(sides):
        parser.error(ls.PERF_TWO_SIDES)
    repos = load_manifest()
    unknown = sorted(set(args.names) - {repo["name"] for repo in repos})
    if unknown:
        parser.error(ls.PERF_UNKNOWN_REPOS.format(names=", ".join(unknown)))
    chosen = [
        repo
        for repo in repos
        if (repo["name"] in args.names if args.names else repo["tier"] == args.tier)
    ]
    args.out.mkdir(parents=True, exist_ok=True)
    files: list[Path] = []
    for repo in chosen:
        logger.info(ls.PERF_FETCHING.format(name=repo["name"], commit=repo["commit"]))
        checkout = fetch(
            ReferenceRepo(
                name=repo["name"],
                language=repo["languages"][0],
                repository=repo["repository"],
                commit=repo["commit"],
            ),
            args.cache,
        )
        result = run_repo(repo, checkout, sides, args.rounds, args.timeout)
        path = args.out / f"{repo['name']}{ec.PERF_RESULT_SUFFIX}"
        path.write_text(json.dumps(result, indent=2), encoding=cs.ENCODING_UTF8)
        files.append(path)
    return report_files(
        files, args.out / Path(ec.PERF_DEFAULT_REPORT).name, [r["name"] for r in chosen]
    )


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    commands = parser.add_subparsers(dest="command", required=True)
    run = commands.add_parser("run", help="time one or two cgr installs")
    run.add_argument("names", nargs="*", help="only these repositories")
    run.add_argument("--tier", choices=list(ec.PerfTier), default=ec.PerfTier.STANDARD)
    run.add_argument(
        "--cgr",
        type=_side,
        action="append",
        metavar="LABEL=COMMAND",
        help="an install to time; give it twice to compare two",
    )
    run.add_argument("--rounds", type=_positive, default=ec.PERF_DEFAULT_ROUNDS)
    run.add_argument(
        "--timeout",
        type=_positive,
        default=ec.PERF_TIMEOUT_S,
        help="seconds per command",
    )
    run.add_argument("--cache", type=Path, default=_DEFAULT_CACHE)
    run.add_argument("--out", type=Path, default=Path(ec.PERF_DEFAULT_OUT))
    merge = commands.add_parser("report", help="one table of several result files")
    merge.add_argument("files", nargs="*", type=Path)
    merge.add_argument("--expect", nargs="*", default=[], metavar="NAME")
    merge.add_argument("--out", type=Path, default=Path(ec.PERF_DEFAULT_REPORT))
    args = parser.parse_args(argv)
    if args.command == "report":
        return report_files(args.files, args.out, args.expect)
    return _run_command(args, parser)


if __name__ == "__main__":
    sys.exit(main())
