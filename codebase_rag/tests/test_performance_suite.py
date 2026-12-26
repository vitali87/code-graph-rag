"""The performance suite times two cgr installs on large pinned repositories.

`cgr` here is a stand-in script, so these tests hold what the suite does with
an install's answers: what it times, when it calls two graphs the same, and
what makes a run fail. The numbers themselves come from the CI workflow.
"""

from __future__ import annotations

import json
import os
import re
import sys
from pathlib import Path

import pytest
import yaml

from codebase_rag import constants as cs
from evals import constants as ec
from evals import performance as perf
from evals.types_defs import PerfRepo, PerfResult, PerfSample, PerfSide

ROOT = Path(__file__).parents[2]
WORKFLOW = ROOT / ".github" / "workflows" / "performance.yml"
needs_wait4 = pytest.mark.skipif(
    sys.platform == "win32", reason="the suite reads a child's usage with os.wait4"
)

REPO = PerfRepo(
    name="demo",
    repository="example/demo",
    tag="v1",
    commit="0" * 40,
    languages=["python"],
    tier=ec.PerfTier.STANDARD,
)

FAKE = """#!{python}
import json, os, pathlib, sys, time
args = sys.argv[1:]
with open({calls!r} + ".parents", "a") as log:
    log.write(str(os.getppid()) + "\\n")
with open({calls!r}, "a") as log:
    log.write(json.dumps([{label!r}, *args]) + "\\n")
if {fails!r} in args:
    sys.exit("broken on purpose")
if {hangs!r} in args:
    time.sleep(60)
if "export" in args and {export!r}:
    pathlib.Path(args[args.index("-o") + 1]).write_text({export!r})
"""


def _export(root: Path, *functions: str, calls: int = 1) -> str:
    nodes = [
        {
            "node_id": 1,
            "labels": ["Module"],
            "properties": {
                "qualified_name": "demo.app",
                "path": "app.py",
                "absolute_path": f"{root}/app.py",
            },
        }
    ] + [
        {
            "node_id": i,
            "labels": ["Function"],
            "properties": {"qualified_name": f"demo.app.{name}", "name": name},
        }
        for i, name in enumerate(functions, start=2)
    ]
    edges = [
        {
            "from_id": 1,
            "to_id": len(functions) + 1,
            "type": "CALLS",
            "properties": {"line": line},
        }
        for line in range(calls)
    ]
    return json.dumps({"nodes": nodes, "relationships": edges})


class _Bench:
    def __init__(self, tmp_path: Path) -> None:
        self.tmp = tmp_path
        self.checkout = tmp_path / "demo"
        self.checkout.mkdir()
        self.calls_path = tmp_path / "calls.jsonl"

    def cgr(
        self,
        label: str,
        export: str | None = None,
        fails: str = "-",
        hangs: str = "-",
    ) -> PerfSide:
        script = self.tmp / f"cgr-{label}"
        script.write_text(
            FAKE.format(
                python=sys.executable,
                calls=str(self.calls_path),
                label=label,
                fails=fails,
                hangs=hangs,
                export=_export(self.checkout, "core", "main")
                if export is None
                else export,
            ),
            encoding=cs.ENCODING_UTF8,
        )
        script.chmod(0o755)
        return PerfSide(label=label, command=[str(script)])

    def run(self, *sides: PerfSide, rounds: int = 1, timeout_s: int = 30) -> PerfResult:
        return perf.run_repo(REPO, self.checkout, sides, rounds, timeout_s)

    def calls(self) -> list[list[str]]:
        text = self.calls_path.read_text(encoding=cs.ENCODING_UTF8)
        return [json.loads(line) for line in text.splitlines()]

    def parents(self) -> set[int]:
        """The processes that started the installs."""
        path = self.calls_path.with_name(f"{self.calls_path.name}.parents")
        return {int(pid) for pid in path.read_text(cs.ENCODING_UTF8).split()}


@pytest.fixture
def bench(tmp_path: Path) -> _Bench:
    return _Bench(tmp_path)


# ------------------------------------------------------------------ manifest


def test_the_repositories_cover_every_language_cgr_indexes() -> None:
    # In the tier performance pull requests run: a language only the weekly
    # tier holds would let its slowdown through.
    standard = [r for r in perf.load_manifest() if r["tier"] == ec.PerfTier.STANDARD]
    assert perf.uncovered_languages(standard) == []


def test_a_language_with_no_repository_is_named() -> None:
    without = [r for r in perf.load_manifest() if "nix" not in r["languages"]]
    assert perf.uncovered_languages(without) == ["nix"]


def test_every_repository_is_pinned_to_one_commit() -> None:
    repos = perf.load_manifest()
    assert len({r["name"] for r in repos}) == len(repos) > 20
    for repo in repos:
        assert re.fullmatch(r"[0-9a-f]{40}", repo["commit"]), repo["name"]
        assert repo["tier"] in set(ec.PerfTier), repo["name"]
    assert {"linux", "kubernetes", "django"} <= {r["name"] for r in repos}
    assert sum(r["repository"].startswith("apache/") for r in repos) >= 3


# -------------------------------------------------------------------- running


@needs_wait4
def test_each_side_is_timed_on_a_full_index_a_repeat_sync_and_a_query(
    bench: _Bench,
) -> None:
    result = bench.run(bench.cgr("base"), bench.cgr("head"))

    for side in ("base", "head"):
        assert set(result["sides"][side]["samples"]) == set(ec.PerfStage)
        (sample,) = result["sides"][side]["samples"][ec.PerfStage.INDEX]
        assert sample["cpu_s"] > 0
        assert sample["wall_s"] > 0
        assert sample["rss_mib"] > 1
    # The most called function, the worst case for the walk to its tests.
    assert result["query"] == "demo.app.main"
    assert result["languages"] == {"python": 1}
    assert (result["nodes"], result["edges"]) == (3, 1)
    assert perf.problems(result) == []


@needs_wait4
def test_later_rounds_swap_which_side_goes_first(bench: _Bench) -> None:
    bench.run(bench.cgr("base"), bench.cgr("head"), rounds=2)

    order = [call[0] for call in bench.calls() if "start" in call]
    # What a visit starts: the index, then the repeats of the sync.
    visit = 1 + ec.PERF_SHORT_REPEATS
    assert order[::visit] == ["base", "head", "head", "base"]
    assert len(order) == 4 * visit


@needs_wait4
def test_a_short_command_is_timed_several_times_a_round(
    bench: _Bench, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Two timings of a one-second command differ by more than the 10% the
    # report marks, so the least of two called an unchanged query slower.
    monkeypatch.setattr(ec, "PERF_SHORT_COMMAND_S", 60)
    result = bench.run(bench.cgr("base"), bench.cgr("head"), rounds=2)
    for side in result["sides"].values():
        assert len(side["samples"][ec.PerfStage.INDEX]) == 2
        for stage in (ec.PerfStage.SYNC, ec.PerfStage.QUERY):
            assert len(side["samples"][stage]) == 2 * ec.PERF_SHORT_REPEATS


@needs_wait4
def test_a_command_that_is_not_short_is_timed_once_a_round(
    bench: _Bench, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(ec, "PERF_SHORT_COMMAND_S", 0)
    result = bench.run(bench.cgr("base"), bench.cgr("head"), rounds=2)
    for side in result["sides"].values():
        for stage in (ec.PerfStage.SYNC, ec.PerfStage.QUERY):
            assert len(side["samples"][stage]) == 2


@needs_wait4
def test_a_long_index_is_not_repeated(
    bench: _Bench, monkeypatch: pytest.MonkeyPatch
) -> None:
    # A second round of a 20-minute index costs an hour and moves the figure
    # by less than the noise a short one has.
    monkeypatch.setattr(ec, "PERF_LONG_INDEX_S", 0)
    result = bench.run(bench.cgr("base"), bench.cgr("head"), rounds=3)
    for side in result["sides"].values():
        assert len(side["samples"][ec.PerfStage.INDEX]) == 1


@needs_wait4
def test_two_installs_that_build_different_graphs_fail(bench: _Bench) -> None:
    other = bench.cgr("head", _export(bench.checkout, "core", "renamed"))
    result = bench.run(bench.cgr("base"), other)

    assert result["differing_lines"] == 4
    assert any("renamed" in line for line in result["difference"])
    (problem,) = perf.problems(result)
    assert "demo" in problem
    assert "4" in problem


@needs_wait4
def test_an_edge_recorded_twice_is_a_difference(bench: _Bench) -> None:
    export = _export(bench.checkout, "core", "main", calls=1)
    twice = json.loads(export)
    twice["relationships"] *= 2
    result = bench.run(bench.cgr("base", export), bench.cgr("head", json.dumps(twice)))
    assert result["differing_lines"] == 1


@needs_wait4
@pytest.mark.parametrize("command", ["start", "export", "tests-reaching"])
def test_an_install_that_fails_is_reported_and_the_other_still_runs(
    bench: _Bench, command: str
) -> None:
    result = bench.run(bench.cgr("base", fails=command), bench.cgr("head"))

    assert "broken on purpose" in result["sides"]["base"]["error"]
    assert result["sides"]["head"]["error"] == ""
    assert result["sides"]["head"]["samples"][ec.PerfStage.INDEX]
    assert any("base" in problem for problem in perf.problems(result))


@needs_wait4
def test_an_install_that_exports_nothing_is_reported(bench: _Bench) -> None:
    # Exit status 0 and no file: not an empty graph, and not equal to one.
    result = bench.run(bench.cgr("base", export=""), bench.cgr("head"))
    assert "export" in result["sides"]["base"]["error"]
    assert perf.problems(result)


@needs_wait4
def test_an_index_that_never_ends_is_stopped_at_the_limit(bench: _Bench) -> None:
    result = bench.run(bench.cgr("base", hangs="start"), timeout_s=1)
    assert "1 s" in result["sides"]["base"]["error"]
    assert perf.problems(result)


@needs_wait4
def test_a_language_the_run_indexed_nothing_of_fails(bench: _Bench) -> None:
    # A missing grammar gives a language's files no nodes, which would read as
    # a very fast index.
    repo = PerfRepo(**{**REPO, "languages": ["python", "ruby"]})
    result = perf.run_repo(repo, bench.checkout, [bench.cgr("base")], 1, 30)
    (problem,) = perf.problems(result)
    assert "ruby" in problem
    assert "python" not in problem


@needs_wait4
def test_two_empty_graphs_are_not_a_pass(bench: _Bench) -> None:
    # Two installs that index nothing agree on every line, and are fast.
    empty = json.dumps({"nodes": [], "relationships": []})
    result = bench.run(bench.cgr("base", empty), bench.cgr("head", empty))
    assert result["differing_lines"] == 0
    (problem,) = perf.problems(result)
    assert "python" in problem


@needs_wait4
def test_languages_are_not_blamed_for_an_install_that_failed(bench: _Bench) -> None:
    result = bench.run(bench.cgr("base", fails="start"))
    (problem,) = perf.problems(result)
    assert "broken on purpose" in problem


@needs_wait4
def test_memory_is_the_commands_and_not_the_suites(bench: _Bench) -> None:
    # On Linux a child's peak starts from that of the process that forked it,
    # and the suite holds whole graphs, so it must not be that process.
    held = bytearray(b"x") * (300 * 1024 * 1024)
    result = bench.run(bench.cgr("base"))
    assert len(held) > 0
    (sample,) = result["sides"]["base"]["samples"][ec.PerfStage.INDEX]
    assert sample["rss_mib"] < 150
    assert os.getpid() not in bench.parents()


@needs_wait4
def test_an_install_that_is_not_there_is_reported(bench: _Bench) -> None:
    gone = PerfSide(label="base", command=[str(bench.tmp / "no-such-cgr")])
    result = bench.run(gone, bench.cgr("head"))
    assert "no-such-cgr" in result["sides"]["base"]["error"]
    assert result["sides"]["head"]["error"] == ""


@pytest.mark.parametrize("option", ["--rounds", "--timeout"])
@pytest.mark.parametrize("value", ["0", "-1", "two"])
def test_a_run_that_would_measure_nothing_is_refused(
    option: str, value: str, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    with pytest.raises(SystemExit) as refused:
        perf.main(["run", "no-such-repo", option, value, "--out", str(tmp_path)])
    assert refused.value.code == 2
    assert option in capsys.readouterr().err


# ------------------------------------------------------------------ reporting


def _result(name: str, base: list[float], head: list[float]) -> PerfResult:
    def samples(cpu: list[float]) -> dict[str, list[PerfSample]]:
        return {
            stage: [PerfSample(cpu_s=s, wall_s=s, rss_mib=100.0) for s in cpu]
            for stage in ec.PerfStage
        }

    return PerfResult(
        name=name,
        commit="0" * 40,
        claimed=["python"],
        languages={"python": 1},
        nodes=10,
        edges=20,
        query="demo.main",
        differing_lines=0,
        difference=[],
        sides={
            label: {"samples": samples(cpu), "graph_mib": 1.0, "error": ""}
            for label, cpu in (("base", base), ("head", head))
        },
    )


def test_the_report_compares_the_least_cpu_time_of_each_side() -> None:
    report = perf.report([_result("demo", base=[10.0, 14.0], head=[9.0, 5.0])])
    row = next(line for line in report.splitlines() if "`demo`" in line)
    assert f"10.0 s{ec.PERF_ARROW}5.0 s (0.50x)" in row
    assert "14.0" not in row
    assert "9.0" not in row


def test_the_overall_ratio_is_not_carried_by_one_repository() -> None:
    # A geometric mean: twice as fast on one and twice as slow on another is
    # no progress, whichever of them is the larger.
    report = perf.report(
        [_result("big", [100.0], [50.0]), _result("small", [1.0], [2.0])]
    )
    overall = next(line for line in report.splitlines() if ec.PERF_OVERALL in line)
    assert "1.00x" in overall


def _swapped(result: PerfResult) -> PerfResult:
    sides = dict(reversed(result["sides"].items()))
    return PerfResult(**{**result, "sides": sides})


def test_a_result_that_lists_its_sides_the_other_way_round_reads_the_same() -> None:
    # Two runs can name the installs in either order, and each result keeps its.
    one, two = _result("one", [10.0], [5.0]), _result("two", [10.0], [5.0])
    assert perf.report([one, _swapped(two)]) == perf.report([one, two])


def test_a_result_of_other_installs_fails(tmp_path: Path) -> None:
    other = _result("other", [10.0], [5.0])
    other["sides"]["fork"] = other["sides"].pop("head")
    files = []
    for result in (_result("demo", [10.0], [5.0]), other):
        files.append(tmp_path / f"{result['name']}.json")
        files[-1].write_text(json.dumps(result), cs.ENCODING_UTF8)
    out = tmp_path / "report.md"

    assert perf.report_files(files[:1], out, expected=[]) == 0
    assert perf.report_files(files, out, expected=[]) == 1
    (problem,) = (r for r in out.read_text().splitlines() if r.startswith("- "))
    assert "`other`" in problem
    assert "fork" in problem


def test_a_slower_repository_is_pointed_out_and_noise_is_not() -> None:
    slower = perf.report([_result("demo", [10.0], [12.0])])
    noise = perf.report([_result("demo", [10.0], [10.5])])
    assert ec.PERF_WORSE_MARK in slower
    rows = [line for line in noise.splitlines() if line.startswith("|")]
    assert not any(ec.PERF_WORSE_MARK in row for row in rows)


@pytest.mark.parametrize(
    ("rounds", "head", "mark"),
    [
        (2, 11.2, ec.PERF_WORSE_MARK),
        (2, 8.8, ec.PERF_BETTER_MARK),
        (1, 11.2, None),
        (1, 8.8, None),
        (1, 12.0, ec.PERF_WORSE_MARK),
        (1, 8.0, ec.PERF_BETTER_MARK),
    ],
)
def test_one_round_must_differ_by_more_to_be_marked(
    rounds: int, head: float, mark: str | None
) -> None:
    # One round has one order, and going second alone has cost 9 to 12%.
    report = perf.report([_result("demo", [10.0] * rounds, [head] * rounds)])
    row = next(line for line in report.splitlines() if "`demo`" in line)
    marks = {m for m in (ec.PERF_WORSE_MARK, ec.PERF_BETTER_MARK) if m in row}
    assert marks == ({mark} if mark else set())


def test_memory_is_compared_by_its_highest_round() -> None:
    # A machine short of memory compresses some of a process's, which reads
    # lower than what it needs: one version of the code peaked at 711 MiB in
    # one round and 468 in the next.
    result = _result("demo", [10.0, 10.0], [10.0, 10.0])
    for label, peaks in (("base", (711.0, 468.0)), ("head", (680.0, 651.0))):
        for sample, peak in zip(
            result["sides"][label]["samples"][ec.PerfStage.INDEX], peaks, strict=True
        ):
            sample["rss_mib"] = peak

    row = next(r for r in perf.report([result]).splitlines() if "`demo`" in r)

    assert f"711.0 MiB{ec.PERF_ARROW}680.0 MiB" in row
    assert ec.PERF_WORSE_MARK not in row


def test_the_legend_names_the_two_sides_in_the_order_the_cells_have() -> None:
    legend = perf.report([_result("demo", [10.0], [12.0])]).splitlines()[-1]
    assert legend.index("base") < legend.index("head")
    assert "{" not in legend


def test_a_report_over_no_results_fails(tmp_path: Path) -> None:
    # Every job failing to upload would otherwise read as nothing wrong.
    assert perf.report_files([], tmp_path / "report.md", expected=[]) == 1


def test_a_repository_whose_job_left_no_result_fails(tmp_path: Path) -> None:
    done = tmp_path / "demo.json"
    done.write_text(json.dumps(_result("demo", [1.0], [1.0])), cs.ENCODING_UTF8)
    out = tmp_path / "report.md"
    assert perf.report_files([done], out, expected=["demo"]) == 0
    assert perf.report_files([done], out, expected=["demo", "linux"]) == 1
    assert "linux" in out.read_text(encoding=cs.ENCODING_UTF8)


# ------------------------------------------------------------------- workflow


def _job(name: str) -> dict:
    return yaml.safe_load(WORKFLOW.read_text(encoding=cs.ENCODING_UTF8))["jobs"][name]


def test_the_workflow_runs_on_performance_pull_requests_only() -> None:
    condition = _job("repositories")["if"]
    assert "startsWith(github.event.pull_request.title, 'perf')" in condition
    assert "'performance'" in condition


def test_the_workflow_installs_every_grammar_on_both_sides() -> None:
    installs = [
        step["run"]
        for step in _job("measure")["steps"]
        if "uv sync" in step.get("run", "")
    ]
    assert len(installs) == 1
    assert cs.REFERENCE_EXTRA_FLAGS in installs[0]
    assert "for side in base head; do" in installs[0]
