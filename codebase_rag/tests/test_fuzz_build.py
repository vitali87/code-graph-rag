"""Contracts of the ClusterFuzzLite build and the workflows that run it."""

import json
import os
import re
import shutil
import stat
import subprocess
import sys
import tarfile
import tomllib
from collections.abc import Callable
from pathlib import Path
from typing import Any, NotRequired, TypedDict

import pytest
import yaml

from codebase_rag import constants as cs
from codebase_rag.tests.time_bounds import STEP_TIMEOUT_S

ROOT = Path(__file__).resolve().parents[2]
FUZZ_DIR = ROOT / "fuzz"
CFLITE_DIR = ROOT / ".clusterfuzzlite"
WORKFLOWS = ROOT / ".github" / "workflows"
HARNESSES = sorted(FUZZ_DIR.glob("fuzz_*.py"))
CFLITE_WORKFLOWS = sorted(WORKFLOWS.glob("cflite_*.yml"))
CFLITE_ACTION = re.compile(r"^google/clusterfuzzlite/actions/(\w+)@(\S+)$")
FULL_SHA = re.compile(r"[0-9a-f]{40}")
UPLOAD_SARIF = re.compile(r"^github/codeql-action/upload-sarif@[0-9a-f]{40}$")
SARIF_FILE = "cifuzz-sarif/results.sarif"
MAX_DICTIONARY_WORD = 64
C_SPACE = b" \t\n\v\f\r"
HEX_DIGITS = b"0123456789abcdefABCDEF"
PR_JOB_MINUTES = 45
PR_BUILD_SECONDS = 1500
FUZZ_LANGUAGES = {"python", "rust"}
MATRIX_LANGUAGE = "${{ matrix.language }}"
PER_TARGET_RUNS = [("cflite_batch.yml", "batch"), ("cflite_cron.yml", "prune")]

COVERAGE_STUB = """###### Coverage stub
import atexit
import coverage
cov = coverage.coverage(data_file='.coverage', cover_pylib=True)
cov.start()
def exit_handler():
    cov.stop()
    cov.save()
atexit.register(exit_handler)
####### End of coverage stub
"""

_STUBS = {
    "python3": """#!/bin/bash
echo "python3 $*" >> "$STUB_LOG"
if [ "$1" = -c ]; then
  case "$2" in *SupportedLanguage*) echo tree_sitter_python ;; esac
fi
""",
    "uv": """#!/bin/bash
echo "uv $*" >> "$STUB_LOG"
if [ "$1" = export ]; then
  [ -n "${UV_EXPORT_FAILS:-}" ] && exit 1
  while [ $# -gt 0 ]; do
    [ "$1" = --output-file ] && echo "locked==1.0" > "$2"
    shift
  done
fi
exit 0
""",
    "compile_python_fuzzer": """#!/bin/bash
echo "compile_python_fuzzer $*" >> "$STUB_LOG"
target="$OUT/$(basename -s .py "$1")"
printf '#!/bin/bash\\necho "run $(basename "$0") $*" >> "$STUB_LOG"\\n[ "$(basename "$0")" != "${STUB_FAIL_TARGET:-}" ]\\n' > "$target"
chmod +x "$target"
""",
    "zip": """#!/bin/bash
echo "zip $*" >> "$STUB_LOG"
touch "$2"
""",
}


def _dictionary_word(line: bytes) -> bytes:
    left, right = 0, len(line) - 1
    while left < right and line[left] in C_SPACE:
        left += 1
    while right > left and line[right] in C_SPACE:
        right -= 1
    if right - left < 2 or line[right] != ord('"'):
        raise ValueError(f"not a quoted entry: {line!r}")
    right -= 1
    while left < right and line[left] != ord('"'):
        left += 1
    if left >= right:
        raise ValueError(f"no opening quote: {line!r}")
    word = bytearray()
    pos = left + 1
    while pos <= right:
        byte = line[pos]
        if not 0x20 <= byte <= 0x7E and byte not in C_SPACE:
            raise ValueError(f"unprintable byte {byte:#x}: {line!r}")
        if byte != ord("\\"):
            word.append(byte)
            pos += 1
        elif pos + 1 <= right and line[pos + 1] in b'\\"':
            word.append(line[pos + 1])
            pos += 2
        elif (
            pos + 3 <= right
            and line[pos + 1] == ord("x")
            and line[pos + 2] in HEX_DIGITS
            and line[pos + 3] in HEX_DIGITS
        ):
            word.append(int(line[pos + 2 : pos + 4], 16))
            pos += 4
        else:
            raise ValueError(f"invalid escape: {line!r}")
    return bytes(word)


def read_dictionary(text: bytes) -> list[bytes]:
    if not text:
        raise ValueError("an empty dictionary")
    words = []
    for line in text.split(b"\n"):
        stripped = line.lstrip(C_SPACE)
        if not stripped or stripped.startswith(b"#"):
            continue
        words.append(_dictionary_word(line))
    return words


def _workflow(name: str) -> dict[str, Any]:
    return yaml.safe_load((WORKFLOWS / name).read_text(encoding="utf-8"))


def _triggers(workflow: dict[str, Any]) -> dict[str, Any]:
    return workflow.get("on") or workflow[True]


def _steps(workflow: dict[str, Any], action: str) -> list[tuple[str, dict[str, Any]]]:
    return [
        (job_name, step.get("with", {}))
        for job_name, job in workflow["jobs"].items()
        for step in job.get("steps", [])
        if (m := CFLITE_ACTION.match(step.get("uses", ""))) and m.group(1) == action
    ]


def _languages(job: dict[str, Any], value: str | None) -> list[str]:
    if value == MATRIX_LANGUAGE:
        return list(job["strategy"]["matrix"]["language"])
    return [] if value is None else [value]


def _runs(workflow: dict[str, Any], mode: str, language: str) -> list[str]:
    return [
        job_name
        for job_name, inputs in _steps(workflow, "run_fuzzers")
        if inputs["mode"] == mode
        and language in _languages(workflow["jobs"][job_name], inputs.get("language"))
    ]


def _run_job(name: str, mode: str) -> tuple[dict[str, Any], dict[str, Any]]:
    workflow = _workflow(name)
    [job_name] = _runs(workflow, mode, "python")
    [inputs] = [i for j, i in _steps(workflow, "run_fuzzers") if j == job_name]
    return workflow["jobs"][job_name], inputs


def _run_build(
    tmp_path: Path, **env: str
) -> tuple[subprocess.CompletedProcess[str], Path, list[str]]:
    if sys.platform == "win32" or shutil.which("bash") is None:
        pytest.skip("build.sh runs only in the Linux build image")
    stubs = tmp_path / "bin"
    stubs.mkdir(parents=True, exist_ok=True)
    for name, body in _STUBS.items():
        path = stubs / name
        path.write_text(body, encoding="utf-8")
        path.chmod(path.stat().st_mode | stat.S_IXUSR)
    src, out, log = tmp_path / "src", tmp_path / "out", tmp_path / "log"
    src.mkdir(parents=True, exist_ok=True)
    out.mkdir(parents=True, exist_ok=True)
    log.write_text("", encoding="utf-8")
    link = src / "code-graph-rag"
    if not link.exists():
        link.symlink_to(ROOT)
    result = subprocess.run(
        ["bash", "-eu", str(CFLITE_DIR / "build.sh")],
        cwd=ROOT,
        env={
            "PATH": f"{stubs}{os.pathsep}{os.environ['PATH']}",
            "SRC": str(src),
            "OUT": str(out),
            "STUB_LOG": str(log),
            "SANITIZER": "address",
            "FUZZING_LANGUAGE": "python",
            "HOME": str(tmp_path),
            **env,
        },
        capture_output=True,
        text=True,
        encoding=cs.ENCODING_UTF8,
        timeout=120,
        check=False,
    )
    return result, out, log.read_text(encoding="utf-8").splitlines()


def test_harnesses_compile_under_coverage_stub_and_have_valid_dictionaries() -> None:
    targets = {h.stem for h in HARNESSES}
    assert {d.stem for d in FUZZ_DIR.glob("*.dict")} <= targets
    for harness in HARNESSES:
        compile(
            COVERAGE_STUB + harness.read_text(encoding="utf-8"),
            f"<{harness.stem}>",
            "exec",
        )
        dictionary = FUZZ_DIR / f"{harness.stem}.dict"
        assert dictionary.is_file(), f"{harness.name} has no {dictionary.name}"
        words = read_dictionary(dictionary.read_bytes())
        assert words
        assert all(len(w) <= MAX_DICTIONARY_WORD for w in words)
        assert len(words) == len(set(words)), f"duplicate word in {dictionary.name}"


def test_clusterfuzzlite_image_pins_tools_with_hashes() -> None:
    reqs = re.sub(
        r"[ \t]*\\\n\s*",
        " ",
        (CFLITE_DIR / "requirements.txt").read_text(encoding="utf-8"),
    )
    for package in ("atheris", "coverage", "pyinstaller"):
        assert re.search(
            rf"(?m)^{re.escape(package)}==([0-9][0-9A-Za-z.]*)((?: --hash=sha256:[0-9a-f]{{64}})+)\s*$",
            reqs,
        ), package
    image = "\n".join(
        line
        for line in (CFLITE_DIR / "Dockerfile").read_text(encoding="utf-8").splitlines()
        if not line.lstrip().startswith("#")
    )
    assert "COPY .clusterfuzzlite/requirements.txt /tmp/fuzz-requirements.txt" in image
    assert "--require-hashes -r /tmp/fuzz-requirements.txt" in image


def test_build_sh_installs_locked_deps_ships_dicts_and_fails_on_errors(
    tmp_path: Path,
) -> None:
    result, out, log = _run_build(tmp_path / "ok")
    assert result.returncode == 0, result.stderr
    exports = [line for line in log if line.startswith("uv export")]
    assert len(exports) == 1
    assert "--frozen" in exports[0].split()
    installs = [line for line in log if line.startswith("uv pip install")]
    assert len(installs) == 2
    locked, project = (line.split() for line in installs)
    assert "-r" in locked
    assert "--no-deps" not in locked
    assert project[-1] == "."
    assert "--no-deps" in project
    assert not [line for line in log if " -m pip install" in line]
    for harness in HARNESSES:
        shipped = out / f"{harness.stem}.dict"
        assert shipped.read_bytes() == (FUZZ_DIR / f"{harness.stem}.dict").read_bytes()
        runs = [line for line in log if line.startswith(f"run {harness.stem} ")]
        assert len(runs) == 1
        assert f"-dict={shipped}" in runs[0].split()
        assert (out / f"{harness.stem}_seed_corpus.zip").exists()

    res_exp, out_exp, log_exp = _run_build(tmp_path / "exp_fail", UV_EXPORT_FAILS="1")
    assert res_exp.returncode != 0
    assert not list(out_exp.iterdir())
    assert not [line for line in log_exp if line.startswith("uv pip install")]

    res_fail, _, _ = _run_build(
        tmp_path / "target_fail", STUB_FAIL_TARGET="fuzz_parse_source"
    )
    assert res_fail.returncode != 0
    assert "fuzz_parse_source failed to run" in res_fail.stderr


def test_clusterfuzzlite_workflows_pins_timeouts_languages_budgets_and_sarif() -> None:
    refs: set[str] = set()
    for wf_path in CFLITE_WORKFLOWS:
        wf = _workflow(wf_path.name)
        jobs = wf["jobs"]
        built = {
            job: inputs.get("language") for job, inputs in _steps(wf, "build_fuzzers")
        }
        for job_name, job in jobs.items():
            assert isinstance(job.get("timeout-minutes"), int), (wf_path.name, job_name)
            steps = job.get("steps", [])
            for idx, step in enumerate(steps):
                if m := CFLITE_ACTION.match(step.get("uses", "")):
                    refs.add(m.group(2))
                    if (
                        m.group(1) == "run_fuzzers"
                        and str(step.get("with", {}).get("output-sarif")).lower()
                        == "true"
                    ):
                        assert (
                            job.get("permissions", {}).get("security-events") == "write"
                        )
                        assert any(
                            UPLOAD_SARIF.match(later.get("uses", ""))
                            and later.get("with", {}).get("sarif_file") == SARIF_FILE
                            and "always()" in str(later.get("if", ""))
                            and f"hashFiles('{SARIF_FILE}')" in str(later.get("if", ""))
                            for later in steps[idx + 1 :]
                        ), (wf_path.name, job_name)
        for job_name, inputs in _steps(wf, "run_fuzzers"):
            assert inputs.get("language") == built[job_name], (wf_path.name, job_name)
            langs = _languages(jobs[job_name], inputs.get("language"))
            assert langs
            assert set(langs) <= FUZZ_LANGUAGES

    assert len(refs) == 1, refs
    assert FULL_SHA.fullmatch(next(iter(refs))), refs

    for name, mode in [
        ("cflite_pr.yml", "code-change"),
        ("cflite_batch.yml", "batch"),
        ("cflite_cron.yml", "prune"),
    ]:
        wf = _workflow(name)
        assert _runs(wf, mode, "python"), name
        assert _runs(wf, mode, "rust"), name

    # Main build & coverage are Python-only; main build uploads on push to main.
    build_wf = _workflow("cflite_build.yml")
    assert _triggers(build_wf)["push"]["branches"] == ["main"]
    uploads = [
        (j, i)
        for j, i in _steps(build_wf, "build_fuzzers")
        if str(i.get("upload-build")).lower() == "true"
    ]
    assert uploads
    assert all(
        _languages(build_wf["jobs"][j], i.get("language")) == ["python"]
        for j, i in uploads
    )

    # PR job bounds.
    pr_wf = _workflow("cflite_pr.yml")
    [(pr_job_name, pr_in)] = _steps(pr_wf, "run_fuzzers")
    pr_job = pr_wf["jobs"][pr_job_name]
    assert pr_in["mode"] == "code-change"
    assert pr_job["timeout-minutes"] <= PR_JOB_MINUTES
    assert (
        int(pr_in["fuzz-seconds"]) + PR_BUILD_SECONDS <= pr_job["timeout-minutes"] * 60
    )
    assert str(pr_in.get("parallel-fuzzing")).lower() == "true"
    assert str(pr_in.get("output-sarif")).lower() == "true"

    # Batch & cron per-target matrices + coverage depends on prune.
    batch_wf = _workflow("cflite_batch.yml")
    batch_job, batch_in = _run_job("cflite_batch.yml", "batch")
    assert sorted(batch_job["strategy"]["matrix"]["target"]) == [
        h.stem for h in HARNESSES
    ]
    assert str(batch_in.get("parallel-fuzzing")).lower() == "true"
    assert str(batch_in.get("output-sarif")).lower() == "true"
    raw_sec = batch_in["fuzz-seconds"]
    seconds = (
        raw_sec
        if isinstance(raw_sec, int)
        else int(
            re.fullmatch(
                r"\$\{\{\s*inputs\.fuzz-seconds\s*\|\|\s*(\d+)\s*\}\}", raw_sec
            ).group(1)  # type: ignore[union-attr]
        )
    )
    assert (
        int(
            _triggers(batch_wf)["workflow_dispatch"]["inputs"]["fuzz-seconds"][
                "default"
            ]
        )
        == seconds
        >= 3600
    )
    assert seconds + PR_BUILD_SECONDS <= batch_job["timeout-minutes"] * 60

    cron_wf = _workflow("cflite_cron.yml")
    assert {i["mode"] for _, i in _steps(cron_wf, "run_fuzzers")} == {
        "prune",
        "coverage",
    }
    assert _runs(cron_wf, "coverage", "python")
    assert not _runs(cron_wf, "coverage", "rust")
    prune_job, prune_in = _run_job("cflite_cron.yml", "prune")
    assert sorted(prune_job["strategy"]["matrix"]["target"]) == [
        h.stem for h in HARNESSES
    ]
    assert (
        int(prune_in["fuzz-seconds"]) + PR_BUILD_SECONDS
        <= prune_job["timeout-minutes"] * 60
    )
    [prune_name] = _runs(cron_wf, "prune", "python")
    [cov_name] = _runs(cron_wf, "coverage", "python")
    cov_job = cron_wf["jobs"][cov_name]
    assert cov_job["needs"] in (prune_name, [prune_name])
    assert "!cancelled()" in cov_job["if"]
    assert {"schedule", "workflow_dispatch"} <= set(_triggers(cron_wf))


def test_per_target_selection_script_filters_and_fails_on_missing_target(
    tmp_path: Path,
) -> None:
    if sys.platform == "win32" or shutil.which("bash") is None:
        pytest.skip("the step runs on an ubuntu runner")
    for wf_name, mode in PER_TARGET_RUNS:
        steps = _run_job(wf_name, mode)[0]["steps"]
        b_idx = next(
            i for i, s in enumerate(steps) if "build_fuzzers" in s.get("uses", "")
        )
        r_idx = next(
            i for i, s in enumerate(steps) if "run_fuzzers" in s.get("uses", "")
        )
        [select] = [s for s in steps[b_idx + 1 : r_idx] if "run" in s]
        assert select["env"]["TARGET"] == "${{ matrix.target }}"

        for target, expect_ok in [
            ("fuzz_parse_source", True),
            ("fuzz_renamed_away", False),
        ]:
            work = tmp_path / f"{mode}_{target}"
            build_out = work / "build-out"
            build_out.mkdir(parents=True)
            stems = [h.stem for h in HARNESSES] + ["fuzz_parse_source_more"]
            for stem in stems:
                w = build_out / stem
                w.write_text("#!/bin/sh\n# LLVMFuzzerTestOneInput\n", encoding="utf-8")
                w.chmod(0o755)
                (build_out / f"{stem}.pkg").write_bytes(b"\x7fELF")
                for extra in (".dict", ".pkg.deps.zip", "_seed_corpus.zip"):
                    (build_out / f"{stem}{extra}").write_bytes(b"")
            (build_out / "llvm-symbolizer").write_bytes(b"")
            before = {p.name for p in build_out.iterdir()}

            stubs = work / "bin"
            stubs.mkdir()
            sudo = stubs / "sudo"
            sudo.write_text('#!/bin/sh\nexec "$@"\n', encoding="utf-8")
            sudo.chmod(0o755)
            script = work / "select.sh"
            script.write_text(select["run"], encoding="utf-8")
            res = subprocess.run(
                ["bash", "--noprofile", "--norc", "-eo", "pipefail", str(script)],
                cwd=work,
                env={
                    "PATH": f"{stubs}{os.pathsep}{os.environ['PATH']}",
                    "TARGET": target,
                },
                capture_output=True,
                text=True,
                encoding=cs.ENCODING_UTF8,
                timeout=STEP_TIMEOUT_S,
                check=False,
            )
            after = {p.name for p in build_out.iterdir()}
            if expect_ok:
                assert res.returncode == 0, res.stderr
                kept = {
                    n
                    for n in before
                    if n.split(".")[0].removesuffix("_seed_corpus") == target
                }
                assert after == kept | {"llvm-symbolizer"}
            else:
                assert res.returncode != 0
                assert after == before


# --- the PR job's corpus lookups ----------------------------------------------

# cifuzz finds a corpus by paging through every artifact in the repository
# until one has the corpus's name, and for a name with no artifact it pages on
# until the API's rate limit stops it. So the PR job gives every target with
# no corpus an empty one before it fuzzes.
CORPUS_ARTIFACT = "cifuzz-corpus-${{ matrix.target }}"
UPLOAD_ARTIFACT = re.compile(r"^actions/upload-artifact@[0-9a-f]{40}$")
FUZZ_MANIFEST = ROOT / "rust" / "cgr_graph_rs" / "fuzz" / "Cargo.toml"

# The parts of cflite_pr.yml the tests below read, and no more.
StepInputs = TypedDict(
    "StepInputs",
    {
        "name": NotRequired[str],
        "path": NotRequired[str],
        "sparse-checkout": NotRequired[str],
    },
)
WorkflowStep = TypedDict(
    "WorkflowStep",
    {
        "id": NotRequired[str],
        "uses": NotRequired[str],
        "run": NotRequired[str],
        "env": NotRequired[dict[str, str]],
        "with": NotRequired[StepInputs],
        "continue-on-error": NotRequired[str],
    },
)


class JobMatrix(TypedDict):
    target: NotRequired[str]


class JobStrategy(TypedDict):
    matrix: JobMatrix


WorkflowJob = TypedDict(
    "WorkflowJob",
    {
        "needs": NotRequired[str | list[str]],
        "if": NotRequired[str],
        "strategy": NotRequired[JobStrategy],
        "outputs": NotRequired[dict[str, str]],
        "steps": list[WorkflowStep],
    },
)


class PrWorkflow(TypedDict):
    jobs: dict[str, WorkflowJob]


StepPredicate = Callable[[WorkflowStep], bool]


def _pr_workflow() -> PrWorkflow:
    """cflite_pr.yml, checked where it is read to have the jobs and steps
    the tests below index into."""
    loaded = yaml.safe_load(
        (WORKFLOWS / "cflite_pr.yml").read_text(encoding=cs.ENCODING_UTF8)
    )
    assert isinstance(loaded, dict), loaded
    jobs = loaded.get("jobs")
    assert isinstance(jobs, dict), jobs
    for job in jobs.values():
        assert isinstance(job, dict), job
        steps = job.get("steps")
        assert isinstance(steps, list), job
        assert all(isinstance(step, dict) for step in steps), steps
    return PrWorkflow(jobs=jobs)


def _job_with_step(workflow: PrWorkflow, predicate: StepPredicate) -> str:
    """The id of the one job holding a step `predicate` accepts."""
    [found] = [
        name
        for name, job in workflow["jobs"].items()
        if any(predicate(step) for step in job["steps"])
    ]
    return found


def _job_step(job: WorkflowJob, predicate: StepPredicate) -> WorkflowStep:
    [step] = [s for s in job["steps"] if predicate(s)]
    return step


def _inputs(step: WorkflowStep) -> StepInputs:
    return step.get("with", StepInputs())


def _runs_fuzzers(step: WorkflowStep) -> bool:
    match = CFLITE_ACTION.match(step.get("uses", ""))
    return match is not None and match.group(1) == "run_fuzzers"


def _uploads_a_corpus(step: WorkflowStep) -> bool:
    return (
        UPLOAD_ARTIFACT.match(step.get("uses", "")) is not None
        and _inputs(step).get("name") == CORPUS_ARTIFACT
    )


def _uploads_sarif(step: WorkflowStep) -> bool:
    return UPLOAD_SARIF.match(step.get("uses", "")) is not None


def _pr_corpus_jobs() -> tuple[PrWorkflow, str, str, str]:
    """The PR workflow, and the ids of its fuzzing job, the job that uploads
    the empty corpora and the job that finds the targets needing one."""
    workflow = _pr_workflow()
    seed = _job_with_step(workflow, _uploads_a_corpus)
    finder = workflow["jobs"][seed].get("needs")
    assert isinstance(finder, str), finder
    return workflow, _job_with_step(workflow, _runs_fuzzers), seed, finder


def test_the_pr_job_fuzzes_after_every_new_target_has_a_corpus() -> None:
    workflow, fuzzing, seed, finder = _pr_corpus_jobs()
    jobs = workflow["jobs"]
    assert jobs[fuzzing].get("needs") in (seed, [seed])
    # It still fuzzes when nothing needed seeding (the job is skipped) or
    # the seeding failed.
    assert jobs[fuzzing].get("if", "").replace(" ", "") == "${{!cancelled()}}"
    missing = f"needs.{finder}.outputs.missing"
    assert jobs[seed].get("if") == f"{missing} != '[]'"
    strategy = jobs[seed].get("strategy")
    assert strategy is not None
    assert strategy["matrix"].get("target") == "${{ fromJSON(" + missing + ") }}"
    outputs = jobs[finder].get("outputs", {})
    assert outputs.get("missing") == "${{ steps.find.outputs.missing }}"
    # The finder reads the harnesses and the cargo-fuzz manifest; a sparse
    # checkout without them would find no targets, silently.
    checkout = _job_step(
        jobs[finder], lambda s: s.get("uses", "").startswith("actions/checkout@")
    )
    sparse = _inputs(checkout).get("sparse-checkout", "").split()
    assert {"fuzz", "rust/cgr_graph_rs/fuzz"} <= set(sparse)


def _listing(*expired: bool) -> str:
    """A name-filtered artifacts listing holding one artifact per entry."""
    artifacts = [{"name": "cifuzz-corpus-x", "expired": e} for e in expired]
    return json.dumps({"total_count": len(artifacts), "artifacts": artifacts})


def _find(tmp_path: Path, tree: Path, listings: dict[str, str]) -> list[str]:
    """Run the PR workflow's finder in `tree`. Its `gh` answers each lookup
    from `listings`, by artifact name, and fails for a name not there."""
    if sys.platform == "win32" or shutil.which("bash") is None:
        pytest.skip("the step runs on an ubuntu runner")
    if shutil.which("jq") is None:
        pytest.skip("the step uses jq, which the runner has")
    answers = tmp_path / "answers"
    answers.mkdir()
    for name, listing in listings.items():
        (answers / f"{name}.json").write_text(listing, encoding=cs.ENCODING_UTF8)
    stubs = tmp_path / "bin"
    stubs.mkdir()
    gh = stubs / "gh"
    gh.write_text(
        "#!/bin/bash\n"
        '[ "$1" = api ] && [ "$3" = --jq ] || exit 64\n'
        "name=${2#*\\?name=}; name=${name%%&*}\n"
        'exec jq "$4" "$ANSWERS/$name.json"\n',
        encoding=cs.ENCODING_UTF8,
    )
    # The runner's python3 has tomllib; the shell's may be older.
    python = stubs / "python3"
    python.write_text(
        f'#!/bin/sh\nexec "{sys.executable}" "$@"\n', encoding=cs.ENCODING_UTF8
    )
    for stub in (gh, python):
        stub.chmod(0o755)
    workflow, _, _, finder = _pr_corpus_jobs()
    find = _job_step(workflow["jobs"][finder], lambda s: s.get("id") == "find")
    script = tmp_path / "find.sh"
    script.write_text(find.get("run", ""), encoding=cs.ENCODING_UTF8)
    output = tmp_path / "output"
    output.touch()
    result = subprocess.run(
        ["bash", "--noprofile", "--norc", "-e", str(script)],
        cwd=tree,
        env={
            "PATH": f"{stubs}{os.pathsep}{os.environ['PATH']}",
            "ANSWERS": str(answers),
            "GITHUB_OUTPUT": str(output),
            "REPO": "owner/repo",
        },
        capture_output=True,
        text=True,
        encoding=cs.ENCODING_UTF8,
        timeout=STEP_TIMEOUT_S,
        check=False,
    )
    assert result.returncode == 0, result.stderr
    [line] = output.read_text(encoding=cs.ENCODING_UTF8).splitlines()
    assert line.startswith("missing="), line
    missing = json.loads(line.removeprefix("missing="))
    assert isinstance(missing, list), missing
    assert all(isinstance(target, str) for target in missing), missing
    return missing


def test_the_finder_lists_only_the_targets_with_no_live_corpus(
    tmp_path: Path,
) -> None:
    """An expired corpus is no corpus to cifuzz either. A target whose
    lookup fails is not seeded: an empty corpus beside a live one would be
    the newer, and the one cifuzz takes."""
    tree = tmp_path / "tree"
    (tree / "fuzz").mkdir(parents=True)
    for harness in ("fuzz_grown", "fuzz_new"):
        (tree / "fuzz" / f"{harness}.py").write_text("", encoding=cs.ENCODING_UTF8)
    (tree / "fuzz" / "helpers.py").write_text("", encoding=cs.ENCODING_UTF8)
    manifest = tree / "rust" / "cgr_graph_rs" / "fuzz" / "Cargo.toml"
    manifest.parent.mkdir(parents=True)
    manifest.write_text(
        '[package]\nname = "cgr-graph-rs-fuzz"\n\n'
        + "".join(
            f'[[bin]]\nname = "{name}"\npath = "fuzz_targets/{name}.rs"\n\n'
            for name in ("grown", "expired", "unreadable", "new")
        ),
        encoding=cs.ENCODING_UTF8,
    )
    missing = _find(
        tmp_path,
        tree,
        {
            "cifuzz-corpus-fuzz_grown": _listing(False, True),
            "cifuzz-corpus-fuzz_new": _listing(),
            "cifuzz-corpus-grown": _listing(True, False),
            "cifuzz-corpus-expired": _listing(True),
            "cifuzz-corpus-new": _listing(),
        },
    )
    assert missing == ["fuzz_new", "expired", "new"]


def _cargo_fuzz_targets() -> list[str]:
    """The `[[bin]]` names in the cargo-fuzz manifest: what `cargo fuzz
    list` prints, and so what the Rust fuzz build makes."""
    with FUZZ_MANIFEST.open("rb") as manifest:
        bins = tomllib.load(manifest).get("bin")
    assert isinstance(bins, list), bins
    names = [target.get("name") for target in bins if isinstance(target, dict)]
    strings = [name for name in names if isinstance(name, str)]
    assert len(strings) == len(bins), bins
    return strings


def test_the_finder_looks_up_every_target_the_fuzz_build_makes(
    tmp_path: Path,
) -> None:
    """Every harness, and every cargo-fuzz target."""
    rust = _cargo_fuzz_targets()
    targets = [h.stem for h in HARNESSES] + rust
    assert rust
    missing = _find(tmp_path, ROOT, {f"cifuzz-corpus-{t}": _listing() for t in targets})
    assert missing == targets


def test_an_empty_corpus_is_packed_the_way_cifuzz_reads_one(tmp_path: Path) -> None:
    """cifuzz unzips the artifact, expects `<artifact name>.tar` in it, and
    extracts that with the `data` filter into the target's corpus directory
    (filestore/github_actions/__init__.py). It must extract to nothing: the
    libFuzzer engine unpacks the build's seed corpus only into a corpus of
    five files or fewer, so an empty one keeps a harness's seeds."""
    if sys.platform == "win32" or shutil.which("bash") is None:
        pytest.skip("the step runs on an ubuntu runner")
    workflow, _, seed, _ = _pr_corpus_jobs()
    job = workflow["jobs"][seed]
    pack = _job_step(job, lambda s: "run" in s)
    upload = _job_step(job, _uploads_a_corpus)
    assert pack.get("env", {}).get("TARGET") == "${{ matrix.target }}"
    script = tmp_path / "pack.sh"
    script.write_text(pack.get("run", ""), encoding=cs.ENCODING_UTF8)
    work = tmp_path / "work"
    work.mkdir()
    result = subprocess.run(
        ["bash", "--noprofile", "--norc", "-e", str(script)],
        cwd=work,
        env={"PATH": os.environ["PATH"], "TARGET": "new_target"},
        capture_output=True,
        text=True,
        encoding=cs.ENCODING_UTF8,
        timeout=STEP_TIMEOUT_S,
        check=False,
    )
    assert result.returncode == 0, result.stderr
    inputs = _inputs(upload)
    name = inputs.get("name", "").replace("${{ matrix.target }}", "new_target")
    path = inputs.get("path", "").replace("${{ matrix.target }}", "new_target")
    assert name == "cifuzz-corpus-new_target"
    assert Path(path).name == f"{name}.tar"
    corpus = tmp_path / "corpus"
    corpus.mkdir()
    with tarfile.TarFile(work / path) as archive:
        assert [m.name for m in archive.getmembers()] == ["."]
        archive.extractall(corpus, filter="data")
    assert not any(corpus.iterdir())


def test_a_failed_sarif_upload_fails_the_pr_job_only_beside_a_crash() -> None:
    """The upload calls the REST API, so a rate limit reached elsewhere
    failed jobs that found nothing. A crash fails the run step (cifuzz exits
    2), and that alone fails the job, whatever the upload does."""
    workflow = _pr_workflow()
    job = workflow["jobs"][_job_with_step(workflow, _runs_fuzzers)]
    run = _job_step(job, _runs_fuzzers)
    upload = _job_step(job, _uploads_sarif)
    assert "id" in run
    assert upload.get("continue-on-error", "").replace(" ", "") == (
        "${{steps." + run["id"] + ".outcome=='success'}}"
    )
