"""cgr-graph-rs wheel packaging, version pins, toolchains, and release gates."""

from __future__ import annotations

import re
import tomllib
from pathlib import Path

import pytest
import yaml
from packaging.markers import default_environment
from packaging.requirements import Requirement

from codebase_rag.constants.build import PYINSTALLER_PACKAGES
from scripts import check_cgr_graph_rs_on_pypi as release_check

REPO_ROOT = Path(__file__).resolve().parents[2]
CRATE_DIR = REPO_ROOT / "rust" / "cgr_graph_rs"
WHEELS_WORKFLOW = REPO_ROOT / ".github" / "workflows" / "rust-wheels.yml"
PUBLISH_WORKFLOW = REPO_ROOT / ".github" / "workflows" / "publish.yml"
RELEASE_SCRIPT = REPO_ROOT / "scripts" / "release.sh"
PRODUCTION_IMAGE = REPO_ROOT / "Dockerfile"
FUZZ_IMAGE = REPO_ROOT / ".clusterfuzzlite" / "Dockerfile"
DIST_NAME = "cgr-graph-rs"
MODULE_NAME = "cgr_graph_rs"

PUBLISHED_FILES = [
    "cgr_graph_rs-0.1.5-cp312-abi3-manylinux_2_17_x86_64.manylinux2014_x86_64.whl",
    "cgr_graph_rs-0.1.5-cp312-abi3-manylinux_2_17_aarch64.manylinux2014_aarch64.whl",
    "cgr_graph_rs-0.1.5-cp312-abi3-musllinux_1_2_x86_64.whl",
    "cgr_graph_rs-0.1.5-cp312-abi3-musllinux_1_2_aarch64.whl",
    "cgr_graph_rs-0.1.5-cp312-abi3-macosx_10_13_x86_64.whl",
    "cgr_graph_rs-0.1.5-cp312-abi3-macosx_11_0_arm64.whl",
    "cgr_graph_rs-0.1.5-cp312-abi3-win_amd64.whl",
    "cgr_graph_rs-0.1.5.tar.gz",
]
TARGET_ENVIRONMENTS = {
    "x86_64-unknown-linux-gnu": [("linux", "x86_64")],
    "aarch64-unknown-linux-gnu": [("linux", "aarch64")],
    "x86_64-unknown-linux-musl": [("linux", "x86_64")],
    "aarch64-unknown-linux-musl": [("linux", "aarch64")],
    "aarch64-apple-darwin": [("darwin", "arm64")],
    "x86_64-apple-darwin": [("darwin", "x86_64")],
    "x86_64-pc-windows-msvc": [("win32", "AMD64")],
}
WITHOUT_WHEELS = [
    ("linux", "armv7l", "CPython"),
    ("linux", "s390x", "CPython"),
    ("linux", "ppc64le", "CPython"),
    ("win32", "ARM64", "CPython"),
    ("win32", "x86", "CPython"),
    ("linux", "x86_64", "PyPy"),
    ("darwin", "arm64", "PyPy"),
]

RUST_STAGE = re.compile(
    r"(?m)^FROM rust:(?P<version>\d+\.\d+\.\d+)-slim-[a-z]+@sha256:[0-9a-f]{64} AS rust$"
)
FUZZ_TOOLCHAIN = re.compile(r"(?m)^ARG RUST_TOOLCHAIN=(?P<version>\d+\.\d+\.\d+)$")
DISTRO_RUST = re.compile(r"(?<![\w.+-])(?:cargo|rustc)(?![\w.+-])")
TOOLCHAIN_LINES = (
    "COPY --from=rust /usr/local/rustup /usr/local/rustup",
    "COPY --from=rust /usr/local/cargo /usr/local/cargo",
    "ENV RUSTUP_HOME=/usr/local/rustup CARGO_HOME=/usr/local/cargo PATH=/usr/local/cargo/bin:$PATH",
)


def _toml(path: Path) -> dict:
    with path.open("rb") as handle:
        return tomllib.load(handle)


def _workflow_targets() -> set[str]:
    jobs = yaml.safe_load(WHEELS_WORKFLOW.read_text(encoding="utf-8"))["jobs"]
    linux = jobs["linux"]["strategy"]["matrix"]["include"]
    macos = jobs["macos"]["strategy"]["matrix"]["target"]
    return {
        *(entry["target"] for entry in linux),
        *macos,
        jobs["windows"]["name"].removeprefix("Wheel "),
    }


def _path_crates() -> list[Path]:
    patches = _toml(CRATE_DIR / "Cargo.toml").get("patch", {})
    return [
        (CRATE_DIR / entry["path"]).resolve()
        for table in patches.values()
        for entry in table.values()
        if "path" in entry
    ]


def test_crate_version_markers_uv_sources_licences_and_pyinstaller() -> None:
    root_toml = _toml(REPO_ROOT / "pyproject.toml")
    crate_toml = _toml(CRATE_DIR / "pyproject.toml")
    cargo_toml = _toml(CRATE_DIR / "Cargo.toml")

    version = crate_toml["project"]["version"]
    assert cargo_toml["package"]["version"] == version

    (spec,) = [
        d
        for d in root_toml["project"]["dependencies"]
        if Requirement(d).name == DIST_NAME
    ]
    req = Requirement(spec)
    assert f">={version}" in {str(s) for s in req.specifier}
    assert req.specifier.contains(version)

    assert _workflow_targets() == set(TARGET_ENVIRONMENTS)
    all_envs = [
        (plat, mach, "CPython")
        for envs in TARGET_ENVIRONMENTS.values()
        for plat, mach in envs
    ] + WITHOUT_WHEELS
    for plat, mach, impl in all_envs:
        env = dict(default_environment())
        env.update(
            sys_platform=plat,
            platform_machine=mach,
            platform_python_implementation=impl,
        )
        assert req.marker is None or req.marker.evaluate(env), (plat, mach, impl)

    source = REPO_ROOT / root_toml["tool"]["uv"]["sources"][DIST_NAME]["path"]
    assert source.resolve() == CRATE_DIR.resolve()
    assert crate_toml["project"]["name"] == DIST_NAME

    assert crate_toml["project"]["license-files"] == [
        "LICENSE",
        "THIRD_PARTY_LICENSES.md",
    ]
    for name in crate_toml["project"]["license-files"]:
        assert (CRATE_DIR / name).is_file(), name

    (pkg,) = [p for p in PYINSTALLER_PACKAGES if p.name == MODULE_NAME]
    assert pkg.collect_all


def test_release_check_script_targets_and_failure_modes(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    assert set(release_check.WHEEL_TAGS) == _workflow_targets()
    assert (
        release_check.crate_version()
        == _toml(CRATE_DIR / "pyproject.toml")["project"]["version"]
    )

    monkeypatch.setattr(release_check, "released_filenames", lambda _: PUBLISHED_FILES)
    assert release_check.main() == 0

    monkeypatch.setattr(release_check, "released_filenames", lambda _: None)
    assert release_check.main() == release_check.INCOMPLETE
    assert DIST_NAME in capsys.readouterr().err

    for target in sorted(TARGET_ENVIRONMENTS):
        tag = release_check.WHEEL_TAGS[target]
        files = [name for name in PUBLISHED_FILES if tag not in name]
        monkeypatch.setattr(release_check, "released_filenames", lambda _, f=files: f)
        assert release_check.main() == release_check.INCOMPLETE
        assert target in capsys.readouterr().err

    sdist_only = [name for name in PUBLISHED_FILES if name.endswith(".tar.gz")]
    assert release_check.missing_targets(sdist_only) == list(release_check.WHEEL_TAGS)

    def _offline(_: str) -> list[str]:
        raise release_check.urllib.error.URLError("offline")

    monkeypatch.setattr(release_check, "released_filenames", _offline)
    assert release_check.main() == 1

    monkeypatch.setattr(release_check, "crate_version", lambda: "1.0/../x")
    assert release_check.main() == 1


def test_publish_workflow_and_release_script_gate_on_crate_wheels() -> None:
    jobs = yaml.safe_load(PUBLISH_WORKFLOW.read_text(encoding="utf-8"))["jobs"]
    (check_step,) = [s for s in jobs["rust-version"]["steps"] if s.get("id") == "check"]
    assert "python3 scripts/check_cgr_graph_rs_on_pypi.py" in check_step["run"]
    assert '0) echo "publish=false"' in check_step["run"]
    assert f'{release_check.INCOMPLETE}) echo "publish=true"' in check_step["run"]

    pub_steps = jobs["publish"]["steps"]
    check_idx = next(
        i
        for i, s in enumerate(pub_steps)
        if "scripts/check_cgr_graph_rs_on_pypi.py" in s.get("run", "")
    )
    upload_idx = next(
        i
        for i, s in enumerate(pub_steps)
        if "gh-action-pypi-publish" in s.get("uses", "")
    )
    assert check_idx < upload_idx

    script = RELEASE_SCRIPT.read_text(encoding="utf-8")
    check_pos = script.index("scripts/check_cgr_graph_rs_on_pypi.py")
    assert check_pos < script.index("git commit")
    assert check_pos < script.index("twine upload")
    (line,) = [
        ln
        for ln in script.splitlines()
        if "scripts/check_cgr_graph_rs_on_pypi.py" in ln
    ]
    requires = _toml(REPO_ROOT / "pyproject.toml")["project"]["requires-python"]
    assert line.startswith("uv run --no-project ")
    assert f'--python "{requires}"' in line


def test_dockerfiles_and_fuzz_build_rust_toolchain() -> None:
    (crate,) = [
        p for p in _toml(REPO_ROOT / "uv.lock")["package"] if p["name"] == DIST_NAME
    ]
    assert crate["source"] == {"directory": "rust/cgr_graph_rs"}

    build = (REPO_ROOT / ".clusterfuzzlite" / "build.sh").read_text(encoding="utf-8")
    assert "uv export --frozen" in build
    assert '-r "$LOCKED_REQUIREMENTS"' in build
    installs = build.count("uv pip install")
    assert installs
    assert build.count("-u RUSTFLAGS") == installs

    fuzz_image = FUZZ_IMAGE.read_text(encoding="utf-8")
    assert "CARGO_HOME=/rust" in fuzz_image
    assert "RUSTUP_SHA256=" in fuzz_image
    assert "sha256sum -c -" in fuzz_image.split("rustup-init", 1)[1]

    floor_match = FUZZ_TOOLCHAIN.search(fuzz_image)
    assert floor_match is not None
    floor = tuple(int(p) for p in floor_match["version"].split("."))

    production = PRODUCTION_IMAGE.read_text(encoding="utf-8")
    for line in production.replace("\\\n", " ").splitlines():
        assert not ("apt-get install" in line and DISTRO_RUST.search(line)), line
    stage = RUST_STAGE.search(production)
    assert stage is not None
    assert tuple(int(p) for p in stage["version"].split(".")) >= floor
    prod_lines = set(production.splitlines())
    for required in TOOLCHAIN_LINES:
        assert required in prod_lines, required


def test_path_crates_watched_by_version_check_and_uv_cache() -> None:
    crates = _path_crates()
    assert crates
    for crate in crates:
        assert crate.is_relative_to(CRATE_DIR.resolve())
        assert (crate / "Cargo.toml").is_file()

    jobs = yaml.safe_load(WHEELS_WORKFLOW.read_text(encoding="utf-8"))["jobs"]
    (step,) = [
        s
        for s in jobs["version"]["steps"]
        if s.get("name") == "Require a new version for a changed library"
    ]
    script = step["run"]
    watched = {"src", "build.rs", "Cargo.toml", "Cargo.lock"} | {
        c.relative_to(CRATE_DIR.resolve()).parts[0] for c in crates
    }
    for path in sorted(watched):
        assert f'"$CRATE/{path}"' in script
    for ignored in ("fuzz", "tests", "target"):
        assert f'"$CRATE/{ignored}"' not in script

    keys = [
        k["file"]
        for k in _toml(CRATE_DIR / "pyproject.toml")["tool"]["uv"]["cache-keys"]
    ]
    assert "src/**/*.rs" in keys
    assert "build.rs" in keys
    for crate in crates:
        top = crate.relative_to(CRATE_DIR.resolve()).parts[0]
        assert f"{top}/**/*.rs" in keys
        assert f"{top}/**/Cargo.toml" in keys


def test_only_the_linker_strips_a_macos_wheel() -> None:
    # rustc's own strip misaligns the string table macOS 27 maps, about half
    # the time (scripts/check_macho_alignment.py), and `maturin --strip` turns
    # it back on over the profile.
    profile = _toml(CRATE_DIR / "Cargo.toml")["profile"]["release"]
    assert profile["strip"] == "none"
    jobs = yaml.safe_load(WHEELS_WORKFLOW.read_text(encoding="utf-8"))["jobs"]
    steps = jobs["macos"]["steps"]
    (build,) = [i for i, s in enumerate(steps) if "maturin build" in s.get("run", "")]
    assert "--strip" not in steps[build]["run"]
    (checked,) = [
        i
        for i, s in enumerate(steps)
        if "scripts/check_macho_alignment.py" in s.get("run", "")
    ]
    (upload,) = [
        i for i, s in enumerate(steps) if "upload-artifact" in s.get("uses", "")
    ]
    assert build < checked < upload


def test_intel_macos_wheel_is_built_only_for_publication() -> None:
    jobs = yaml.safe_load(WHEELS_WORKFLOW.read_text(encoding="utf-8"))["jobs"]
    macos = jobs["macos"]
    assert macos["runs-on"] == "macos-15"
    matrix = macos["strategy"]["matrix"]
    assert matrix["channel"] == ["${{ inputs.ref && 'release' || 'ci' }}"]
    assert matrix["exclude"] == [{"channel": "ci", "target": "x86_64-apple-darwin"}]
    publish = yaml.safe_load(PUBLISH_WORKFLOW.read_text(encoding="utf-8"))["jobs"]
    assert publish["rust-wheels"]["with"]["ref"]


def test_each_macos_wheel_is_tested_on_its_own_architecture() -> None:
    jobs = yaml.safe_load(WHEELS_WORKFLOW.read_text(encoding="utf-8"))["jobs"]
    tested = {
        entry["wheel"]: entry["os"]
        for entry in jobs["test"]["strategy"]["matrix"]["include"]
        if entry["wheel"].endswith("-apple-darwin")
    }
    assert tested == {"aarch64-apple-darwin": "macos-15"}
