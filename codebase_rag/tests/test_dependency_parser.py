"""Manifest dependency parsing tests across all supported ecosystems."""

from __future__ import annotations

import json
from collections.abc import Generator
from pathlib import Path

import pytest
from loguru import logger

from codebase_rag.models import Dependency
from codebase_rag.parsers.dependency_parser import (
    CargoTomlParser,
    ComposerJsonParser,
    CsprojParser,
    GemfileParser,
    GoModParser,
    PackageJsonParser,
    PubspecYamlParser,
    PyProjectTomlParser,
    RequirementsTxtParser,
    _extract_pep508_package_name,
    is_requirements_manifest,
    parse_dependencies,
    read_manifest,
)
from codebase_rag.utils import toml_writer


@pytest.fixture
def log_messages() -> Generator[list[str], None, None]:
    # A parser fault, not bad content, is what logs at ERROR (issue #2568).
    messages: list[str] = []
    handler_id = logger.add(lambda msg: messages.append(str(msg)), level="ERROR")
    yield messages
    logger.remove(handler_id)


def _triples(deps: list[Dependency]) -> list[tuple[str, str, dict[str, str]]]:
    return [(d.name, d.spec, d.properties) for d in deps]


def test_extract_pep508_package_name() -> None:
    cases = [
        ("requests", ("requests", "")),
        ("requests>=2.28.0", ("requests", ">=2.28.0")),
        ("mypy>=1.0.0,<2.0.0", ("mypy", ">=1.0.0,<2.0.0")),
        ("requests[security]>=2.28.0", ("requests", ">=2.28.0")),
        ("package[extra1,extra2]~=1.0", ("package", "~=1.0")),
        ("uvicorn[standard]", ("uvicorn", "")),
        ("", ("", "")),
        ("   ", ("", "")),
        ("  flask>=2.0", ("flask", ">=2.0")),
        ("my-package>=1.0", ("my-package", ">=1.0")),
        ("my_package>=1.0", ("my_package", ">=1.0")),
        ("zope.interface>=5.0", ("zope.interface", ">=5.0")),
        ("requests==2.28.1", ("requests", "==2.28.1")),
    ]
    for raw, expected in cases:
        assert _extract_pep508_package_name(raw) == expected, raw


def test_pyproject_toml_parser_and_toml_1_0_and_truncation(tmp_path: Path) -> None:
    parser = PyProjectTomlParser()
    pyproject = tmp_path / "pyproject.toml"
    pyproject.write_text(
        toml_writer.dumps(
            {
                "project": {
                    "name": "my-project",
                    "dependencies": ["click>=8.0"],
                    "optional-dependencies": {
                        "dev": ["pytest>=7.0"],
                        "docs": ["sphinx>=5.0"],
                    },
                },
                "tool": {
                    "poetry": {
                        "dependencies": {"python": "^3.10", "requests": "^2.28.0"}
                    }
                },
            }
        )
    )
    deps = parser.parse(pyproject)
    names = {d.name for d in deps}
    assert names == {"click", "pytest", "sphinx", "requests"}
    assert any(d.name == "pytest" and d.properties.get("group") == "dev" for d in deps)

    # TOML 1.0 mixed-type arrays must not discard dependencies.
    for mixed in ('args = ["--retries", 3]', 'plugins = ["cov", { name = "xdist" }]'):
        pyproject.write_text(
            f'[project]\nname = "p"\ndependencies = ["requests>=2.28"]\n[tool.runner]\n{mixed}\n'
        )
        assert parser.parse(pyproject) == [Dependency("requests", ">=2.28")]

    # Truncated TOML is rejected as unparsable rather than guessed.
    pyproject.write_text('[project]\nname = "p"\ndependencies = ["requests"\n')
    manifest = parser.read(pyproject)
    assert manifest.dependencies == []
    assert manifest.unparsable is not None
    assert parser.parse(tmp_path / "missing.toml") == []


def test_requirements_txt_parser(tmp_path: Path) -> None:
    parser = RequirementsTxtParser()
    req = tmp_path / "requirements.txt"
    req.write_text("# comment\n\n-r base.txt\nflask>=2.0\nrequests[security]==2.31.0\n")
    deps = parser.parse(req)
    assert [(d.name, d.spec) for d in deps] == [
        ("flask", ">=2.0"),
        ("requests", "==2.31.0"),
    ]
    assert parser.parse(tmp_path / "missing.txt") == []


def test_package_json_parser(tmp_path: Path) -> None:
    parser = PackageJsonParser()
    pkg = tmp_path / "package.json"
    pkg.write_text(
        json.dumps(
            {
                "dependencies": {"react": "^18.0", "@types/node": "^20.0"},
                "devDependencies": {"vitest": "^1.0"},
                "peerDependencies": {"react-dom": "^18.0"},
            }
        )
    )
    deps = parser.parse(pkg)
    assert {d.name for d in deps} == {"react", "@types/node", "vitest", "react-dom"}

    pkg.write_text("{invalid json")
    assert parser.parse(pkg) == []
    assert parser.parse(tmp_path / "missing.json") == []


def test_cargo_toml_parser_and_toml_1_0_and_truncation(tmp_path: Path) -> None:
    parser = CargoTomlParser()
    cargo = tmp_path / "Cargo.toml"
    cargo.write_text(
        '[dependencies]\nserde = "1.0"\n'
        'tokio = { version = "1.32", features = ["full"] }\n'
        'local = { path = "../local" }\n'
        '[dev-dependencies]\ncriterion = "0.5"\n'
    )
    deps = parser.parse(cargo)
    assert {d.name: d.spec for d in deps} == {
        "serde": "1.0",
        "tokio": "1.32",
        "local": "",
        "criterion": "0.5",
    }

    cargo.write_text(
        '[dependencies]\nserde = "1.0"\n[package.metadata]\nitems = ["a", 1]\n'
    )
    assert parser.parse(cargo) == [Dependency("serde", "1.0")]

    cargo.write_text('[dependencies]\nserde = "1.0\n')
    manifest = parser.read(cargo)
    assert manifest.dependencies == []
    assert manifest.unparsable is not None


def test_go_mod_parser(tmp_path: Path) -> None:
    parser = GoModParser()
    gomod = tmp_path / "go.mod"
    gomod.write_text(
        "module example.com/app\n\n"
        "require github.com/pkg/errors v0.9.1\n\n"
        "require (\n"
        "    // comment\n"
        "    golang.org/x/sync v0.6.0\n"
        "    golang.org/x/sys v0.18.0 // indirect\n"
        ")\n"
    )
    deps = parser.parse(gomod)
    assert {d.name: d.spec for d in deps} == {
        "github.com/pkg/errors": "v0.9.1",
        "golang.org/x/sync": "v0.6.0",
        "golang.org/x/sys": "v0.18.0",
    }
    assert parser.parse(tmp_path / "missing.mod") == []


def test_gemfile_parser(tmp_path: Path) -> None:
    parser = GemfileParser()
    gemfile = tmp_path / "Gemfile"
    gemfile.write_text(
        'source "https://rubygems.org"\n'
        "# comment\n"
        'gem "rails", "~> 7.0"\n'
        "gem 'puma'\n"
        "group :development do\n"
        '  gem "rspec", ">= 3.0"\n'
        "end\n"
    )
    deps = parser.parse(gemfile)
    assert {d.name for d in deps} == {"rails", "puma", "rspec"}
    assert parser.parse(tmp_path / "missing_gemfile") == []


def test_composer_json_parser(tmp_path: Path) -> None:
    parser = ComposerJsonParser()
    composer = tmp_path / "composer.json"
    composer.write_text(
        json.dumps(
            {
                "require": {"php": ">=8.1", "symfony/console": "^6.0"},
                "require-dev": {"phpunit/phpunit": "^10.0"},
            }
        )
    )
    deps = parser.parse(composer)
    assert {d.name for d in deps} == {"symfony/console", "phpunit/phpunit"}

    composer.write_text("invalid json")
    assert parser.parse(composer) == []


def test_csproj_parser_and_xxe_refusal(tmp_path: Path) -> None:
    parser = CsprojParser()
    csproj = tmp_path / "MyApp.csproj"
    csproj.write_text(
        '<?xml version="1.0" encoding="utf-8"?>\n'
        '<Project Sdk="Microsoft.NET.Sdk">\n'
        "  <ItemGroup>\n"
        '    <PackageReference Include="Newtonsoft.Json" Version="13.0.3" />\n'
        '    <PackageReference Include="NoVersion" />\n'
        "  </ItemGroup>\n"
        "  <ItemGroup Condition=\"'$(Configuration)' == 'Debug'\">\n"
        '    <PackageReference Include="DebugPkg" Version="2.0" />\n'
        "  </ItemGroup>\n"
        "</Project>\n"
    )
    deps = parser.parse(csproj)
    assert {(d.name, d.spec) for d in deps} == {
        ("Newtonsoft.Json", "13.0.3"),
        ("NoVersion", ""),
        ("DebugPkg", "2.0"),
    }

    # Entity declarations are refused as unparsable, not expanded.
    csproj.write_text(
        '<!DOCTYPE Project [<!ENTITY pkg "Injected.Package">]>\n'
        '<Project Sdk="Microsoft.NET.Sdk"><ItemGroup>'
        '<PackageReference Include="&pkg;" Version="1.0.0" />'
        "</ItemGroup></Project>\n"
    )
    manifest = parser.read(csproj)
    assert manifest.dependencies == []
    assert manifest.unparsable is not None
    assert parser.parse(tmp_path / "missing.csproj") == []


def test_pubspec_yaml_parser(tmp_path: Path) -> None:
    pubspec = tmp_path / "pubspec.yaml"
    pubspec.write_text(
        "name: demo\n"
        "dependencies:\n"
        "  # a comment\n"
        "  flutter:\n"
        "    sdk: flutter\n"
        "  http: ^1.0.0\n"
        " shallow: 1\n"
        "  : nameless\n"
        "environment:\n"
        "  sdk: '>=3.0.0'\n"
        "dev_dependencies:\n"
        "  test: ^1.24.0\n",
        encoding="utf-8",
    )
    assert PubspecYamlParser().parse(pubspec) == [
        Dependency("flutter", ""),
        Dependency("http", "^1.0.0"),
        Dependency("test", "^1.24.0"),
    ]


def test_parse_dependencies_dispatch_and_case_matching(tmp_path: Path) -> None:
    files = {
        "pyproject.toml": toml_writer.dumps(
            {"project": {"dependencies": ["flask>=2.0"]}}
        ),
        "REQUIREMENTS.TXT": "flask>=2.0\n",
        "package.json": json.dumps({"dependencies": {"react": "^18.0"}}),
        "CARGO.TOML": toml_writer.dumps({"dependencies": {"clap": "4.0"}}),
        "go.mod": "module example.com/app\n\nrequire github.com/pkg/errors v0.9.1\n",
        "Gemfile": 'gem "rails", "~> 7.0"\n',
        "composer.json": json.dumps({"require": {"symfony/console": "^6.0"}}),
        "Custom.Name.csproj": '<Project><ItemGroup><PackageReference Include="Serilog" Version="3.0" /></ItemGroup></Project>',
    }
    expected = {
        "pyproject.toml": "flask",
        "REQUIREMENTS.TXT": "flask",
        "package.json": "react",
        "CARGO.TOML": "clap",
        "go.mod": "github.com/pkg/errors",
        "Gemfile": "rails",
        "composer.json": "symfony/console",
        "Custom.Name.csproj": "Serilog",
    }
    for name, content in files.items():
        path = tmp_path / name
        path.write_text(content)
        deps = parse_dependencies(path)
        assert [d.name for d in deps] == [expected[name]], name

    unknown = tmp_path / "unknown.xyz"
    unknown.write_text("some content")
    assert parse_dependencies(unknown) == []


def test_wrong_typed_manifest_values_do_not_crash_or_drop_siblings(
    tmp_path: Path, log_messages: list[str]
) -> None:
    cases = [
        (
            "package.json",
            '{"dependencies": {"a": 1, "b": "^2"}}',
            [("a", "", {}), ("b", "^2", {})],
        ),
        (
            "composer.json",
            '{"require": {"a/b": {"x": 1}, "c/d": "^1"}, "require-dev": {"e/f": 2}}',
            [("a/b", "", {}), ("c/d", "^1", {}), ("e/f", "", {})],
        ),
        (
            "Cargo.toml",
            '[dependencies]\na = { version = 3 }\nb = "1.0"\n',
            [("a", "", {}), ("b", "1.0", {})],
        ),
        (
            "package.json",
            '{"dependencies": ["a"], "devDependencies": {"b": "^2"}}',
            [("b", "^2", {})],
        ),
        (
            "composer.json",
            '{"require": "a/b", "require-dev": {"c/d": "^1"}}',
            [("c/d", "^1", {})],
        ),
        (
            "Cargo.toml",
            'dependencies = "a"\n[dev-dependencies]\nc = "2"\n',
            [("c", "2", {})],
        ),
        (
            "pyproject.toml",
            '[project]\ndependencies = [1, "b>=1"]\noptional-dependencies = 7\n',
            [("b", ">=1", {})],
        ),
        (
            "pyproject.toml",
            'project = 1\n[tool.poetry.dependencies]\nb = "^1"\n',
            [("b", "^1", {})],
        ),
        ("pyproject.toml", '[project]\ndependencies = "requests>=2"\n', []),
        ("pyproject.toml", '[project.optional-dependencies]\ng = "xy"\n', []),
        ("pyproject.toml", '[project]\ndependencies = { requests = ">=2" }\n', []),
        ("package.json", '["a", "b"]', []),
        ("composer.json", '["a", "b"]', []),
    ]
    for i, (file_name, text, expected) in enumerate(cases):
        p = tmp_path / f"case_{i}" / file_name
        p.parent.mkdir()
        p.write_text(text)
        assert _triples(parse_dependencies(p)) == expected, (i, file_name)
    assert log_messages == []


class TestPyProjectTomlParser:
    def test_dependency_groups(self, tmp_path: Path) -> None:
        # PEP 735 `[dependency-groups]`, what `uv add --dev` writes, was never
        # read, so a project's dev and docs packages were missing (#3034).
        pyproject = tmp_path / "pyproject.toml"
        pyproject.write_text(
            "[project]\n"
            'name = "my-project"\n'
            'dependencies = ["httpx>=0.27"]\n'
            "[dependency-groups]\n"
            'dev = ["pytest>=8", "ruff"]\n'
            'docs = ["sphinx"]\n'
            'all = [{include-group = "dev"}, {include-group = "docs"}]\n'
        )

        deps = PyProjectTomlParser().parse(pyproject)

        assert deps == [
            Dependency("httpx", ">=0.27"),
            Dependency("pytest", ">=8", {"group": "dev"}),
            Dependency("ruff", "", {"group": "dev"}),
            Dependency("sphinx", "", {"group": "docs"}),
        ]

    def test_poetry_groups(self, tmp_path: Path) -> None:
        # Poetry >= 1.2 `[tool.poetry.group.<name>.dependencies]` (#3034).
        pyproject = tmp_path / "pyproject.toml"
        pyproject.write_text(
            "[tool.poetry.dependencies]\n"
            'python = "^3.10"\n'
            'requests = "^2.28"\n'
            "[tool.poetry.group.lint.dependencies]\n"
            'mypy = "^1.10"\n'
            "[tool.poetry.group.test.dependencies]\n"
            'pytest = { version = "^8", optional = true }\n'
        )

        deps = PyProjectTomlParser().parse(pyproject)

        assert deps == [
            Dependency("requests", "^2.28"),
            Dependency("mypy", "^1.10", {"group": "lint"}),
            Dependency("pytest", "^8", {"group": "test"}),
        ]

    def test_pep508_spec_excludes_package_name(self, tmp_path: Path) -> None:
        # requirements.txt stored `==3.0` while pyproject stored the whole
        # `flask==3.0` line as the version (#3034).
        pyproject = tmp_path / "pyproject.toml"
        pyproject.write_text(
            "[project]\n"
            'dependencies = ["uvicorn[standard]>=0.20", "flask"]\n'
            "[project.optional-dependencies]\n"
            'cli = ["click>=8"]\n'
        )

        deps = PyProjectTomlParser().parse(pyproject)

        assert deps == [
            Dependency("uvicorn", ">=0.20"),
            Dependency("flask", ""),
            Dependency("click", ">=8", {"group": "cli"}),
        ]


class TestRequirementsTxtParser:
    def test_option_lines_ignored(self, tmp_path: Path) -> None:
        req_file = tmp_path / "requirements.txt"
        req_file.write_text(
            "-r missing.txt\n-e ./mypackage\nflask>=2.0\n--index-url url\n"
        )
        parser = RequirementsTxtParser()
        deps = parser.parse(req_file)

        assert len(deps) == 1
        assert deps[0].name == "flask"

    def test_include_lines_followed(self, tmp_path: Path) -> None:
        # `-r requirements/base.txt` was skipped with every other option line,
        # so the packages pinned in the included file were missing (#3034).
        (tmp_path / "requirements").mkdir()
        (tmp_path / "requirements" / "base.txt").write_text(
            "-r ../requirements.txt\nsqlalchemy==2.0\n"
        )
        (tmp_path / "requirements" / "dev.txt").write_text("black==24.1\n")
        req_file = tmp_path / "requirements.txt"
        req_file.write_text(
            "-r requirements/base.txt\n--requirement=requirements/dev.txt\nflask==3.0\n"
        )

        deps = RequirementsTxtParser().parse(req_file)

        # base.txt includes requirements.txt back; the cycle reads each once.
        assert deps == [
            Dependency("sqlalchemy", "==2.0"),
            Dependency("black", "==24.1"),
            Dependency("flask", "==3.0"),
        ]

    @pytest.mark.parametrize(
        "line",
        [
            "-r pins.in # shared pins",
            "-r\tpins.in",
            "-rpins.in",
            "--requirement pins.in",
            "--requirement=pins.in  # shared pins",
            '-r "pins.in"',
        ],
    )
    def test_include_spellings(self, tmp_path: Path, line: str) -> None:
        (tmp_path / "pins.in").write_text("redis==5.0  # cache\n")
        req_file = tmp_path / "requirements.txt"
        req_file.write_text(f"{line}\n")

        assert RequirementsTxtParser().parse(req_file) == [Dependency("redis", "==5.0")]

    def test_a_hash_inside_a_name_starts_no_comment(self, tmp_path: Path) -> None:
        (tmp_path / "pins#1.txt").write_text("redis==5.0\n")
        req_file = tmp_path / "requirements.txt"
        req_file.write_text("-r pins#1.txt\n")

        assert RequirementsTxtParser().parse(req_file) == [Dependency("redis", "==5.0")]

    def test_includes_stay_inside_the_repository(self, tmp_path: Path) -> None:
        repo = tmp_path / "repo"
        (repo / "app").mkdir(parents=True)
        outside = tmp_path / "secrets.txt"
        outside.write_text("token==hunter2\n")
        (repo / "shared.txt").write_text("redis==5.0\n")
        lines = ["-r ../shared.txt", "-r ../../secrets.txt", f"-r {outside.as_posix()}"]
        try:
            (repo / "app" / "link.txt").symlink_to(outside)
            (repo / "app" / "kept.txt").symlink_to(repo / "app" / "more.txt")
        except OSError:
            pass
        else:
            (repo / "app" / "more.txt").write_text("flask==3.0\n")
            lines += ["-r link.txt", "-r kept.txt"]
        req_file = repo / "app" / "requirements.txt"
        req_file.write_text("\n".join([*lines, "black==24.1"]) + "\n")

        names = {d.name for d in read_manifest(req_file, repo).dependencies}

        assert "token" not in names
        assert {"redis", "black"} <= names
        assert ("flask" in names) == ("-r kept.txt" in lines)

    @pytest.mark.parametrize(
        "included", ["bad.txt", "long" * 100, "nul\0.txt", '"open', "."]
    )
    def test_an_unreadable_include_costs_only_itself(
        self, tmp_path: Path, included: str
    ) -> None:
        (tmp_path / "bad.txt").write_bytes(b"\xff\xfe\x00")
        req_file = tmp_path / "requirements.txt"
        req_file.write_text(f"-r {included}\nflask==3.0\n")

        manifest = read_manifest(req_file)

        assert manifest.dependencies == [Dependency("flask", "==3.0")]
        assert manifest.unparsable is None

    def test_prose_and_locations_name_no_package(self, tmp_path: Path) -> None:
        # `docs/system-requirements.txt` is read as a manifest by its name.
        req_file = tmp_path / "system-requirements.txt"
        req_file.write_text(
            "Python 3.8 or later\n"
            "git+https://github.com/pallets/flask.git\n"
            "https://example.com/a-1.0-py3-none-any.whl\n"
            "./vendored/package\n"
            "requests (>=2.28)\n"
            "numpy ; python_version > '3'\n"
            "pip @ https://github.com/pypa/pip/archive/1.zip#sha1=ab\n"
            "cryptography==43.0 \\\n"
            "    --hash=sha256:ab\n"
        )

        assert RequirementsTxtParser().parse(req_file) == [
            Dependency("requests", "(>=2.28)"),
            Dependency("numpy", "; python_version > '3'"),
            Dependency("pip", "@ https://github.com/pypa/pip/archive/1.zip#sha1=ab"),
            Dependency("cryptography", "==43.0 \\"),
        ]


class TestPackageJsonParser:
    def test_optional_dependencies(self, tmp_path: Path) -> None:
        # `optionalDependencies` (fsevents on macOS) was never read (#3034).
        pkg_json = tmp_path / "package.json"
        pkg_json.write_text(
            json.dumps(
                {
                    "dependencies": {"react": "^18.0.0"},
                    "optionalDependencies": {"fsevents": "^2.3.0"},
                }
            )
        )

        deps = PackageJsonParser().parse(pkg_json)

        assert deps == [
            Dependency("react", "^18.0.0"),
            Dependency("fsevents", "^2.3.0"),
        ]


class TestCargoTomlParser:
    def test_build_and_target_dependencies(self, tmp_path: Path) -> None:
        # `[build-dependencies]` and the per-platform `[target.'cfg(...)']`
        # tables, in both their forms, were never read (#3034).
        cargo = tmp_path / "Cargo.toml"
        cargo.write_text(
            "[package]\n"
            'name = "rs"\n'
            "[dependencies]\n"
            'serde = "1"\n'
            "[build-dependencies]\n"
            'cc = "1.0"\n'
            "[target.'cfg(unix)'.dependencies]\n"
            'libc = "0.2"\n'
            "[target.'cfg(windows)'.dependencies.windows-sys]\n"
            'version = "0.52"\n'
            "[target.'cfg(windows)'.dev-dependencies]\n"
            'winapi = "0.3"\n'
        )

        deps = CargoTomlParser().parse(cargo)

        assert deps == [
            Dependency("serde", "1"),
            Dependency("cc", "1.0"),
            Dependency("libc", "0.2", {"group": "cfg(unix)"}),
            Dependency("windows-sys", "0.52", {"group": "cfg(windows)"}),
            Dependency("winapi", "0.3", {"group": "cfg(windows)"}),
        ]


class TestParseDependencies:
    @pytest.mark.parametrize(
        "relative",
        [
            "requirements-dev.txt",
            "dev-requirements.txt",
            "requirements_test.txt",
            "requirements/base.txt",
        ],
    )
    def test_requirements_variants(self, tmp_path: Path, relative: str) -> None:
        # Only the file named exactly `requirements.txt` was a manifest, so
        # every `requirements-dev.txt` or `requirements/*.txt` was never
        # parsed (#3034).
        req = tmp_path / relative
        req.parent.mkdir(parents=True, exist_ok=True)
        req.write_text("black==24.1\n")

        assert is_requirements_manifest(req)
        assert parse_dependencies(req) == [Dependency("black", "==24.1")]

    @pytest.mark.parametrize("relative", ["notes.txt", "docs/requirements.md"])
    def test_not_a_requirements_file(self, tmp_path: Path, relative: str) -> None:
        path = tmp_path / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("black==24.1\n")

        assert not is_requirements_manifest(path)
        assert parse_dependencies(path) == []
