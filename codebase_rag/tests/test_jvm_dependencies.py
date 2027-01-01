from __future__ import annotations

from collections.abc import Callable, Mapping
from math import inf
from pathlib import Path
from unittest.mock import MagicMock

import pytest

from codebase_rag.models import Dependency
from codebase_rag.parsers.dependency_parser import parse_dependencies, read_manifest
from codebase_rag.parsers.jvm_manifests import ParsedBuildFiles, catalog, maven
from codebase_rag.tests.conftest import get_relationships, run_updater
from codebase_rag.tests.time_bounds import cpu_time


def _write(path: Path, content: str) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(content, encoding="utf-8-sig")
    return path


def _edges(root: Path) -> set[tuple[str, str, str]]:
    ingestor = MagicMock()
    run_updater(root, ingestor)
    return {
        (call.args[2][2], props.get("version_spec", ""), props["group"])
        for call in get_relationships(ingestor, "DEPENDS_ON_EXTERNAL")
        if (props := call.kwargs["properties"]) is not None
    }


_PARENT = """\
<project xmlns="http://maven.apache.org/POM/4.0.0">
  <groupId>example</groupId><artifactId>base</artifactId><version>3</version>
  <properties><v>4.13.2</v><junit.version>${v}</junit.version></properties>
  <dependencyManagement><dependencies>
    <dependency><groupId>junit</groupId><artifactId>junit</artifactId>
      <version>${junit.version}</version><scope>test</scope></dependency>
    <dependency><groupId>unused</groupId><artifactId>managed</artifactId></dependency>
  </dependencies></dependencyManagement>
</project>
"""

_CHILD = """\
<project>
  <parent><groupId>example</groupId><artifactId>base</artifactId><version>3</version></parent>
  <artifactId>child</artifactId>
  <dependencies>
    <dependency><groupId>junit</groupId><artifactId>junit</artifactId></dependency>
    <dependency><groupId>a</groupId><artifactId>b</artifactId>
      <version>${project.version}</version></dependency>
    <dependency><groupId>g</groupId><artifactId>managed-elsewhere</artifactId>
      <version>${unknown}</version><scope>provided</scope></dependency>
  </dependencies>
</project>
"""


def test_maven_inherits_properties_and_managed_versions(temp_repo: Path) -> None:
    _write(temp_repo / "pom.xml", _PARENT)
    _write(temp_repo / "child/pom.xml", _CHILD)
    assert _edges(temp_repo) == {
        ("junit:junit", "4.13.2", "test"),
        ("a:b", "3", "compile"),
        ("g:managed-elsewhere", "", "provided"),
    }


def test_only_declared_plugin_dependencies_count(tmp_path: Path) -> None:
    path = _write(
        tmp_path / "pom.xml",
        """\
<project><build><plugins><plugin>
  <artifactId>tool</artifactId>
  <configuration><oldVersion><dependency>
    <groupId>not</groupId><artifactId>installed</artifactId>
  </dependency></oldVersion></configuration>
  <dependencies><dependency>
    <groupId>tools</groupId><artifactId>driver</artifactId><version>1</version>
  </dependency></dependencies>
</plugin></plugins></build></project>
""",
    )
    assert parse_dependencies(path) == [
        Dependency("tools:driver", "1", {"group": "plugin"})
    ]


@pytest.mark.parametrize(
    "body",
    [
        "<project><dependency>",
        '<!DOCTYPE project [<!ENTITY dep "bad">]><project>&dep;</project>',
    ],
)
def test_invalid_maven_content_is_reported(tmp_path: Path, body: str) -> None:
    result = read_manifest(_write(tmp_path / "pom.xml", body))
    assert result.dependencies == []
    assert result.unparsable


_CATALOG = """\
[versions]
kotlin = "2.4.20"
[libraries]
kotlin-reflect = { module = "org.jetbrains.kotlin:kotlin-reflect", version.ref = "kotlin" }
support_test = { group = "test", name = "support", version = "3" }
ignored = "not:used:1"
mock = "test:mock:2"
[bundles]
tests = ["mock", "support_test"]
"""


def test_catalog_only_records_referenced_libraries_and_bundles(temp_repo: Path) -> None:
    _write(temp_repo / "gradle/libs.versions.toml", _CATALOG)
    _write(
        temp_repo / "app/build.gradle.kts",
        """\
plugins { alias(libs.plugins.ignored) }
kotlin {
  sourceSets {
    commonMain.dependencies {
      implementation(libs.kotlin.reflect)
      implementation(project(":tools"))
    }
    jvmTest.dependencies { implementation(libs.bundles.tests) }
  }
}
""",
    )
    assert _edges(temp_repo) == {
        ("org.jetbrains.kotlin:kotlin-reflect", "2.4.20", "implementation"),
        ("test:mock", "2", "implementation"),
        ("test:support", "3", "implementation"),
    }


@pytest.mark.parametrize("name", ["build.gradle", "build.gradle.kts"])
def test_gradle_static_notation_and_decoys(tmp_path: Path, name: str) -> None:
    build = _write(
        tmp_path / name,
        """\
val sample = "implementation('not:real:1')"
repositories { url("https://example.invalid") }
dependencies {
    // implementation("not:used:3")
    api("lib:api:1.1")
    implementation(platform("g:bom:4"))
    testImplementation("g:tool:${somePlugin.version}")
    /* runtimeOnly("not:used:4") */
    compileOnly("g:from-bom")
    implementation(project(":local"))
}
""",
    )
    assert parse_dependencies(build) == [
        Dependency("lib:api", "1.1", {"group": "api"}),
        Dependency("g:bom", "4", {"group": "implementation"}),
        Dependency("g:tool", "", {"group": "testImplementation"}),
        Dependency("g:from-bom", "", {"group": "compileOnly"}),
    ]


def test_gradle_groovy_string_and_map(tmp_path: Path) -> None:
    build = _write(
        tmp_path / "build.gradle",
        """\
dependencies {
  api 'g:lib:2'
  testImplementation group: 'g', name: 'lib', version: '3'
}""",
    )
    assert parse_dependencies(build) == [
        Dependency("g:lib", "2", {"group": "api"}),
        Dependency("g:lib", "3", {"group": "testImplementation"}),
    ]


def test_sbt_library_dependencies_only(tmp_path: Path) -> None:
    build = _write(
        tmp_path / "build.sbt",
        """\
val v = "2.2"
val unused = "ignored" % "name" % "1"
libraryDependencies += "g" %% "alpha" % v
libraryDependencies ++= Seq(
  "g" % "beta" % "3" % Test,
  // "ignored" % "comment" % "1",
  "g" %%% "cross" % pluginVersion % "provided"
)
addSbtPlugin("ignored" % "plugin" % "1")
""",
    )
    assert parse_dependencies(build) == [
        Dependency("g:alpha", "2.2", {"group": "compile"}),
        Dependency("g:beta", "3", {"group": "test"}),
        Dependency("g:cross", "", {"group": "provided"}),
    ]


def test_parent_search_is_bounded_and_opt_out_is_respected(tmp_path: Path) -> None:
    root = tmp_path / "repo"
    _write(tmp_path / "pom.xml", _PARENT)
    child = _write(root / "pom.xml", _CHILD)
    assert read_manifest(child, repo_path=root).dependencies[0].spec == ""
    child = _write(root / "app/pom.xml", _CHILD)
    _write(root / "pom.xml", _PARENT)
    assert read_manifest(child, repo_path=root).dependencies[0].spec == "4.13.2"
    child.write_text(_CHILD.replace("</parent>", "<relativePath/></parent>"))
    assert read_manifest(child, repo_path=root).dependencies[0].spec == ""


def test_cyclic_properties_and_parent_leave_other_entries_intact(
    tmp_path: Path,
) -> None:
    path = _write(
        tmp_path / "pom.xml",
        _CHILD.replace("</parent>", "<relativePath>pom.xml</relativePath></parent>")
        .replace("base", "child")
        .replace(
            "<dependencies>", "<properties><v>${v}${v}</v></properties><dependencies>"
        )
        .replace("${unknown}", "${v}"),
    )
    assert parse_dependencies(path) == [
        Dependency("junit:junit", "", {"group": "compile"}),
        Dependency("a:b", "3", {"group": "compile"}),
        Dependency("g:managed-elsewhere", "", {"group": "provided"}),
    ]


def test_bad_or_excluded_catalog_does_not_drop_inline_coordinates(
    tmp_path: Path,
) -> None:
    build = _write(
        tmp_path / "app/build.gradle.kts",
        """\
dependencies { api(libs.kotlin.reflect); implementation("g:x:3") }
""",
    )
    catalog = _write(tmp_path / "gradle/libs.versions.toml", "[unfinished")
    direct = [Dependency("g:x", "3", {"group": "implementation"})]
    assert read_manifest(catalog).unparsable
    assert read_manifest(build, repo_path=tmp_path).dependencies == direct
    catalog.write_text(_CATALOG)
    assert (
        read_manifest(
            build, repo_path=tmp_path, exclude_paths=frozenset({"gradle"})
        ).dependencies
        == direct
    )


def test_catalog_lookup_never_follows_links(tmp_path: Path) -> None:
    root = tmp_path / "repo"
    build = _write(root / "build.gradle", "dependencies { api libs.mock }")
    other = _write(tmp_path / "outside/libs.versions.toml", _CATALOG)
    try:
        (root / "gradle").symlink_to(other.parent, target_is_directory=True)
    except OSError:
        pytest.skip("symlink creation unavailable")
    assert parse_dependencies(build) == []


def test_unrelated_parent_with_matching_artifact_is_ignored(tmp_path: Path) -> None:
    _write(tmp_path / "pom.xml", _PARENT.replace("example", "other"))
    child = _write(tmp_path / "app/pom.xml", _CHILD)
    assert read_manifest(child, repo_path=tmp_path).dependencies[0].spec == ""


def test_nested_catalog_uses_nearest_build_and_preserves_inline_specs(
    tmp_path: Path,
) -> None:
    _write(tmp_path / "gradle/libs.versions.toml", _CATALOG)
    _write(
        tmp_path / "nested/gradle/libs.versions.toml",
        _CATALOG.replace("2.4.20", "2.4.21"),
    )
    build = _write(
        tmp_path / "nested/app/build.gradle.kts",
        """
val ver = "8.0"
dependencies {
  api(libs.kotlin.reflect)
  add("integrationTestImplementation", "org:tests:$ver")
  implementation("org:artifact:1.0:classifier")
}
""",
    )
    assert read_manifest(build, repo_path=tmp_path).dependencies == [
        Dependency("org.jetbrains.kotlin:kotlin-reflect", "2.4.21", {"group": "api"}),
        Dependency("org:tests", "8.0", {"group": "integrationTestImplementation"}),
        Dependency("org:artifact", "1.0", {"group": "implementation"}),
    ]


def _gradle(
    tmp_path: Path, script: str, name: str = "build.gradle"
) -> list[Dependency]:
    return parse_dependencies(_write(tmp_path / name, script))


def _specs(dependencies: list[Dependency]) -> dict[str, str]:
    return {dep.name: dep.spec for dep in dependencies}


def test_shared_build_files_are_parsed_once_in_a_run(
    temp_repo: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    parsed: list[str] = []
    for module, reader in ((maven, "_project"), (catalog, "_read")):
        original = getattr(module, reader)

        def counted(path: Path, original: Callable = original) -> object:
            parsed.append(path.relative_to(temp_repo.absolute()).as_posix())
            return original(path)

        monkeypatch.setattr(module, reader, counted)
    _write(temp_repo / "pom.xml", _PARENT)
    _write(temp_repo / "gradle/libs.versions.toml", _CATALOG)
    for name in ("one", "two", "three"):
        _write(temp_repo / name / "pom.xml", _CHILD)
        _write(
            temp_repo / name / "build.gradle",
            "dependencies { api libs.mock }",
        )
    assert ("junit:junit", "4.13.2", "test") in _edges(temp_repo)
    assert sorted(parsed) == [
        "gradle/libs.versions.toml",
        "one/pom.xml",
        "pom.xml",
        "three/pom.xml",
        "two/pom.xml",
    ]


def test_a_shared_build_file_is_parsed_again_once_it_changes(tmp_path: Path) -> None:
    parsed = ParsedBuildFiles()
    parent = _write(tmp_path / "pom.xml", _PARENT)
    child = _write(tmp_path / "app/pom.xml", _CHILD)

    def spec() -> str:
        found = read_manifest(child, repo_path=tmp_path, parsed=parsed)
        return found.dependencies[0].spec

    assert spec() == "4.13.2"
    _write(parent, _PARENT.replace("4.13.2", "4.13.10"))
    assert spec() == "4.13.10"
    _write(parent, "<project><broken>")
    assert spec() == spec() == ""


def test_a_child_costs_nothing_per_entry_of_a_large_parent(tmp_path: Path) -> None:
    entry = (
        "<dependency><groupId>g{0}</groupId><artifactId>a</artifactId>"
        "<version>1</version></dependency>"
    )
    entries = "".join(entry.format(i) for i in range(4000))
    properties = "".join(f"<p{i}>1</p{i}>" for i in range(4000))
    _write(
        tmp_path / "pom.xml",
        _PARENT.replace("<v>", f"{properties}<v>").replace(
            "Management><dependencies>", f"Management><dependencies>{entries}"
        ),
    )
    child = _write(tmp_path / "app/pom.xml", _CHILD)
    parsed = ParsedBuildFiles()
    read_manifest(child, repo_path=tmp_path, parsed=parsed)
    resolved = 0
    original = maven._resolve

    def counted(value: str, properties: Mapping[str, str]) -> str:
        nonlocal resolved
        resolved += 1
        return original(value, properties)

    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(maven, "_resolve", counted)
        found = read_manifest(child, repo_path=tmp_path, parsed=parsed)
    assert found.dependencies[0].spec == "4.13.2"
    assert resolved < 100


def test_a_profile_resolves_its_own_properties(tmp_path: Path) -> None:
    pom = _write(
        tmp_path / "pom.xml",
        """\
<project>
  <properties><v>1</v></properties>
  <dependencies><dependency><groupId>g</groupId><artifactId>main</artifactId>
    <version>${v}</version></dependency></dependencies>
  <profiles>
    <profile>
      <properties><library.group>org.example</library.group><v>2</v></properties>
      <dependencies><dependency><groupId>${library.group}</groupId>
        <artifactId>lib</artifactId><version>${v}</version></dependency></dependencies>
    </profile>
    <profile>
      <dependencies><dependency><groupId>${library.group}</groupId>
        <artifactId>other</artifactId></dependency>
      <dependency><groupId>g</groupId><artifactId>last</artifactId>
        <version>${v}</version></dependency></dependencies>
    </profile>
  </profiles>
</project>
""",
    )
    assert _specs(parse_dependencies(pom)) == {
        "g:main": "1",
        "org.example:lib": "2",
        "g:last": "1",
    }


def test_managed_versions_are_told_apart_by_type_and_classifier(
    tmp_path: Path,
) -> None:
    dep = "<dependency><groupId>g</groupId><artifactId>{}</artifactId>{}</dependency>"
    managed = "".join(
        dep.format(name, extra)
        for name, extra in (
            ("lib", "<version>1</version>"),
            ("lib", "<type>test-jar</type><version>2</version>"),
            ("${name}", "<classifier>linux</classifier><version>3</version>"),
        )
    )
    declared = "".join(
        dep.format("lib", extra)
        for extra in (
            "",
            "<type>test-jar</type><scope>test</scope>",
            "<classifier>linux</classifier><scope>runtime</scope>",
            "<classifier>windows</classifier><scope>provided</scope>",
        )
    )
    pom = _write(
        tmp_path / "pom.xml",
        f"""\
<project><properties><name>lib</name></properties>
<dependencyManagement><dependencies>{managed}</dependencies></dependencyManagement>
<dependencies>{declared}</dependencies></project>
""",
    )
    assert parse_dependencies(pom) == [
        Dependency("g:lib", "1", {"group": "compile"}),
        Dependency("g:lib", "2", {"group": "test"}),
        Dependency("g:lib", "3", {"group": "runtime"}),
        Dependency("g:lib", "", {"group": "provided"}),
    ]


@pytest.mark.parametrize("relative", ["../parent.xml", "../base", "../base/pom.xml"])
def test_a_relative_path_names_a_parent_file_or_its_directory(
    tmp_path: Path, relative: str
) -> None:
    name = "parent.xml" if relative.endswith("parent.xml") else "base/pom.xml"
    _write(tmp_path / name, _PARENT)
    child = _write(
        tmp_path / "app/pom.xml",
        _CHILD.replace(
            "</parent>", f"<relativePath>{relative}</relativePath></parent>"
        ),
    )
    found = read_manifest(child, repo_path=tmp_path)
    assert found.dependencies[0].spec == "4.13.2"


@pytest.mark.parametrize(
    "script",
    [
        """val artifact = "core"
dependencies { implementation("org:$artifact:1") }
fun helper() { val artifact = "test" }""",
        """val artifact = "core"
fun helper(artifact: String): String { return "x:$artifact:2" }
dependencies { implementation("org:$artifact:1") }""",
        """val artifact: String = "core"
publish(artifact = "test")
other.artifact = "test"
if (artifact == "test") { println() }
dependencies { implementation("org:$artifact:1") }""",
        """ext { artifact = "core" }
dependencies { implementation("org:${artifact}:1") }""",
        """buildscript { ext.artifact = "core" }
subprojects { dependencies { implementation "org:$artifact:1" } }""",
        """def artifact = "core"
dependencies { implementation "org:" + artifact + ":1" }""",
    ],
)
def test_a_name_is_read_where_the_dependency_is_written(
    tmp_path: Path, script: str
) -> None:
    assert _specs(_gradle(tmp_path, script)) == {"org:core": "1"}


@pytest.mark.parametrize(
    "script",
    [
        'var ver = "1"\nif (next) { ver = "2" }\n{0}',
        'var ver = "1"\nver += "-SNAPSHOT"\n{0}',
        'val ver = "1." + minor\n{0}',
        'val ver = "1".trim()\n{0}',
        'val ver = property("v")\n{0}',
        'android { val ver = "1" }\n{0}',
        'val ver = "1"\nfor (ver in versions) {{ {0} }}',
        'val ver = "1"\nversions.forEach {{ ver -> {0} }}',
        'val ver = "1"\nfun add(ver: String) {{ {0} }}',
    ],
)
def test_an_uncertain_version_is_left_out(tmp_path: Path, script: str) -> None:
    use = 'dependencies { implementation("g:lib:$ver") }'
    script = script.replace("{{", "{").replace("}}", "}").replace("{0}", use)
    assert _specs(_gradle(tmp_path, script)) == {"g:lib": ""}


def test_conditional_dependencies_count_and_constraints_do_not(
    tmp_path: Path,
) -> None:
    script = """\
dependencies {
  if (enabled(1)) { implementation("g:a:1") } else { implementation("g:b:1") }
  if (other) { if (nested) { api("g:c:1") } }
  names.each { api("g:d:1") }
  constraints { if (enabled) { implementation("g:x:1") } }
  implementation("g:e:1") { api("g:y:1") }
}
if (enabled) { implementation("g:z:1") }
"""
    assert list(_specs(_gradle(tmp_path, script))) == [
        "g:a",
        "g:b",
        "g:c",
        "g:d",
        "g:e",
    ]


def test_gradle_map_fields_come_in_any_order_and_resolve_names(
    tmp_path: Path,
) -> None:
    script = """\
def ver = "2"
dependencies {
  implementation name: 'core', group: 'org.example', version: '1'
  api(version: "$ver", name: "api", group: "org.example")
  api group: "org.example", name: "core-$flavor", version: "$ver"
  api group: "org.example", name: "late", version: "$later", transitive: false
  api version: '1', name: 'alone'
}
"""
    assert _specs(_gradle(tmp_path, script)) == {
        "org.example:core": "1",
        "org.example:api": "2",
        "org.example:late": "",
    }


def test_part_of_an_expression_is_no_version(tmp_path: Path) -> None:
    script = """\
dependencies {
  implementation("g:partial:1." + minor)
  implementation("g:joined:1" + ".2")
  implementation("g:half" + rest)
  implementation('g:raw:$ver')
}
"""
    assert _specs(_gradle(tmp_path, script)) == {
        "g:partial": "",
        "g:joined": "1.2",
        "g:raw": "",
    }


def test_sbt_reads_parentheses_and_every_scope_of_a_version(tmp_path: Path) -> None:
    script = """\
libraryDependencies += ("g" %% "core" % "1" % Test)
libraryDependencies ++= Seq(
  ("g" % "listed" % v).exclude("x", "y"),
  ("g" % "outer" % "3") % Provided,
  "g" % "plain" % ("4"),
  "g" % "member" % Versions.member % Test,
  "g" % "made" % s"5.$minor" % Test,
  "g" % "local" % local
)
val v = "2"
def helper() = { val local = "wrong"; val v = "wrong" }
"""
    assert _gradle(tmp_path, script, "build.sbt") == [
        Dependency("g:core", "1", {"group": "test"}),
        Dependency("g:listed", "2", {"group": "compile"}),
        Dependency("g:outer", "3", {"group": "provided"}),
        Dependency("g:plain", "", {"group": "compile"}),
        Dependency("g:member", "", {"group": "test"}),
        Dependency("g:made", "", {"group": "test"}),
        Dependency("g:local", "", {"group": "compile"}),
    ]


@pytest.mark.parametrize(
    ("name", "piece"),
    [
        ("build.sbt", "libraryDependencies += Seq("),
        ("build.sbt", 'libraryDependencies += (("g" % "a" % '),
        ("build.gradle", "dependencies { if (x) { "),
        ("build.gradle", 'val a = "$a$a" + a + '),
        ("build.gradle", "fun f(a: "),
        ("build.gradle", "{ a, b, "),
        # A string nobody closes, full of escaped quotes.
        ("build.gradle", '\\"'),
        ("build.gradle", "\\'"),
    ],
)
def test_nested_scripts_are_read_in_linear_time(
    tmp_path: Path, name: str, piece: str
) -> None:
    # Eight short scripts against one of the same total length: Windows counts
    # processor time in steps of 1/64 s, and one short script reads in less.
    def seconds(count: int, reads: int) -> float:
        path = _write(tmp_path / name, piece * count)
        with cpu_time() as spent:
            for _ in range(reads):
                parse_dependencies(path)
            return spent()

    seconds(500, 1)
    short = long = inf
    # In turns, so that a busy stretch of the machine does not fall on one side
    # alone, and with more rounds when three were not enough. Reading in
    # quadratic time takes eight times as long however often it is measured.
    for done in range(1, 11):
        short = min(short, seconds(2_000, 8))
        long = min(long, seconds(16_000, 1))
        if done >= 3 and long < 3 * short + 0.05:
            break
    assert long < 3 * short + 0.05


@pytest.mark.parametrize("quote", ['"', "'"])
def test_an_unclosed_string_hides_only_its_own_line(tmp_path: Path, quote: str) -> None:
    path = _write(
        tmp_path / "build.gradle",
        f"dependencies {{\n"
        f"  implementation {quote}g:cut:1.0\n"
        f"  implementation {quote}g:escaped:1.0\\{quote}\n"
        f"  implementation {quote}g:whole:2{quote}\n"
        f"}}\n",
    )
    assert parse_dependencies(path) == [
        Dependency("g:whole", "2", {"group": "implementation"})
    ]
