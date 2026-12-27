from __future__ import annotations

from pathlib import Path
from unittest.mock import MagicMock

import pytest

from codebase_rag.models import Dependency
from codebase_rag.parsers.dependency_parser import parse_dependencies, read_manifest
from codebase_rag.tests.conftest import get_relationships, run_updater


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
