from pathlib import Path

from ... import constants as cs
from ...models import Dependency
from .files import BuildFiles as BuildFiles
from .files import ParsedBuildFiles as ParsedBuildFiles
from .maven import maven_dependencies
from .scripts import script_dependencies


def read_jvm_dependencies(path: Path, files: BuildFiles) -> list[Dependency]:
    if path.name.lower() == cs.DEP_FILE_MAVEN:
        return maven_dependencies(path, files)
    return script_dependencies(path, files)
