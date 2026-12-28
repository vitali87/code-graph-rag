"""Only read files in the same eligible file set as the code index."""

import posixpath
from collections import defaultdict
from collections.abc import Sequence
from contextlib import closing
from pathlib import Path, PurePosixPath

from ..secure_files import ProjectFiles
from . import settings
from .compose import compose, dotenv
from .facts import Config, Plan, relative
from .kubernetes import kubernetes
from .manifest import Manifest, documents, items, text

_MAX_BYTES = 2 * 1024 * 1024
_KUSTOMIZE = {"kustomization.yaml", "kustomization.yml", "Kustomization"}
_EXTENSIONS = (".yaml", ".yml")


def _chart(path: str, charts: set[str]) -> str:
    for parent in PurePosixPath(path).parents:
        if parent.as_posix() in charts:
            return parent.as_posix()
    return ""


class _Files:
    """The deployment files of one project, read as `discover` meets them."""

    def __init__(self, root: Path, source: ProjectFiles, eligible: set[str]) -> None:
        self.root = root.resolve()
        self.source = source
        self.eligible = eligible
        self.plan = Plan()
        self.charts = {
            posixpath.dirname(p) or "."
            for p in eligible
            if posixpath.basename(p) == "Chart.yaml"
        }
        self.envs: dict[str, dict[str, Config]] = {}
        self.defaults: dict[str, settings.Stages] = {}
        self.manifests: list[Manifest] = []
        self.templates: dict[str, list[Manifest]] = defaultdict(list)
        self.values: dict[str, dict[str, Config]] = {}

    def read(self, path: str) -> str:
        if path not in self.eligible:
            return ""
        try:
            with self.source.open_bytes(self.root / path, resolve=False) as stream:
                data = stream.read(_MAX_BYTES + 1)
            return data.decode("utf-8-sig") if len(data) <= _MAX_BYTES else ""
        except (OSError, UnicodeDecodeError):
            return ""

    def read_env(self, path: str) -> dict[str, Config]:
        if path not in self.envs:
            content = self.read(path)
            self.envs[path] = dotenv(self.plan, path, content) if content else {}
        return self.envs[path]

    def add(self, path: str) -> None:
        base = posixpath.basename(path)
        if base.startswith(".env.") or base.endswith(".env"):
            self.read_env(path)
        elif settings.DOCKERFILE.fullmatch(base):
            self.defaults[path] = settings.dockerfile(self.plan, path, self.read(path))
        elif path.endswith(_EXTENSIONS) or base in _KUSTOMIZE:
            self._yaml(path, base)

    def _yaml(self, path: str, base: str) -> None:
        chart = _chart(path, self.charts) if self.charts else ""
        content = self.read(path)
        if chart and base in ("values.yaml", "values.yml"):
            self.values[chart] = settings.values(self.plan, chart, path, content)
        elif chart and "templates" in PurePosixPath(path).parts:
            self.templates[chart].extend(settings.templates(path, content))
        elif path.startswith(".github/workflows/"):
            for workflow in documents(path, content):
                settings.workflow(self.plan, workflow)
        elif base in _KUSTOMIZE or "apiVersion" in content or "services:" in content:
            self.manifests.extend(documents(path, content))

    def add_kustomized(self) -> None:
        """The files a kustomization lists, whatever their extension. The list
        grows as they are read, since one can be a kustomization itself."""
        seen = {m.path for m in self.manifests}
        for manifest in self.manifests:
            if posixpath.basename(manifest.path) not in _KUSTOMIZE:
                continue
            for item in items(manifest.data.get("resources")):
                path = relative(manifest.path, text(item))
                if path and path not in seen and path in self.eligible:
                    seen.add(path)
                    self.manifests.extend(documents(path, self.read(path)))


def discover(root: Path, paths: Sequence[tuple[Path, str]]) -> Plan:
    with closing(ProjectFiles(root)) as source:
        files = _Files(root, source, {key for _, key in paths})
        for path in sorted(files.eligible):
            files.add(path)
        files.add_kustomized()
        for manifest in files.manifests:
            compose(files.plan, manifest, files.read_env, files.defaults)
    kubernetes(files.plan, files.manifests)
    for chart, entries in files.templates.items():
        kubernetes(files.plan, entries, chart=chart, values=files.values.get(chart))
    return files.plan
