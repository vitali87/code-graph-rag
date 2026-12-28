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


def discover(root: Path, paths: Sequence[tuple[Path, str]]) -> Plan:
    eligible = {key for _, key in paths}
    plan = Plan()
    charts = {
        posixpath.dirname(p) or "."
        for p in eligible
        if posixpath.basename(p) == "Chart.yaml"
    }
    envs: dict[str, dict[str, Config]] = {}
    defaults: dict[str, dict[str, Config]] = {}
    manifests: list[Manifest] = []
    templates: dict[str, list[Manifest]] = defaultdict(list)
    values: dict[str, dict[str, Config]] = {}
    with closing(ProjectFiles(root)) as source:

        def read(path: str) -> str:
            if path not in eligible:
                return ""
            try:
                with source.open_bytes(root.resolve() / path, resolve=False) as stream:
                    data = stream.read(_MAX_BYTES + 1)
                return data.decode("utf-8-sig") if len(data) <= _MAX_BYTES else ""
            except (OSError, UnicodeDecodeError):
                return ""

        def read_env(path: str) -> dict[str, Config]:
            if path not in envs:
                content = read(path)
                envs[path] = dotenv(plan, path, content) if content else {}
            return envs[path]

        for path in sorted(eligible):
            base = posixpath.basename(path)
            if base.startswith(".env.") or base.endswith(".env"):
                read_env(path)
            elif settings.DOCKERFILE.fullmatch(base):
                defaults[path] = settings.dockerfile(plan, path, read(path))
            elif path.endswith(_EXTENSIONS) or base in _KUSTOMIZE:
                chart = _chart(path, charts) if charts else ""
                source_text = read(path)
                if chart and base in ("values.yaml", "values.yml"):
                    values[chart] = settings.values(plan, chart, path, source_text)
                elif chart and "templates" in PurePosixPath(path).parts:
                    templates[chart].extend(settings.templates(path, source_text))
                elif path.startswith(".github/workflows/"):
                    for workflow in documents(path, source_text):
                        settings.workflow(plan, workflow)
                elif (
                    base in _KUSTOMIZE
                    or "apiVersion" in source_text
                    or "services:" in source_text
                ):
                    manifests.extend(documents(path, source_text))
        seen = {m.path for m in manifests}
        for manifest in manifests:
            if posixpath.basename(manifest.path) not in _KUSTOMIZE:
                continue
            for item in items(manifest.data.get("resources")):
                path = relative(manifest.path, text(item))
                if path and path not in seen and path in eligible:
                    seen.add(path)
                    manifests.extend(documents(path, read(path)))
        for manifest in manifests:
            compose(plan, manifest, read_env, defaults)
    kubernetes(plan, manifests)
    for chart, entries in templates.items():
        kubernetes(plan, entries, chart=chart, values=values.get(chart))
    return plan
