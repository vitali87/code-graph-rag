"""Score deployment links against two pinned multi-service checkouts."""

import json
import shutil
import tempfile
from pathlib import Path
from typing import Annotated, NamedTuple, TypedDict

import typer

from codebase_rag import constants as cs
from codebase_rag.capture import resolve_capture
from codebase_rag.deployment.inventory import Inventory
from codebase_rag.deployment.reports import Reports
from codebase_rag.graph_dialects import get_dialect
from codebase_rag.graph_updater import GraphUpdater
from codebase_rag.parser_loader import load_parsers
from codebase_rag.services.graph_service import MemgraphIngestor

from .indexing_bench import CorpusSpec, _ensure_corpus
from .score import _prf
from .types_defs import ScoreRow

type Evidence = tuple[str, str, str]


class Sample(NamedTuple):
    pin: CorpusSpec
    compose: str
    namespace: str
    sources: dict[str, str]
    definitions: set[Evidence]
    unresolved: set[Evidence]


class Measurement(TypedDict):
    commit: str
    scores: list[ScoreRow]
    unresolved_false_positive_rate: float
    missed: dict[str, list[Evidence]]
    extra: dict[str, list[Evidence]]


_PYTHON = Sample(
    CorpusSpec(
        "Kubernetes_demo",
        "https://github.com/BalaAnbalagan/Kubernetes_demo",
        "21a626cc9694306dc23ded5b67c652c765941924",
        "",
    ),
    "docker-compose.yaml",
    "fastapi-microservices",
    {
        f"{app}-service": f"services/{app}-service/main.py"
        for app in ("gateway", "string", "date", "security", "analytics")
    },
    {
        (path, "gateway-service", f"{key}_SERVICE_URL")
        for path in ("docker-compose.yaml", "k8s/gateway-service.yaml")
        for key in ("STRING", "DATE", "SECURITY", "ANALYTICS")
    },
    set(),
)
_JS = Sample(
    CorpusSpec(
        "cicd-microservices-k8s-demo",
        "https://github.com/jackpac2/cicd-microservices-k8s-demo",
        "f0edb2410f9725559e482efe57b1e8216ab53681",
        "",
    ),
    "docker-compose.yml",
    "microservices",
    {
        "api-service": "api-service/src/index.js",
        "auth-service": "auth-service/src/index.js",
        "frontend-service": "frontend-service/vite.config.js",
    },
    {
        (f"k8s/{app}-deployment.yaml", f"{app}-service", "PORT")
        for app in ("api", "auth")
    }
    | {
        ("k8s/auth-secret.yaml", f"{app}-service", "JWT_SECRET")
        for app in ("api", "auth")
    },
    {
        ("compose:default", f"{app}-service", key)
        for app in ("api", "auth")
        for key in ("PORT", "JWT_SECRET", f"{app.upper()}_SERVICE_PORT")
    }
    | {
        ("k8s:microservices", f"{app}-service", f"{app.upper()}_SERVICE_PORT")
        for app in ("api", "auth")
    },
)
_DEFINED = """
MATCH (k:ConfigKey)-[d:DEFINES_ENV]->(r:Resource {kind:'ENV'})
RETURN k.path AS path,d.project AS project,r.name AS variable
"""


def _hosts(sample: Sample) -> set[Evidence]:
    result: set[Evidence] = set()
    for service in sample.sources:
        result.add(("compose:default", service, service))
        for suffix in (
            "",
            f".{sample.namespace}",
            f".{sample.namespace}.svc",
            f".{sample.namespace}.svc.cluster.local",
        ):
            result.add((f"k8s:{sample.namespace}", service + suffix, service))
    return result


def _measure(db: MemgraphIngestor, sample: Sample) -> Measurement:
    inventory = Inventory(db.fetch_all)
    hosts = {
        (inventory.units[qn].environment, host, target)
        for qn, target in inventory.builds.items()
        for host in inventory.units[qn].hosts
    }
    defined = {
        (str(r["path"]), str(r["project"]), str(r["variable"]))
        for r in db.fetch_all(_DEFINED)
    }
    missing = {
        (row["environment"], row["project"], row["key"])
        for row in Reports(inventory, "infra").unresolved()
    }
    result = Measurement(
        commit=sample.pin.commit,
        scores=[],
        unresolved_false_positive_rate=len(missing - sample.unresolved)
        / len(sample.definitions),
        missed={},
        extra={},
    )
    for task, observed, expected in (
        ("DEFINES_ENV", defined, sample.definitions),
        ("hostname", hosts, _hosts(sample)),
        ("unresolved", missing, sample.unresolved),
    ):
        if row := _prf(sample.pin.name, task, observed, expected):
            result["scores"].append(row)
        result["missed"][task] = sorted(expected - observed)
        result["extra"][task] = sorted(observed - expected)
    return result


def measure(sample: Sample, cache: Path) -> Measurement:
    source = _ensure_corpus(sample.pin, cache)
    parsers, queries = load_parsers()
    if sample == _JS and cs.SupportedLanguage.JS not in parsers:
        raise typer.BadParameter(
            "Install the JavaScript grammar before scoring deployments."
        )
    with tempfile.TemporaryDirectory() as directory:
        root = Path(directory) / "infra"
        with MemgraphIngestor(
            host="unused",
            port=0,
            dialect=get_dialect("sqlite"),
            sqlite_path=str(root.parent / "graph.sqlite"),
        ) as db:

            def index(name: str, path: Path) -> None:
                GraphUpdater(
                    ingestor=db,
                    repo_path=path,
                    project_name=name,
                    parsers=parsers,
                    queries=queries,
                    state_dir=Path(directory) / "state" / name,
                    capture=resolve_capture(["+deployment", "+io"]),
                ).run(force=True)

            def copy(path: Path) -> None:
                target = root / path.relative_to(source)
                if path.is_symlink() or not path.resolve().is_relative_to(
                    source.resolve()
                ):
                    raise ValueError(path)
                target.parent.mkdir(parents=True, exist_ok=True)
                shutil.copyfile(path, target)

            copy(source / sample.compose)
            for manifest in sorted((source / "k8s").glob("*.yaml")):
                copy(manifest)
            # Index the manifests first, then each service as its own project.
            # This also tests relinking when code arrives after its deployment.
            index("infra", root)
            for project, path in sample.sources.items():
                copy(source / path)
                parts = Path(path).parts
                index(project, root.joinpath(*parts[: parts.index(project) + 1]))
            return _measure(db, sample)


def main(
    cache: Annotated[
        Path | None,
        typer.Option(help="Dedicated disposable cache for pinned checkouts."),
    ] = None,
) -> None:
    with tempfile.TemporaryDirectory() as directory:
        result = {
            sample.pin.name: measure(sample, cache or Path(directory))
            for sample in (_PYTHON, _JS)
        }
    typer.echo(json.dumps(result, indent=2))


if __name__ == "__main__":
    typer.run(main)
