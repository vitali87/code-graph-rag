"""Evaluate broker names, site pairs and unmatched topics on two pinned apps."""

import json
import shutil
import tempfile
from itertools import product
from pathlib import Path
from typing import Annotated, NamedTuple, TypedDict

import typer

from codebase_rag import constants as cs
from codebase_rag.capture import resolve_capture
from codebase_rag.graph_dialects import get_dialect
from codebase_rag.graph_updater import GraphUpdater
from codebase_rag.messaging.queries import Entry, Topics, dynamic
from codebase_rag.parser_loader import load_parsers
from codebase_rag.services.graph_service import MemgraphIngestor

from .indexing_bench import CorpusSpec, _ensure_corpus
from .score import _prf
from .types_defs import ScoreRow


class Sample(NamedTuple):
    pin: CorpusSpec
    projects: dict[str, str]
    publishers: dict[str, set[str]]
    consumers: dict[str, set[str]]


class Measurement(TypedDict):
    commit: str
    scores: list[ScoreRow]
    missed: dict[str, list[str]]
    extra: dict[str, list[str]]
    dead_false_positives: int
    matched_topics: int
    dead_false_positive_rate: float | None


# Manual labels are expression starts, including multiline builder chains.
_SPRING = Sample(
    CorpusSpec(
        "sample-spring-kafka-microservices",
        "https://github.com/piomin/sample-spring-kafka-microservices",
        "dd5586f826131b9bf3eedc801cdc15e958dc4f79",
        "",
    ),
    {name: f"{name}-service/src/main/java" for name in ("order", "payment", "stock")},
    {
        "kafka::orders": {
            "order/OrderApp.java:66",
            "order/OrderGeneratorService.java:32",
            "order/OrderController.java:47",
        },
        "kafka::payment-orders": {"payment/OrderManageService.java:36"},
        "kafka::stock-orders": {"stock/OrderManageService.java:36"},
    },
    {
        "kafka::orders": {
            "payment/PaymentApp.java:34",
            "stock/StockApp.java:33",
            "order/OrderApp.java:82",
        },
        "kafka::payment-orders": {"order/OrderApp.java:63"},
        "kafka::stock-orders": {"order/OrderApp.java:67"},
    },
)
_FLASK = Sample(
    CorpusSpec(
        "flask-celery-example",
        "https://github.com/miguelgrinberg/flask-celery-example",
        "76f785ebe6a049e873a8c28b4f25686b64c4fa55",
        "",
    ),
    {"flask": "."},
    {
        "celery::app.send_async_email": {"flask/app.py:81", "flask/app.py:85"},
        "celery::app.long_task": {"flask/app.py:93"},
    },
    {
        "celery::app.send_async_email": {"flask/app.py:34"},
        "celery::app.long_task": {"flask/app.py:45"},
    },
)


def _site(site: Entry) -> str:
    return f"{site.project}/{Path(site.path).name}:{site.line}"


def _measure(index: Topics, sample: Sample, projects: set[str]) -> Measurement:
    def labels(groups: dict[str, set[str]]) -> dict[str, set[str]]:
        result = {}
        for name, sites in groups.items():
            selected = {s for s in sites if s.partition("/")[0] in projects}
            if selected:
                result[name] = selected
        return result

    writers, readers = labels(sample.publishers), labels(sample.consumers)
    expected = writers.keys() | readers.keys()
    matched = writers.keys() & readers.keys()
    pairs = {
        f"{name} {p} -> {c}"
        for name in matched
        for p, c in product(writers[name], readers[name])
    }
    seen = {r["topic"] for project in projects for r in index.rows(project)}
    deliveries = {
        f"{topic} {_site(p)} -> {_site(c)}"
        for topic, senders in index.publishers.items()
        if not dynamic(topic)
        for p, c in product(senders, index.reads(topic))
    }
    dead = {r["topic"] for project in projects for r in index.rows(project, dead=True)}
    unmatched = expected - matched
    false_positives = len(dead - unmatched)
    result = Measurement(
        commit=sample.pin.commit,
        scores=[],
        missed={},
        extra={},
        dead_false_positives=false_positives,
        matched_topics=len(matched),
        dead_false_positive_rate=len(dead & matched) / len(matched)
        if matched
        else None,
    )
    for task, observed, truth in (
        ("topic", seen, expected),
        ("delivery", deliveries, pairs),
        ("dead", dead, unmatched),
    ):
        if score := _prf(sample.pin.name, task, observed, truth):
            result["scores"].append(score)
        result["missed"][task] = sorted(truth - observed)
        result["extra"][task] = sorted(observed - truth)
    return result


def measure(sample: Sample, cache: Path) -> dict[str, Measurement]:
    source = _ensure_corpus(sample.pin, cache)
    parsers, queries = load_parsers()
    language = (
        cs.SupportedLanguage.JAVA if sample is _SPRING else cs.SupportedLanguage.PYTHON
    )
    if language not in parsers:
        raise typer.BadParameter(
            f"Install the {language} grammar before scoring messaging."
        )
    with tempfile.TemporaryDirectory() as directory:
        root = Path(directory)
        with MemgraphIngestor(
            host="unused",
            port=0,
            dialect=get_dialect("sqlite"),
            sqlite_path=str(root / "graph.sqlite"),
        ) as db:
            for project, relative in sample.projects.items():
                code = source / relative
                path = root / project
                for file in (
                    sorted(code.rglob("*.java"))
                    if language == cs.SupportedLanguage.JAVA
                    else (code / "app.py",)
                ):
                    if file.is_symlink() or not file.resolve().is_relative_to(
                        source.resolve()
                    ):
                        raise ValueError(file)
                    target = path / file.relative_to(code)
                    target.parent.mkdir(parents=True, exist_ok=True)
                    shutil.copyfile(file, target)
                GraphUpdater(
                    ingestor=db,
                    repo_path=path,
                    project_name=project,
                    parsers=parsers,
                    queries=queries,
                    state_dir=root / "state" / project,
                    capture=resolve_capture(["+io"]),
                ).run(force=True)
            result = {
                "full": _measure(Topics(db.fetch_all), sample, set(sample.projects))
            }
            if len(sample.projects) > 1:
                # Real scopes with one end of a delivery missing provide
                # positive --dead labels even though the full app is paired.
                for name in sample.projects:
                    result[name] = _measure(
                        Topics(db.fetch_all, frozenset({name})), sample, {name}
                    )
            return result


def main(
    cache: Annotated[
        Path | None,
        typer.Option(help="Dedicated disposable cache for the two pinned checkouts."),
    ] = None,
) -> None:
    with tempfile.TemporaryDirectory() as directory:
        results = {
            sample.pin.name: measure(sample, cache or Path(directory))
            for sample in (_SPRING, _FLASK)
        }
    typer.echo(json.dumps(results, indent=2))


if __name__ == "__main__":
    typer.run(main)
