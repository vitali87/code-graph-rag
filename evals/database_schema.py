"""Measure reads and writes against labelled source lines in two pinned services."""

from __future__ import annotations

import json
import shutil
import tempfile
import time
from pathlib import Path
from statistics import median
from typing import Annotated, NamedTuple, TypedDict

import typer

from codebase_rag import constants as cs
from codebase_rag.capture import resolve_capture
from codebase_rag.graph_dialects import get_dialect
from codebase_rag.graph_updater import GraphUpdater
from codebase_rag.parser_loader import load_parsers
from codebase_rag.services.graph_service import MemgraphIngestor

from .indexing_bench import CorpusSpec, _ensure_corpus
from .score import _prf
from .types_defs import ScoreRow


class Site(NamedTuple):
    path: str
    line: int
    column: str


class Sample(NamedTuple):
    pin: CorpusSpec
    language: cs.SupportedLanguage
    reads: set[Site]
    writes: set[Site]


class Report(TypedDict):
    name: str
    commit: str
    language: str
    files: int
    repeats: int
    default_s: float
    schema_s: float
    delta_pct: float
    scores: list[ScoreRow]
    missed: dict[str, list[Site]]
    extra: dict[str, list[Site]]


_BLOG = "blog/models.py"
_SERVICES = "backend/src/main/java/com/github/yildizmy/service/"
_DJANGO = Sample(
    CorpusSpec(
        "djangoproject.com",
        "https://github.com/django/djangoproject.com",
        "0c26fcc1ca92eca7fa629f97673a214060b7623a",
        "blog",
    ),
    cs.SupportedLanguage.PYTHON,
    {
        Site(_BLOG, line, f"blog_{col}")
        for col, lines in {
            "entries.pub_date": (39, 42, 229, 230, 231, 240, 246, 281),
            "entries.featured": (42,),
            "entries.is_active": (45, 240),
            "imageupload.uploaded_on": (162,),
            "imageupload.title": (162,),
            "imageupload.image": (169, 171, 174),
            "entries.headline": (225, 279),
            "entries.slug": (232,),
            "entries.author": (251, 282),
            "entries.content_format": (255, 256),
            "entries.summary": (255,),
            "entries.body": (256,),
            "entries.social_media_card_id": (291,),
            "event.date": (302, 305),
            "event.is_active": (339,),
            "event.pub_date": (339,),
        }.items()
        for line in lines
    },
    {
        Site(_BLOG, 255, "blog_entries.summary_html"),
        Site(_BLOG, 256, "blog_entries.body_html"),
    },
)


def _java(name: str, col: str, *lines: int) -> set[Site]:
    return {Site(f"{_SERVICES}{name}Service.java", line, col) for line in lines}


_SPRING = Sample(
    CorpusSpec(
        "pet-clinic",
        "https://github.com/yildizmy/pet-clinic",
        "24df86d10743445a745cbed88fe73789a317e189",
        "backend/src/main",
    ),
    cs.SupportedLanguage.JAVA,
    _java("Auth", "user.id", 81)
    | _java("Pet", "pet.type_id", 92, 93)
    | _java("Pet", "type.id", 92)
    | _java("Pet", "type.name", 93)
    | _java("Pet", "pet.id", 110, 128)
    | _java("Type", "type.id", 85, 104)
    | _java("Type", "type.name", 99)
    | _java("User", "user.id", 104, 127, 144),
    _java("Auth", "user.password", 76)
    | _java("Pet", "pet.type_id", 106, 124)
    | _java("Pet", "pet.user_id", 107, 125)
    | _java("User", "user.password", 100)
    | _java("User", "user.first_name", 123, 140)
    | _java("User", "user.last_name", 124, 141),
)
_QUERY = """
MATCH (f)-[r:READS_COLUMN|WRITES_COLUMN]->(c:Column)<-[:HAS_COLUMN]-(t:Table)
WHERE f.path IN $paths
RETURN type(r) AS action,f.path AS path,r.line AS line,t.name AS tbl,c.name AS col
"""


def measure(sample: Sample, cache: Path, repeats: int) -> Report:
    """Time fresh SQLite graphs in paired, alternating order after one warmup pair."""
    pin = sample.pin
    source = _ensure_corpus(pin, cache)
    parsers, queries = load_parsers()
    for language in (sample.language, cs.SupportedLanguage.SQL):
        if language not in parsers:
            raise typer.BadParameter(
                f"Install the {language} grammar before benchmarking."
            )
    paths = sorted({s.path for s in sample.reads | sample.writes})
    times: dict[bool, list[float]] = {False: [], True: []}
    observed: dict[str, set[Site]] = {}
    files = 0
    with tempfile.TemporaryDirectory() as directory:
        root = Path(directory) / pin.name
        for path in sorted(source.rglob("*")):
            if path.is_symlink() or path.suffix not in (".sql", ".py", ".java"):
                continue
            target = root / pin.subdir / path.relative_to(source)
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(path, target)
            files += 1
        if not all((root / path).is_file() for path in paths):
            raise ValueError(f"Missing a labelled file in {pin.name}")
        for i in range(repeats + 1):
            for enabled in (bool(i % 2), not bool(i % 2)):
                with MemgraphIngestor(
                    host="unused",
                    port=0,
                    dialect=get_dialect("sqlite"),
                    sqlite_path=str(root.parent / f"{i}-{enabled}.sqlite"),
                ) as db:
                    selection = resolve_capture(["+schema"] if enabled else [])
                    start = time.perf_counter()
                    GraphUpdater(
                        ingestor=db,
                        repo_path=root,
                        project_name=pin.name,
                        parsers=parsers,
                        queries=queries,
                        capture=selection,
                    ).run(force=True)
                    elapsed = time.perf_counter() - start
                    if i:
                        times[enabled].append(elapsed)
                    if enabled:
                        run: dict[str, set[Site]] = {}
                        for row in db.fetch_all(_QUERY, {"paths": paths}):
                            line = row["line"]
                            if not isinstance(line, int):
                                raise ValueError(str(row))
                            run.setdefault(str(row["action"]), set()).add(
                                Site(
                                    str(row["path"]), line, f"{row['tbl']}.{row['col']}"
                                )
                            )
                        if i and observed != run:
                            raise ValueError(
                                f"Non-deterministic column edges in {pin.name}"
                            )
                        observed = run
    baseline = median(times[False])
    schema = median(times[True])
    result = Report(
        name=pin.name,
        commit=pin.commit,
        language=sample.language,
        files=files,
        repeats=repeats,
        default_s=round(baseline, 4),
        schema_s=round(schema, 4),
        delta_pct=round(100 * (schema / baseline - 1), 2),
        scores=[],
        missed={},
        extra={},
    )
    for action, expected in (
        (cs.RelationshipType.READS_COLUMN, sample.reads),
        (cs.RelationshipType.WRITES_COLUMN, sample.writes),
    ):
        actual = observed.get(action, set())
        if row := _prf(pin.name, action, actual, expected):
            result["scores"].append(row)
        result["missed"][action] = sorted(expected - actual)
        result["extra"][action] = sorted(actual - expected)
    return result


def main(
    repeats: Annotated[
        int, typer.Option(min=1, help="Timed pairs per repository.")
    ] = 5,
    cache: Annotated[
        Path | None,
        typer.Option(
            help="Dedicated disposable corpus cache. The harness resets pinned checkouts here."
        ),
    ] = None,
) -> None:
    with tempfile.TemporaryDirectory() as default:
        reports = [
            measure(sample, cache or Path(default), repeats)
            for sample in (_DJANGO, _SPRING)
        ]
    typer.echo(json.dumps(reports, indent=2))


if __name__ == "__main__":
    typer.run(main)
