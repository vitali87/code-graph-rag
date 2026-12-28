"""Build, Helm and CI declarations. Retain key names and source spans only."""

import posixpath
import re
import shlex
from collections.abc import Iterator

from .facts import DYNAMIC, Config, Kind, Plan, Source, name
from .manifest import (
    Document,
    Manifest,
    documents,
    line_of,
    mapping,
    named_rows,
)

_TEMPLATE = re.compile(r"\{\{([^{}\n]+)\}\}")
_VALUE = re.compile(
    r"\.Values\.([a-zA-Z_][\w.-]*)(?:\s*\|\s*(?:quote|squote|toString))?"
)
_CONTROL = re.compile(
    r"^\s*\{\{-?\s*(?:if|else|end|with|range|include|toYaml|/[*])\b.*\}\}\s*$"
)
# What each stage of a Dockerfile sets, by the stage's name.
type Stages = dict[str, dict[str, Config]]
VALUE_PREFIX = "<values:"
DOCKERFILE = re.compile(
    r"(?:Dockerfile|Containerfile)(?:[.-].+)?|.+\.Dockerfile", re.IGNORECASE
)


def _instructions(source: str) -> Iterator[tuple[int, list[str]]]:
    pending: list[str] = []
    first = 1
    for number, line in enumerate(source.splitlines(), 1):
        part = line.strip()
        if not part or part.startswith("#"):
            continue
        if not pending:
            first = number
        pending.append(part.removesuffix("\\"))
        if part.endswith("\\"):
            continue
        statement = " ".join(pending)
        pending.clear()
        if not statement.strip() or statement.split(maxsplit=1)[0].upper() not in (
            "FROM",
            "ARG",
            "ENV",
        ):
            continue
        try:
            yield first, shlex.split(statement)
        except ValueError:
            continue


def _assignments(command: str, words: list[str]) -> list[str]:
    if command == "ENV" and "=" not in words[0]:
        return [words[0] + "=" + " ".join(words[1:])]
    return words


def dockerfile(plan: Plan, path: str, source: str) -> Stages:
    """What each stage sets, by its name and its number, and under "" what the
    last one does: the stage a build takes unless it names another."""
    env = plan.environment(Source.DOCKERFILE, path, path)
    stages: Stages = {}
    defaults: dict[str, Config] = {}
    number = 0
    for line, words in _instructions(source):
        if len(words) < 2:
            continue
        command = words[0].upper()
        if command == "FROM":
            base = next((w for w in words[1:] if not w.startswith("--")), "")
            defaults = stages.get(base.lower(), {}).copy()
            stages[str(number)] = defaults
            number += 1
            if len(words) > 3 and words[-2].upper() == "AS":
                stages[words[-1].lower()] = defaults
            continue
        for entry in _assignments(command, words[1:]):
            key, _, value = entry.partition("=")
            key = name(key)
            declaration = Config(
                env, key, Kind.DOCKERFILE, path, line, bool(value), command
            )
            if command == "ARG":
                plan.keys.add(declaration)
            else:
                defaults[key] = declaration
    plan.keys.update(defaults.values())
    stages[""] = defaults
    return stages


def workflow(plan: Plan, manifest: Manifest) -> None:
    path, doc, _ = manifest
    common = mapping(doc.get("env"))
    workflow = posixpath.basename(path)
    for key, job in mapping(doc.get("jobs")).items():
        row = mapping(job)
        environment = plan.environment(
            Source.CI, f"{workflow}/{name(key)}", path, line_of(key)
        )
        effective = common | mapping(row.get("env"))
        for variable, value in effective.items():
            plan.keys.add(
                Config(
                    environment,
                    name(variable),
                    Kind.CI,
                    path,
                    line_of(variable),
                    bool(value),
                    "job",
                )
            )
        for i, step in enumerate(named_rows(row.get("steps")), 1):
            for variable, value in mapping(step.get("env")).items():
                plan.keys.add(
                    Config(
                        environment,
                        name(variable),
                        Kind.CI,
                        path,
                        line_of(variable),
                        bool(value),
                        f"step/{i}",
                    )
                )


def values(plan: Plan, chart: str, path: str, source: str) -> dict[str, Config]:
    result: dict[str, Config] = {}
    env = plan.environment(Source.HELM, chart, path)

    def descend(row: Document, prefix: str) -> None:
        for field, value in row.items():
            key = prefix + field
            if isinstance(value, dict):
                descend(value, key + ".")
            elif not isinstance(value, list):
                result[key] = Config(
                    env, name(key), Kind.HELM_VALUE, path, line_of(field), bool(value)
                )

    for manifest in documents(path, source):
        descend(manifest.data, "")
    plan.keys.update(result.values())
    return result


def templates(path: str, source: str) -> list[Manifest]:
    # Replace an expression by its field path, never by the configured value.
    def placeholder(token: re.Match[str]) -> str:
        # `{{-` and `-}}` trim the text around the expression.
        written = token[1].removeprefix("-").removesuffix("-").strip()
        match = _VALUE.fullmatch(written)
        return f"{VALUE_PREFIX}{match[1]}>" if match else DYNAMIC

    rows = [
        "" if _CONTROL.fullmatch(line) else _TEMPLATE.sub(placeholder, line)
        for line in source.splitlines()
    ]
    return documents(path, "\n".join(rows))
