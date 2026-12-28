"""The `cgr trace` command group: runtime call-trace ingestion."""

from __future__ import annotations

import sys
from pathlib import Path

import click
from loguru import logger

from .. import cli_help as ch
from .. import constants as cs


@click.group(
    help=ch.CMD_TRACE_GROUP,
    short_help=ch.CMD_TRACE_GROUP,
    epilog=ch.EPILOG_TRACE,
    no_args_is_help=True,
)
def cli() -> None:
    """Group callback: subcommands carry the behaviour."""


@cli.command(
    "ingest",
    help=ch.CMD_TRACE_INGEST,
    short_help=ch.CMD_TRACE_INGEST,
    epilog=ch.EXAMPLES_TRACE_INGEST,
)
@click.argument(
    "trace_file",
    type=click.Path(exists=True, dir_okay=False, path_type=Path),
)
@click.option(
    "--repo-path",
    type=click.Path(exists=True, file_okay=False, path_type=Path),
    required=True,
    help=ch.HELP_TRACE_REPO_PATH,
)
@click.option("--project-name", default=None, help=ch.HELP_TRACE_PROJECT_NAME)
def ingest_cmd(trace_file: Path, repo_path: Path, project_name: str | None) -> None:
    from ..cli_runtime import connect_memgraph
    from ..config import settings
    from ..utils.path_utils import derive_project_name
    from .ingest import ingest_trace
    from .records import TraceFormatError

    resolved_project = project_name or derive_project_name(repo_path)
    try:
        with connect_memgraph(batch_size=settings.resolve_batch_size(None)) as ingestor:
            summary = ingest_trace(
                trace_path=trace_file,
                ingestor=ingestor,
                repo_path=repo_path,
                project_name=resolved_project,
            )
    except TraceFormatError as e:
        logger.error(str(e))
        click.secho(str(e), fg="red", err=True)
        sys.exit(1)

    click.echo(
        f"records:          {summary.records}\n"
        f"edges written:    {summary.edges}\n"
        f"confirmed static: {summary.confirmed_static}\n"
        f"static missed:    {summary.static_missed}\n"
        f"unresolved:       {summary.unresolved}"
    )
    for reason, count in sorted(summary.resolution.unresolved.items()):
        click.echo(f"  unresolved[{reason}]: {count}")


class _ConvertUsageError(Exception):
    """A convert invocation missing an option the detected format requires."""


def _convert_for_language(
    profile_file: Path,
    repo_path: Path | None,
    resolved_output: Path,
    workload: str | None,
    language: str,
) -> int:
    """Convert with an explicit ``--language`` override, bypassing sniffing.

    Rust pprof profiles are gzipped protobufs indistinguishable from Go's by
    magic bytes, so an explicit override is the only way to select the Rust
    demangler.
    """
    from .. import constants as cs

    if language == cs.TRACE_LANGUAGE_RUST:
        from .rust_pprof import convert_rust_pprof

        return convert_rust_pprof(
            profile_file,
            repo_root=_require_repo(repo_path),
            output=resolved_output,
            workload=workload,
        )
    raise _ConvertUsageError(
        ch.ERR_TRACE_CONVERT_BAD_LANGUAGE.format(
            language=language, supported=cs.TRACE_LANGUAGE_RUST
        )
    )


def _require_repo(repo_path: Path | None) -> Path:
    """Return ``repo_path`` or raise the usage error when a format needs it."""
    if repo_path is None:
        raise _ConvertUsageError(ch.ERR_TRACE_CONVERT_NEEDS_REPO)
    return repo_path


def _parse_key_value(value: str, error_template: str) -> tuple[str, str]:
    """Split a ``KEY=VALUE`` option; a usage error when it lacks ``=`` or a key.

    An empty key (``=value``) would re-anchor every path or select no label, so
    it is rejected rather than silently matching everything.
    """
    key, sep, val = value.partition("=")
    if not sep or not key:
        raise _ConvertUsageError(error_template.format(value=value))
    return key, val


def _warn_commit_mismatch(commit: str | None, repo_path: Path) -> None:
    """Warn when the profiled binary's commit differs from the repo HEAD."""
    if commit is None:
        return
    import subprocess

    from .. import constants as cs
    from ..project_git import project_git

    try:
        command, env = project_git(repo_path, "rev-parse", "HEAD")
        result = subprocess.run(
            command,
            cwd=repo_path,
            env=env,
            capture_output=True,
            text=True,
            encoding=cs.ENCODING_UTF8,
            check=False,
        )
    except OSError:
        return
    head = result.stdout.strip()
    if head and not head.startswith(commit) and not commit.startswith(head):
        message = ch.MSG_TRACE_COMMIT_MISMATCH.format(profiled=commit, head=head)
        logger.warning(message)
        click.secho(message, fg="yellow", err=True)


def _convert_ebpf(
    profile_file: Path,
    repo_path: Path | None,
    resolved_output: Path,
    workload: str | None,
    language: str | None,
    path_map: tuple[str, ...],
    build_id: str | None,
    service: str | None,
    label: str | None,
    commit: str | None,
) -> int:
    """Convert an eBPF-profiler pprof profile with re-anchoring and filtering."""
    from .. import constants as cs
    from .ebpf_pprof import convert_ebpf_pprof

    repo = _require_repo(repo_path)
    mappings = [
        _parse_key_value(entry, ch.ERR_TRACE_CONVERT_BAD_PATH_MAP) for entry in path_map
    ]
    service_pair = (
        _parse_key_value(service, ch.ERR_TRACE_CONVERT_BAD_SERVICE) if service else None
    )
    _warn_commit_mismatch(commit, repo)
    return convert_ebpf_pprof(
        profile_file,
        repo_root=repo,
        output=resolved_output,
        workload=workload,
        path_map=mappings,
        build_id=build_id,
        service=service_pair,
        workload_label=label,
        language=language or cs.TRACE_LANGUAGE_GO,
    )


# A merged fleet pprof profile is aggregated and small; cap the download so a
# malicious or runaway endpoint cannot exhaust memory or run unattended forever.
_MAX_PROFILE_BYTES = 256 * 1024 * 1024


def _redact_url(url: str) -> str:
    """A log-safe form of a URL: scheme, host, and path, without userinfo/query."""
    import urllib.parse

    parts = urllib.parse.urlsplit(url)
    return urllib.parse.urlunsplit(
        (parts.scheme, parts.hostname or "", parts.path, "", "")
    )


def _download_pprof(url: str, headers: tuple[str, ...], timeout: float) -> bytes:
    """GET a pprof profile over HTTP(S); a usage error on a bad URL or failure.

    Redirects are followed but never carry credentials across them and must stay
    on http(s); the body is read under a size cap. ``urllib.error.URLError`` is
    an ``OSError`` subclass, so one ``except OSError`` covers both.

    ``timeout`` bounds the whole download, not each socket read (#2263): a
    server that trickles a byte at a time never trips a per-read timeout, in
    the headers or the body. The fetch runs on a daemon thread that is
    abandoned at the deadline; the process exit that follows the usage error
    closes its socket.
    """
    import threading
    import urllib.parse

    if urllib.parse.urlsplit(url).scheme not in ("http", "https"):
        raise _ConvertUsageError(ch.ERR_TRACE_PULL_BAD_URL.format(url=_redact_url(url)))

    # Any exception the fetch raises is re-raised here, so an error is never
    # mistaken for a timeout or lost on the worker thread.
    outcome: list[bytes | Exception] = []

    def fetch() -> None:
        try:
            outcome.append(_fetch_pprof(url, headers, timeout))
        except Exception as e:  # noqa: BLE001  # re-raised on the caller
            outcome.append(e)

    worker = threading.Thread(target=fetch, daemon=True)
    worker.start()
    worker.join(timeout)
    if not outcome:
        raise _ConvertUsageError(
            ch.ERR_TRACE_PULL_TIMED_OUT.format(url=_redact_url(url), timeout=timeout)
        )
    result = outcome[0]
    if isinstance(result, Exception):
        raise result
    return result


def _fetch_pprof(url: str, headers: tuple[str, ...], timeout: float) -> bytes:
    import urllib.request

    request = urllib.request.Request(url)  # noqa: S310 - scheme checked above
    for header in headers:
        key, value = _parse_key_value(header, ch.ERR_TRACE_PULL_BAD_HEADER)
        # Every caller-supplied header goes in unredirected: it was meant for this
        # endpoint, and any of them (Authorization, X-Api-Key, X-Scope-OrgID, ...)
        # may be a credential, so urllib must not resend it to a redirect target.
        request.add_unredirected_header(key, value)
    # An opener with only HTTP(S) handlers: a redirect to file:// or ftp:// has no
    # handler and fails, so a redirect cannot bypass the scheme check above.
    opener = urllib.request.OpenerDirector()
    for handler in (
        urllib.request.HTTPHandler,
        urllib.request.HTTPSHandler,
        urllib.request.HTTPRedirectHandler,
        urllib.request.HTTPErrorProcessor,
        urllib.request.HTTPDefaultErrorHandler,
    ):
        opener.add_handler(handler())
    try:
        with opener.open(request, timeout=timeout) as response:  # noqa: S310
            data = response.read(_MAX_PROFILE_BYTES + 1)
    except OSError as e:
        raise _ConvertUsageError(
            ch.ERR_TRACE_PULL_FAILED.format(url=_redact_url(url), error=e)
        ) from e
    if len(data) > _MAX_PROFILE_BYTES:
        raise _ConvertUsageError(
            ch.ERR_TRACE_PULL_TOO_LARGE.format(url=_redact_url(url))
        )
    return data


def _convert_profile(
    profile_file: Path,
    repo_path: Path | None,
    resolved_output: Path,
    include: str | None,
    workload: str | None,
    language: str | None = None,
) -> int:
    """Dispatch by profile format and write records; returns the record count.

    Raises ``_ConvertUsageError`` when the format needs an option the caller
    did not supply, and ``TraceFormatError``/``OSError``/``JSONDecodeError``
    for unreadable or malformed profiles.
    """
    from .. import constants as cs
    from ..utils.json_io import loads_json

    if language is not None:
        return _convert_for_language(
            profile_file, repo_path, resolved_output, workload, language
        )

    if profile_file.suffix == ".addrs":
        # C/C++ instrumented address traces need symbolisation plus the repo.
        from .instrumented import convert_instrumented

        return convert_instrumented(
            profile_file,
            repo_root=_require_repo(repo_path),
            output=resolved_output,
            workload=workload,
        )

    if profile_file.name.endswith(cs.TRACE_XDEBUG_SUFFIXES):
        # Checked before the gzip sniff below: a zlib-enabled Xdebug writes
        # gzip-compressed .xt.gz traces, which are not pprof profiles.
        from .xdebug import convert_xdebug_trace

        return convert_xdebug_trace(
            profile_file, output=resolved_output, workload=workload
        )

    from .records import ensure_regular_trace_file, read_bounded_trace_text

    ensure_regular_trace_file(profile_file)
    with profile_file.open("rb") as fh:
        magic = fh.read(2)

    if magic == b"\x1f\x8b" or profile_file.suffix == ".pprof":
        # Go pprof CPU profiles are gzipped protobufs.
        from .pprof import convert_pprof

        return convert_pprof(
            profile_file,
            repo_root=_require_repo(repo_path),
            output=resolved_output,
            workload=workload,
        )

    raw = loads_json(read_bounded_trace_text(profile_file))
    looks_like_cpuprofile = (isinstance(raw, dict) and "nodes" in raw) or (
        profile_file.suffix == ".cpuprofile"
    )
    if looks_like_cpuprofile:
        # V8 cpuprofile: frames carry file URLs, so scoping needs the repo.
        from .cpuprofile import convert_cpuprofile

        return convert_cpuprofile(
            profile_file,
            repo_root=_require_repo(repo_path),
            output=resolved_output,
            workload=workload,
        )

    # dotnet-trace speedscope: frames carry no paths, so scoping needs
    # namespace prefixes.
    from .speedscope import convert_speedscope

    prefixes = tuple(p.strip() for p in (include or "").split(",") if p.strip())
    if not prefixes:
        raise _ConvertUsageError(ch.ERR_TRACE_CONVERT_NEEDS_INCLUDE)
    return convert_speedscope(
        profile_file, output=resolved_output, include=prefixes, workload=workload
    )


@cli.command(
    "convert",
    help=ch.CMD_TRACE_CONVERT,
    short_help=ch.CMD_TRACE_CONVERT,
    epilog=ch.EXAMPLES_TRACE_CONVERT,
)
@click.argument(
    "profile_file",
    type=click.Path(exists=True, dir_okay=False, path_type=Path),
)
@click.option(
    "--repo-path",
    type=click.Path(exists=True, file_okay=False, path_type=Path),
    default=None,
    help=ch.HELP_TRACE_REPO_PATH,
)
@click.option(
    "--output",
    "-o",
    type=click.Path(dir_okay=False, path_type=Path),
    default=None,
    help=ch.HELP_TRACE_OUTPUT,
)
@click.option("--include", default=None, help=ch.HELP_TRACE_INCLUDE)
@click.option("--workload", default=None, help=ch.HELP_TRACE_WORKLOAD)
@click.option("--language", default=None, help=ch.HELP_TRACE_LANGUAGE)
@click.option("--format", "fmt", default=None, help=ch.HELP_TRACE_FORMAT)
@click.option("--path-map", "path_map", multiple=True, help=ch.HELP_TRACE_PATH_MAP)
@click.option("--build-id", default=None, help=ch.HELP_TRACE_BUILD_ID)
@click.option("--service", default=None, help=ch.HELP_TRACE_SERVICE)
@click.option("--label", default=None, help=ch.HELP_TRACE_LABEL)
@click.option("--commit", default=None, help=ch.HELP_TRACE_COMMIT)
def convert_cmd(
    profile_file: Path,
    repo_path: Path | None,
    output: Path | None,
    include: str | None,
    workload: str | None,
    language: str | None,
    fmt: str | None,
    path_map: tuple[str, ...],
    build_id: str | None,
    service: str | None,
    label: str | None,
    commit: str | None,
) -> None:
    from .. import constants as cs

    resolved_output = output or Path(cs.TRACE_DEFAULT_OUTPUT)
    try:
        if fmt == "ebpf":
            count = _convert_ebpf(
                profile_file,
                repo_path,
                resolved_output,
                workload,
                language,
                path_map,
                build_id,
                service,
                label,
                commit,
            )
        elif fmt is not None:
            raise _ConvertUsageError(ch.ERR_TRACE_CONVERT_BAD_FORMAT.format(format=fmt))
        else:
            count = _convert_profile(
                profile_file, repo_path, resolved_output, include, workload, language
            )
    # TraceFormatError subclasses ValueError, so ValueError covers it (and the
    # malformed-number / non-UTF-8 cases) without listing it redundantly.
    except (OSError, ValueError, _ConvertUsageError) as e:
        logger.error(str(e))
        click.secho(str(e), fg="red", err=True)
        sys.exit(1)
    click.echo(f"call records written: {count} -> {resolved_output}")


@cli.command(
    "pull",
    help=ch.CMD_TRACE_PULL,
    short_help=ch.CMD_TRACE_PULL,
    epilog=ch.EXAMPLES_TRACE_PULL,
)
@click.argument("url")
@click.option(
    "--repo-path",
    type=click.Path(exists=True, file_okay=False, path_type=Path),
    default=None,
    help=ch.HELP_TRACE_REPO_PATH,
)
@click.option(
    "--output",
    "-o",
    type=click.Path(dir_okay=False, path_type=Path),
    default=None,
    help=ch.HELP_TRACE_OUTPUT,
)
@click.option(
    "--save",
    type=click.Path(dir_okay=False, path_type=Path),
    default=None,
    help=ch.HELP_TRACE_PULL_SAVE,
)
@click.option("--header", "headers", multiple=True, help=ch.HELP_TRACE_PULL_HEADER)
@click.option("--timeout", default=60.0, type=float, help=ch.HELP_TRACE_PULL_TIMEOUT)
@click.option("--workload", default=None, help=ch.HELP_TRACE_WORKLOAD)
@click.option("--language", default=None, help=ch.HELP_TRACE_LANGUAGE)
@click.option("--path-map", "path_map", multiple=True, help=ch.HELP_TRACE_PATH_MAP)
@click.option("--build-id", default=None, help=ch.HELP_TRACE_BUILD_ID)
@click.option("--service", default=None, help=ch.HELP_TRACE_SERVICE)
@click.option("--label", default=None, help=ch.HELP_TRACE_LABEL)
@click.option("--commit", default=None, help=ch.HELP_TRACE_COMMIT)
def pull_cmd(
    url: str,
    repo_path: Path | None,
    output: Path | None,
    save: Path | None,
    headers: tuple[str, ...],
    timeout: float,
    workload: str | None,
    language: str | None,
    path_map: tuple[str, ...],
    build_id: str | None,
    service: str | None,
    label: str | None,
    commit: str | None,
) -> None:
    import os
    import tempfile

    from .. import constants as cs

    resolved_output = output or Path(cs.TRACE_DEFAULT_OUTPUT)
    try:
        if save is not None and save.resolve() == resolved_output.resolve():
            raise _ConvertUsageError(ch.ERR_TRACE_PULL_SAVE_EQUALS_OUTPUT)
        data = _download_pprof(url, headers, timeout)
        # Persist the profile where the caller asked, else in a temp file that is
        # removed after conversion (a cron overlay does not need to keep it).
        # mkstemp returns an open fd; close it so Windows does not lock the file
        # against the write below.
        if save is not None:
            profile_path = save
        else:
            handle, temp_name = tempfile.mkstemp(suffix=".pb.gz", prefix="cgr-ebpf-")
            os.close(handle)
            profile_path = Path(temp_name)
        try:
            profile_path.write_bytes(data)
            count = _convert_ebpf(
                profile_path,
                repo_path,
                resolved_output,
                workload,
                language,
                path_map,
                build_id,
                service,
                label,
                commit,
            )
        finally:
            if save is None:
                profile_path.unlink(missing_ok=True)
    except (OSError, ValueError, _ConvertUsageError) as e:
        logger.error(str(e))
        click.secho(str(e), fg="red", err=True)
        sys.exit(1)
    click.echo(f"call records written: {count} -> {resolved_output}")


@cli.command(
    "agent",
    help=ch.CMD_TRACE_AGENT,
    short_help=ch.CMD_TRACE_AGENT,
    epilog=ch.EXAMPLES_TRACE_AGENT,
)
@click.argument("language", type=click.Choice([agent.value for agent in cs.TraceAgent]))
def agent_cmd(language: str) -> None:
    from .agents import AGENT_PATHS

    click.echo(AGENT_PATHS[cs.TraceAgent(language)])
