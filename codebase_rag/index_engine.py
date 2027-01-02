"""Which engine indexes each language: the `CGR_INDEX_ENGINE` setting.

Phase 1 of the Rust rewrite (docs/reports/PHASE1_SEAMS.md, section 1). The
value is parsed into an `IndexEngineSelection`, refused at start-up when it is
invalid, and resolved to the engine each language runs on. The engine crate
lists the languages it indexes (`Engine.languages()`): Go
(docs/reports/PHASE3_GO.md), JavaScript, TypeScript and TSX
(docs/reports/PHASE4_JSTS.md), and Python (docs/reports/PHASE4_PYTHON.md).
Python no longer indexes the first four (`RUST_ONLY_LANGUAGES`): a value
asking for one of them on Python is warned about and runs it on Rust. Every
other language's default is still Python, Python's own included.

A preview (`PREVIEW`, docs/reports/PHASE3_GO.md, section 10) runs a language
on the Rust engine while its port is under way, before the build lists it:
a selection asking for it on Rust then gets it there. It is a module flag,
not a setting, as `engine_frame.ENABLED` is: the test plugin's
`--engine-preview` and the scripts' `--preview` set it, in their own process
only, so nothing a user or a gating cell runs ever reaches it. The engine
holds what the port of a language has moved so far, and Python's passes still
write the rest of its rows.
"""

from __future__ import annotations

from types import MappingProxyType

from loguru import logger

from . import constants as cs
from . import engine_frame
from . import logs as ls
from .capture import split_spec
from .types_defs import IndexEngineSelection

_ENGINES = cs.SEPARATOR_COMMA_SPACE.join(cs.IndexEngine)
_LANGUAGES = cs.SEPARATOR_COMMA_SPACE.join(cs.SupportedLanguage)
_LANGUAGE_VALUES = frozenset(language.value for language in cs.SupportedLanguage)
# The entry of INDEX_ENGINE_DEFAULTS each language falls under: its own, or
# its family's.
_UNIT_OF = {language: unit for unit in cs.INDEX_ENGINE_DEFAULTS for language in unit}
# Languages named on Rust that this process has warned about already: the
# watcher and the MCP server resolve the setting again for every updater.
_warned: set[cs.SupportedLanguage] = set()

# The languages a preview runs on the Rust engine: none unless a test session
# or a script asks (`parse_preview`). Whole families only.
PREVIEW: frozenset[cs.SupportedLanguage] = frozenset()


def rust_engine_languages() -> frozenset[cs.SupportedLanguage]:
    """The languages this build can index on Rust: those the engine crate
    lists (`engine_frame.engine_languages()`, docs/reports/PHASE3_GO.md,
    section 6), whole families only, and those a preview names."""
    published = frozenset(
        cs.SupportedLanguage(name)
        for name in engine_frame.engine_languages()
        if name in _LANGUAGE_VALUES
    )
    return published | PREVIEW


def _engine(name: str) -> cs.IndexEngine:
    try:
        return cs.IndexEngine(name)
    except ValueError as error:
        raise ValueError(
            f"{name!r} is not an engine; use one of {_ENGINES}."
        ) from error


def _language(name: str) -> cs.SupportedLanguage:
    try:
        return cs.SupportedLanguage(name)
    except ValueError as error:
        raise ValueError(
            f"{name!r} is not a language; use one of {_LANGUAGES}."
        ) from error


def _refuse_split_families(selection: IndexEngineSelection) -> None:
    # Compared as asked, not as resolved: `auto` and `python` are the same
    # engine in this release but not in every one, and a value must not turn
    # invalid when a family's default moves.
    for unit in cs.INDEX_ENGINE_DEFAULTS:
        asked = {
            language: selection.languages.get(language, selection.default)
            for language in cs.SupportedLanguage
            if language in unit
        }
        if len(set(asked.values())) > 1:
            raise ValueError(
                "{family} take one engine together, as they resolve each other's imports and includes; this value gives them {asked}.".format(
                    family=cs.SEPARATOR_COMMA_SPACE.join(asked),
                    asked=cs.SEPARATOR_COMMA_SPACE.join(
                        f"{language}{cs.INDEX_ENGINE_ASSIGN}{engine}"
                        for language, engine in asked.items()
                    ),
                )
            )


def parse_index_engine(spec: str) -> IndexEngineSelection:
    """The selection a `CGR_INDEX_ENGINE` value asks for, read in any case.

    Tokens split as `CGR_CAPTURE`'s do: an engine on its own sets every
    language's, and `LANGUAGE=ENGINE` sets one. Raises ValueError for the
    first token at fault, or for a family the value would split.
    """
    default: str | None = None
    languages: dict[cs.SupportedLanguage, cs.IndexEngine] = {}
    for token in split_spec(spec.lower()):
        name, assign, engine = token.partition(cs.INDEX_ENGINE_ASSIGN)
        if not assign:
            _engine(token)
            if default is not None:
                raise ValueError(
                    f"{default!r} and {token!r} are both engines on their own; give at most one."
                )
            default = token
            continue
        language = _language(name)
        if not engine:
            raise ValueError(
                f"{token!r} names no engine after '='; use one of {_ENGINES}."
            )
        if language in languages:
            raise ValueError(f"{name!r} is named twice; name each language once.")
        languages[language] = _engine(engine)
    selection = IndexEngineSelection(
        default=cs.IndexEngine.AUTO if default is None else cs.IndexEngine(default),
        languages=MappingProxyType(languages),
    )
    _refuse_split_families(selection)
    return selection


def parse_preview(spec: str) -> frozenset[cs.SupportedLanguage]:
    """The languages a preview value names, read in any case and split as
    `CGR_INDEX_ENGINE`'s tokens are. Raises ValueError for a name that is no
    language, or for part of a family, which takes one engine together."""
    languages = frozenset(_language(name) for name in split_spec(spec.lower()))
    for unit in cs.INDEX_ENGINE_DEFAULTS:
        if languages & unit and not unit <= languages:
            raise ValueError(
                f"{cs.SEPARATOR_COMMA_SPACE.join(sorted(unit))} take one engine together, as they resolve each other's imports and includes; this preview names only {cs.SEPARATOR_COMMA_SPACE.join(sorted(languages & unit))}."
            )
    return languages


def preview_error(spec: str) -> str | None:
    """Why `parse_preview` refuses `spec`, or None when it reads."""
    try:
        parse_preview(spec)
    except ValueError as error:
        return str(error)
    return None


def index_engine_error(spec: str) -> str | None:
    """Why `parse_index_engine` refuses `spec`, or None when it reads: for
    a caller that reports the refusal itself, such as a test marker."""
    try:
        parse_index_engine(spec)
    except ValueError as error:
        return str(error)
    return None


def default_index_engine() -> IndexEngineSelection:
    """The selection the `CGR_INDEX_ENGINE` setting asks for, read now.

    What `GraphUpdater` reads when it is given none, as `capture` reads
    `CGR_CAPTURE` through `default_capture()`.
    """
    # Imported here: `config` validates the setting with `parse_index_engine`.
    from .config import settings

    return parse_index_engine(settings.INDEX_ENGINE)


def asked_index_engines(
    selection: IndexEngineSelection,
) -> dict[cs.SupportedLanguage, cs.IndexEngine]:
    """The engine `selection` asks for each language, `auto` read as this
    release's default, whether or not this build can run it there; Rust for
    one Python no longer indexes."""
    engines: dict[cs.SupportedLanguage, cs.IndexEngine] = {}
    for language in cs.SupportedLanguage:
        if language in cs.RUST_ONLY_LANGUAGES:
            engines[language] = cs.IndexEngine.RUST
            continue
        asked = selection.languages.get(language, selection.default)
        engines[language] = (
            cs.INDEX_ENGINE_DEFAULTS[_UNIT_OF[language]]
            if asked == cs.IndexEngine.AUTO
            else asked
        )
    return engines


def _warn_of_python_gone(
    language: cs.SupportedLanguage, selection: IndexEngineSelection
) -> None:
    if (
        language in cs.RUST_ONLY_LANGUAGES
        and selection.languages.get(language) == cs.IndexEngine.PYTHON
        and language not in _warned
    ):
        _warned.add(language)
        logger.warning(ls.INDEX_ENGINE_ONLY_ON_RUST.format(language=language))


def resolve_index_engines(
    selection: IndexEngineSelection,
) -> dict[cs.SupportedLanguage, cs.IndexEngine]:
    """The engine every language runs on, never `auto`.

    A language runs on the engine asked for when this build can run it there,
    and on Python otherwise. That never stops cgr from starting: Rust asked
    for by name is warned about once per process, and asked for through a
    default (`rust`, or `auto` once a default is Rust) is only noted. One
    Python no longer indexes runs on Rust, and Python asked for by name is
    warned about alike: a `.env` that kept Go there goes on working.
    """
    available = rust_engine_languages() | cs.RUST_ONLY_LANGUAGES
    engines: dict[cs.SupportedLanguage, cs.IndexEngine] = {}
    by_default: list[cs.SupportedLanguage] = []
    for language, asked in asked_index_engines(selection).items():
        engines[language] = asked
        _warn_of_python_gone(language, selection)
        if asked != cs.IndexEngine.RUST or language in available:
            continue
        engines[language] = cs.IndexEngine.PYTHON
        if selection.languages.get(language) != cs.IndexEngine.RUST:
            by_default.append(language)
        elif language not in _warned:
            _warned.add(language)
            logger.warning(ls.INDEX_ENGINE_NOT_ON_RUST.format(language=language))
    if by_default:
        logger.debug(
            f"Index engine: this build cannot index {cs.SEPARATOR_COMMA_SPACE.join(by_default)} on Rust, so they index on Python"
        )
    return engines
