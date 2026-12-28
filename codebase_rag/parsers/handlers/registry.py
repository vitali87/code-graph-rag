from __future__ import annotations

from functools import lru_cache

from ...constants import SupportedLanguage
from .base import BaseLanguageHandler
from .cpp import CppHandler
from .java import JavaHandler
from .js_ts import JsTsHandler
from .julia import JuliaHandler
from .lua import LuaHandler
from .php import PhpHandler
from .protocol import LanguageHandler
from .python import PythonHandler
from .rust import RustHandler
from .scala import ScalaHandler

_HANDLERS: dict[SupportedLanguage, type[BaseLanguageHandler]] = {
    SupportedLanguage.PYTHON: PythonHandler,
    SupportedLanguage.JS: JsTsHandler,
    SupportedLanguage.TS: JsTsHandler,
    SupportedLanguage.TSX: JsTsHandler,
    SupportedLanguage.CPP: CppHandler,
    SupportedLanguage.RUST: RustHandler,
    SupportedLanguage.JAVA: JavaHandler,
    SupportedLanguage.JULIA: JuliaHandler,
    SupportedLanguage.LUA: LuaHandler,
    SupportedLanguage.SCALA: ScalaHandler,
    SupportedLanguage.PHP: PhpHandler,
}

_DEFAULT_HANDLER = BaseLanguageHandler


@lru_cache(maxsize=16)
def get_handler(language: SupportedLanguage) -> LanguageHandler:
    handler_class = _HANDLERS.get(language, _DEFAULT_HANDLER)
    return handler_class()
