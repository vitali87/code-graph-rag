"""Perl's file-scoped package declarations and optional ast-grep grammar."""

from __future__ import annotations

import re
from functools import cache
from importlib import metadata
from importlib.machinery import EXTENSION_SUFFIXES
from pathlib import Path
from threading import Lock
from typing import TYPE_CHECKING

from loguru import logger

from .. import constants as cs
from .ast_grep_scope import Declaration, DeclKind

if TYPE_CHECKING:
    from ast_grep_py import SgNode

LANGUAGE = "perl"
_MODULE_SUFFIX = ".pm"
_MODULE_DIR = "lib"
_PACKAGE = "tree-sitter-perl"
_BINDING = "tree_sitter_perl/_binding"
_NAMESPACE = frozenset({"package_statement", "class_statement"})
_SUB = "subroutine_declaration_statement"
_BLOCK = "block"
_LITERAL = re.compile(r"[\w.-]+(?:/[\w.-]+)*")
_REGISTRATION = Lock()


def available() -> bool:
    # ast-grep accepts one process-wide registration. A cache alone permits
    # concurrent first callers to both enter the native registration.
    with _REGISTRATION:
        return _register()


@cache
def _register() -> bool:
    try:
        from ast_grep_py import CustomLang, SgRoot, register_dynamic_language

        class Library(CustomLang):
            extensions: list[str]

        package = metadata.distribution(_PACKAGE)
        for suffix in EXTENSION_SUFFIXES:
            library = Path(str(package.locate_file(_BINDING + suffix)))
            if library.is_file():
                # Only the installed wheel supplies native code. Never read a
                # grammar path or an sgconfig from the indexed repository.
                register_dynamic_language(
                    {
                        LANGUAGE: Library(
                            library_path=str(library.resolve()), extensions=[]
                        )
                    }
                )
                # An embedding application may have already registered its
                # own grammars. ast-grep silently ignores a second load.
                SgRoot("", LANGUAGE)
                return True
        raise ImportError(_PACKAGE)
    except BaseException as exc:
        kind = type(exc)
        if (
            not isinstance(exc, Exception)
            and (kind.__module__, kind.__qualname__) != cs.PYO3_PANIC_TYPE
        ):
            raise
        logger.debug(
            "Cannot load the {language} grammar for ast-grep: {error}",
            language=LANGUAGE,
            error=exc,
        )
        return False


def _opens_scope(node: SgNode) -> bool:
    return node.kind() in _NAMESPACE and not any(
        child.kind() == _BLOCK for child in node.children()
    )


def scoped(decl: Declaration, node: SgNode) -> Declaration:
    # A block package restores the outer package on exit. A semicolon
    # package owns later siblings through the next such declaration.
    if _opens_scope(node):
        last = node
        while (following := last.next()) is not None and not _opens_scope(following):
            last = following
        end = last.range().end
        decl = decl._replace(end=end.index, end_line=end.line + 1)
    parts = decl.name.split(cs.SEPARATOR_DOUBLE_COLON)
    return decl._replace(
        name=parts[-1],
        binding_path=tuple(part or "main" for part in parts[:-1]),
        absolute=decl.kind == DeclKind.TYPE or len(parts) > 1,
        function_only=node.kind() == _SUB,
        package_sub=node.kind() == _SUB
        and not any(child.kind() in ("my", "state") for child in node.children()),
    )


def load_path(node: SgNode, name: str) -> str | None:
    # Bareword loads translate a package name into a file path. Quoted
    # filenames are literal, so require "Cart" must not bind Cart.pm.
    if node.kind() == "use_statement" or any(
        child.kind() == "bareword" for child in node.children()
    ):
        return name.replace(cs.SEPARATOR_DOUBLE_COLON, "/") + _MODULE_SUFFIX
    if _LITERAL.fullmatch(name) and any(
        child.text() in (f'"{name}"', f"'{name}'")
        for child in node.children()
        if child.is_named()
    ):
        return name
    return None


def providers(key: str) -> set[str]:
    # Restrict lookup to the project root and conventional lib/ paths.
    # A package declaration alone cannot make an unrelated file loadable.
    parts = key.split("/")
    return {key} | {
        "/".join(parts[i + 1 :])
        for i, part in enumerate(parts[:-1])
        if part == _MODULE_DIR
    }
