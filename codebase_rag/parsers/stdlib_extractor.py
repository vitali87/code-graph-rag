import os
from pathlib import Path

from .. import constants as cs
from ..types_defs import FunctionRegistryTrieProtocol
from .py_stdlib import is_stdlib_path, names_stdlib_module


class StdlibExtractor:
    __slots__ = ("function_registry", "repo_path", "project_name")

    def __init__(
        self,
        function_registry: FunctionRegistryTrieProtocol | None = None,
        repo_path: Path | None = None,
        project_name: str | None = None,
    ) -> None:
        self.function_registry = function_registry
        self.repo_path = repo_path
        self.project_name = project_name

    def extract_module_path(
        self,
        full_qualified_name: str,
        language: cs.SupportedLanguage = cs.SupportedLanguage.PYTHON,
    ) -> str:
        if self.function_registry and full_qualified_name in self.function_registry:
            entity_type = self.function_registry[full_qualified_name]
            if entity_type in ("Class", cs.ENTITY_FUNCTION, cs.ENTITY_METHOD):
                parts = full_qualified_name.rsplit(cs.SEPARATOR_DOT, 1)
                if len(parts) == 2:
                    return parts[0]

        match language:
            case cs.SupportedLanguage.PYTHON:
                return self._extract_python_stdlib_path(full_qualified_name)
            case (
                cs.SupportedLanguage.JS
                | cs.SupportedLanguage.TS
                | cs.SupportedLanguage.TSX
            ):
                return self._extract_js_stdlib_path(full_qualified_name)
            case cs.SupportedLanguage.GO:
                return self._extract_go_stdlib_path(full_qualified_name)
            case cs.SupportedLanguage.RUST:
                return self._extract_rust_stdlib_path(full_qualified_name)
            # C shares the include grammar: the same CPP-only arm that hid a
            # `.c` file's includes upstream (issue #1654) would send its system
            # includes through the generic extractor here instead.
            case cs.SupportedLanguage.CPP | cs.SupportedLanguage.C:
                return self._extract_cpp_stdlib_path(full_qualified_name)
            case cs.SupportedLanguage.JAVA:
                return self._extract_java_stdlib_path(full_qualified_name)
            case cs.SupportedLanguage.CSHARP:
                return self._extract_csharp_stdlib_path(full_qualified_name)
            case cs.SupportedLanguage.LUA:
                return self._extract_lua_stdlib_path(full_qualified_name)
            case cs.SupportedLanguage.JULIA | cs.SupportedLanguage.LEAN:
                # The path is the module path AS WRITTEN: no trailing class
                # segment to strip (the generic heuristic would collapse
                # `Pkg.SomeModule` onto `Pkg`, and Lean's
                # `Mathlib.Data.Nat.Basic` onto `Mathlib.Data.Nat`).
                return full_qualified_name
            case _:
                return self._extract_generic_stdlib_path(full_qualified_name)

    def _extract_python_stdlib_path(self, full_qualified_name: str) -> str:
        parts = full_qualified_name.split(cs.SEPARATOR_DOT)
        if len(parts) < 2:
            return full_qualified_name
        parent = cs.SEPARATOR_DOT.join(parts[:-1])
        if is_stdlib_path(full_qualified_name):
            # What is no module of any release is something its parent
            # defines, whether or not this interpreter has it.
            return (
                full_qualified_name
                if names_stdlib_module(full_qualified_name)
                else parent
            )
        if len(parts) >= 3 and self.repo_path and self.project_name:
            return self._python_unimportable_entity_path(parts, full_qualified_name)
        # Of a third-party package nothing is known, installed beside cgr or
        # not: a capitalised name is a class or constant of its parent.
        return parent if parts[-1][:1].isupper() else full_qualified_name

    def _python_unimportable_entity_path(
        self, parts: list[str], full_qualified_name: str
    ) -> str:
        # A registered entity or any other name resolves to its parent module,
        # unless it is a project module file or package in its own right.
        registered = bool(
            self.function_registry and full_qualified_name in self.function_registry
        )
        if (
            not registered
            and parts[0] == self.project_name
            and self._is_project_python_module(parts[1:])
        ):
            return full_qualified_name
        return cs.SEPARATOR_DOT.join(parts[:-1])

    def _is_project_python_module(self, relative_parts: list[str]) -> bool:
        if self.repo_path is None:
            return False
        module_file = (
            self.repo_path / Path(*relative_parts[:-1]) / f"{relative_parts[-1]}.py"
        )
        module_init = self.repo_path / Path(*relative_parts) / "__init__.py"
        # `os.path.exists`, never `Path.exists`: on Python 3.12 and 3.13 the
        # latter raised PermissionError for a module inside a folder cgr may
        # not enter, which ended the run (#3750). Such a module is absent.
        return os.path.exists(module_file) or os.path.exists(module_init)

    def _extract_js_stdlib_path(self, full_qualified_name: str) -> str:
        # Static resolution only: never spawn `node -e require(...)` against
        # an untrusted repository's identifiers or working directory.
        module, dot, _ = full_qualified_name.rpartition(cs.SEPARATOR_DOT)
        return module if dot else full_qualified_name

    def _extract_go_stdlib_path(self, full_qualified_name: str) -> str:
        parts = full_qualified_name.split(cs.SEPARATOR_SLASH)
        if len(parts) >= 2 and parts[-1][:1].isupper():
            # Exported Go identifiers are capitalized; never spawn `go list` or
            # `go run` inside an untrusted repository's module context.
            return cs.SEPARATOR_SLASH.join(parts[:-1])

        return full_qualified_name

    def _extract_rust_stdlib_path(self, full_qualified_name: str) -> str:
        parts = full_qualified_name.split(cs.SEPARATOR_DOUBLE_COLON)
        if len(parts) >= 2:
            entity_name = parts[-1]

            if (
                entity_name[:1].isupper()
                or entity_name.isupper()
                or (cs.CHAR_UNDERSCORE not in entity_name and entity_name.islower())
            ):
                return cs.SEPARATOR_DOUBLE_COLON.join(parts[:-1])

        return full_qualified_name

    def _extract_cpp_stdlib_path(self, full_qualified_name: str) -> str:
        parts = full_qualified_name.split(cs.SEPARATOR_DOUBLE_COLON)
        if len(parts) >= 2:
            namespace = parts[0]
            if namespace == cs.CPP_STD_NAMESPACE:
                entity_name = parts[-1]
                if (
                    entity_name[:1].isupper()
                    or entity_name.startswith("is_")
                    or entity_name.startswith("has_")
                    or entity_name in cs.CPP_STDLIB_ENTITIES
                ):
                    return cs.SEPARATOR_DOUBLE_COLON.join(parts[:-1])

        return full_qualified_name

    def _extract_java_stdlib_path(self, full_qualified_name: str) -> str:
        parts = full_qualified_name.split(cs.SEPARATOR_DOT)
        if len(parts) >= 2:
            entity_name = parts[-1]
            is_class_entity = (
                entity_name[:1].isupper()
                or entity_name.endswith("Exception")
                or entity_name.endswith("Error")
                or entity_name.endswith("Interface")
                or entity_name.endswith("Builder")
                or entity_name in cs.JAVA_STDLIB_CLASSES
            )

            if is_class_entity:
                return cs.SEPARATOR_DOT.join(parts[:-1])

        return full_qualified_name

    def _extract_csharp_stdlib_path(self, full_qualified_name: str) -> str:
        parts = full_qualified_name.split(cs.SEPARATOR_DOT)
        result = full_qualified_name
        # Fold ONLY a KNOWN stdlib type into its namespace path
        # (`System.Collections.Generic.List` -> `System.Collections.Generic`).
        # C# namespaces are PascalCase like types, so a case heuristic cannot tell
        # them apart and would misfold a namespace leaf (`Microsoft.Extensions.Logging`,
        # `System.Text.Json`); folding only a recognized type never does. Gated to a
        # stdlib prefix so a first-party type sharing a BCL name is untouched. Exact
        # disambiguation needs a symbol table (Roslyn).
        if (
            len(parts) >= 2
            and parts[-1] in cs.CSHARP_STDLIB_CLASSES
            and full_qualified_name.startswith(cs.CSHARP_STDLIB_PREFIXES)
        ):
            result = cs.SEPARATOR_DOT.join(parts[:-1])

        return result

    def _extract_lua_stdlib_path(self, full_qualified_name: str) -> str:
        parts = full_qualified_name.split(cs.SEPARATOR_DOT)
        if len(parts) >= 2:
            module_name = parts[0]
            entity_name = parts[-1]
            # Static stdlib lookup only: never spawn `lua -e require(...)`
            # where cwd-relative package.path executes repository code.
            members = cs.LUA_STDLIB_MEMBERS.get(module_name)
            if (
                (members is not None and entity_name in members)
                or entity_name[:1].isupper()
                or entity_name in cs.LUA_STDLIB_MODULES
            ):
                return cs.SEPARATOR_DOT.join(parts[:-1])

        return full_qualified_name

    def _extract_generic_stdlib_path(self, full_qualified_name: str) -> str:
        parts = full_qualified_name.split(cs.SEPARATOR_DOT)
        if len(parts) >= 2:
            entity_name = parts[-1]
            if entity_name[:1].isupper():
                return cs.SEPARATOR_DOT.join(parts[:-1])

        return full_qualified_name
