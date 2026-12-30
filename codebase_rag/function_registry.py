# Trie-backed registry of every defined function/method qualified name, with
# the auxiliary indices resolution needs: simple-name lookup, ending-with
# cache, duplicate-QN variants, C++ member-overload signatures,
# property/object-member/abstract markers, callable params.

import sys
from collections.abc import (
    Callable,
    Collection,
    Generator,
    ItemsView,
    Iterable,
    KeysView,
)
from contextlib import contextmanager

from . import constants as cs
from .language_spec import language_family
from .types_defs import (
    EngineDefinition,
    FunctionRegistry,
    HeldName,
    LanguageFamily,
    NodeType,
    OverloadSignature,
    QualifiedName,
    SimpleNameLookup,
    TrieNode,
)
from .utils import qn_markers
from .utils.cpp_signatures import overload_signature_from_text, pick_overload

# A column no source line reaches: a same-position duplicate in another file
# takes the next multiple of it past its own column (`register_unique_qn`).
_ORIGIN_SLOT = 10000


def _variant_position(qualified_name: QualifiedName) -> tuple[int, int]:
    # Every bucket entry past the head carries a marker; the fallback only
    # keeps the sort key total.
    return qn_markers.marker_position(qualified_name) or (0, -1)


# The kinds that live only in TypeScript's type declaration space. A class or
# an enum declares a type too, but it is also a value, so it is a value here.
TYPE_SPACE_KINDS = frozenset({NodeType.TYPE, NodeType.INTERFACE})


class FunctionRegistryTrie:
    __slots__ = (
        "root",
        "_entries",
        "_simple_name_lookup",
        "_ending_with_cache",
        "_ending_with_tails",
        "_lua_module_members",
        "_duplicates",
        "_variant_columns",
        "_variant_origins",
        "_overloads",
        "_declared_overloads",
        "_type_twins",
        "_twin_languages",
        "_properties",
        "_property_names",
        "_python_accessors",
        "_setters",
        "_setter_names",
        "_statics",
        "_member_aliases",
        "_aliases_by_target",
        "_alias_holders",
        "_non_method_members",
        "_non_method_holders",
        "_object_members",
        "_object_bindings",
        "_object_binding_of",
        "_abstracts",
        "_module_private",
        "_rust_visibility",
        "_body_scoped_names",
        "_callable_params",
        "_reserved",
        "_unparsed",
        "_held_taken",
        "_internal_linkage",
        "_same_definition",
        "_languages",
        "_sources",
        "_by_source",
        "_language",
        "_family",
    )

    def __init__(self, simple_name_lookup: SimpleNameLookup | None = None) -> None:
        self.root: TrieNode = {}
        self._entries: FunctionRegistry = {}
        self._simple_name_lookup = simple_name_lookup
        self._ending_with_cache: dict[str, list[QualifiedName]] = {}
        # Dotted cache keys grouped by their last segment, so an insert or
        # delete invalidates only the keys its simple name can end with
        # instead of scanning the whole cache (issue #1524: a scoped
        # re-ingest of a hub file re-registers thousands of definitions).
        self._ending_with_tails: dict[str, set[str]] = {}
        self._lua_module_members: dict[str, dict[str, list[QualifiedName]]] = {}
        self._duplicates: dict[QualifiedName, list[QualifiedName]] = {}
        self._variant_columns: dict[QualifiedName, int] = {}
        # The file of each variant registered with one (`origin`).
        self._variant_origins: dict[QualifiedName, str] = {}
        self._overloads: dict[QualifiedName, OverloadSignature] = {}
        self._declared_overloads: set[QualifiedName] = set()
        # The type-space declaration sharing its name with the value that
        # holds `_entries` (issue #2520). Kept out of `_duplicates`, so no
        # call fans out onto it, and out of `_entries`, so a call binds the
        # value; only a type position asks for it, through `type_kind`.
        self._type_twins: dict[QualifiedName, NodeType] = {}
        # The languages of both holders of such a name, None for one whose
        # file did not say. `_languages` keeps one, and a TypeScript interface
        # sharing a Python class's name can be named from both.
        self._twin_languages: dict[QualifiedName, set[cs.SupportedLanguage | None]] = {}
        self._properties: set[QualifiedName] = set()
        self._property_names: set[str] = set()
        self._python_accessors: dict[QualifiedName, str] = {}
        self._setters: set[QualifiedName] = set()
        self._setter_names: set[str] = set()
        self._statics: set[QualifiedName] = set()
        # `Class.run` -> the methods a class body bound `run` to (issue
        # #2620); the alias is no node, so it never enters the trie.
        self._member_aliases: dict[QualifiedName, list[QualifiedName]] = {}
        self._aliases_by_target: dict[QualifiedName, set[QualifiedName]] = {}
        # Member name -> the classes whose body aliases it, so only a lookup
        # of an aliased name pays for the exact (C3) MRO walk.
        self._alias_holders: dict[str, set[QualifiedName]] = {}
        # Class -> the member names its body binds to something other than a
        # method (`run = None`); attribute lookup stops there instead of
        # reaching a base's `run`.
        self._non_method_members: dict[QualifiedName, frozenset[str]] = {}
        # Member name -> the classes binding it that way, so a lookup only
        # pays for an exact MRO walk when some class hides the name.
        self._non_method_holders: dict[str, set[QualifiedName]] = {}
        self._object_members: set[QualifiedName] = set()
        # binding qn -> {member key -> member qns}, and its inverse, for the
        # object literals bound to a name (issue #2763).
        self._object_bindings: dict[QualifiedName, dict[str, set[QualifiedName]]] = {}
        self._object_binding_of: dict[QualifiedName, tuple[QualifiedName, str]] = {}
        self._abstracts: set[QualifiedName] = set()
        # JS/TS declarations their module does not export. `export * from`
        # passes on only exported names, so a private one in a star source is
        # not a candidate for the barrel's member (follow_reexports).
        self._module_private: set[QualifiedName] = set()
        # Rust functions not declared plain `pub`, each with the path its
        # visibility is restricted to (`self`, `crate`, `super`, an `in`
        # path). A glob imports only what is visible where it is written
        # (PR #3242 review).
        self._rust_visibility: dict[QualifiedName, str] = {}
        self._body_scoped_names: set[QualifiedName] = set()
        self._callable_params: dict[QualifiedName, dict[str, int]] = {}
        self._reserved: dict[QualifiedName, tuple[int, int]] = {}
        self._unparsed: frozenset[QualifiedName] = frozenset()
        self._held_taken: set[QualifiedName] = set()
        # C/C++ functions with internal linkage (`static` at file scope),
        # by the module of the file defining them: callable only from their
        # own translation unit (issue #3154).
        self._internal_linkage: dict[QualifiedName, str] = {}
        # Names one source definition is registered under twice (JS
        # `View.prototype.lookup = function lookup()` is `View.lookup` and
        # module-flat `view.lookup`), each mapped to the other.
        self._same_definition: dict[QualifiedName, set[QualifiedName]] = {}
        # The language of each definition whose file said (`in_language`,
        # `mark_language`). One natural name can be held in several
        # languages: a Python method under a Go module's name takes `@line`
        # beside Go's function, but it is no duplicate of it (issue #3954).
        self._languages: dict[QualifiedName, cs.SupportedLanguage] = {}
        # Direct registrations do not have tree-sitter spans. Keep their
        # source beside the registry entry so a watch sweep consults only the
        # names it might remove, including names held by several files.
        self._sources: dict[QualifiedName, set[str]] = {}
        self._by_source: dict[str, set[QualifiedName]] = {}
        # The language whose definitions are being registered and whose
        # calls resolved, with its family, while `in_language` holds.
        self._language: cs.SupportedLanguage | None = None
        self._family: LanguageFamily | None = None

    @contextmanager
    def in_language(self, language: cs.SupportedLanguage) -> Generator[None]:
        """Register and resolve for a file of `language` within the block.

        A definition registered meanwhile is recorded as `language`'s, and
        `variants` answers only the definitions of its family: a call from Go
        never reaches a Python method that took `@line` beside Go's function
        under the same name, nor a Python call Go's function (issue #3954).
        """
        held = self._language, self._family
        self._language, self._family = language, language_family(language)
        try:
            yield
        finally:
            self._language, self._family = held

    @contextmanager
    def in_language_of(self, qualified_name: QualifiedName) -> Generator[None]:
        """`in_language` for the language `qualified_name` was registered
        in, for a pass that resolves on behalf of a definition rather than a
        file; nothing for a definition of unknown language."""
        if (language := self._languages.get(qualified_name)) is None:
            yield
            return
        with self.in_language(language):
            yield

    def language_of(self, qualified_name: QualifiedName) -> cs.SupportedLanguage | None:
        """The language `qualified_name` was registered in, None when its
        file did not say: what tells one engine's definitions from another
        language's under the same module name."""
        return self._languages.get(qualified_name)

    def is_nameable(self, qualified_name: QualifiedName) -> bool:
        """Whether source of the family `in_language` resolves for can name
        `qualified_name`. A definition of unknown language stays, as in
        `variants`, and outside `in_language` everything does."""
        return self._family is None or self._held_in(qualified_name, self._family)

    def is_nameable_in(
        self, qualified_name: QualifiedName, language: cs.SupportedLanguage
    ) -> bool:
        """`is_nameable` for source in `language`, whatever is resolving."""
        return self._held_in(qualified_name, language_family(language))

    def named_in(
        self,
        qualified_name: QualifiedName,
        language: cs.SupportedLanguage,
        kinds: Collection[NodeType],
    ) -> QualifiedName | None:
        """The definition of one of `kinds` that `qualified_name` names in
        `language`, or None.

        Two languages can derive one name: `class x: class Greeter` of
        `util.py` and `class Greeter` of `util/x.ts`. The first to register
        holds it plain, and the other's `@line` variant is what the name means
        to its own language (issue #4322).
        """
        if self.is_nameable_in(qualified_name, language):
            return qualified_name if self.get(qualified_name) in kinds else None
        own = [
            qn
            for qn in self._duplicates.get(qualified_name, ())
            if self.get(qn) in kinds and self.is_nameable_in(qn, language)
        ]
        return min(own, key=_variant_position, default=None)

    def _held_in(self, qualified_name: QualifiedName, family: LanguageFamily) -> bool:
        languages = self._twin_languages.get(qualified_name) or (
            self._languages.get(qualified_name),
        )
        return any(language is None or language in family for language in languages)

    def register_source(self, qualified_name: QualifiedName, path: str) -> None:
        self._sources.setdefault(qualified_name, set()).add(path)
        self._by_source.setdefault(path, set()).add(qualified_name)

    def sources(self, qualified_name: QualifiedName) -> frozenset[str]:
        return frozenset(self._sources.get(qualified_name, ()))

    def sourced_names(self) -> KeysView[QualifiedName]:
        """Names that still have at least one direct registration."""
        return self._sources.keys()

    def withdraw_source(self, path: str) -> set[QualifiedName]:
        """Withdraw only this file's claims, including out-of-line definitions."""
        names = self._by_source.pop(path, set())
        for name in names:
            paths = self._sources[name]
            paths.discard(path)
            if not paths:
                del self._sources[name]
        return names

    def clear_sources(self) -> None:
        """Start a new definition pass. A watch event keeps the last pass."""
        self._sources.clear()
        self._by_source.clear()

    def mark_language(
        self, qualified_name: QualifiedName, language: cs.SupportedLanguage
    ) -> None:
        """Record the language of a definition registered outside
        `in_language`: one read back from the graph, or another engine's."""
        self._languages[qualified_name] = language
        if (twins := self._twin_languages.get(qualified_name)) is not None:
            twins.add(language)

    def mark_callable_params(
        self, qualified_name: QualifiedName, params: dict[str, int]
    ) -> None:
        if params:
            self._callable_params[qualified_name] = params

    def callable_params(self, qualified_name: QualifiedName) -> dict[str, int] | None:
        return self._callable_params.get(qualified_name)

    def reserve_qns(self, reservations: dict[QualifiedName, tuple[int, int]]) -> None:
        """Keep each plain name for the definition at its (line, col).

        Passes register one kind at a time, not in document order: Python's
        functions go before its classes, so a `def Tool` shim below `class
        Tool` took the plain name and the class, written first, took `@line`
        (issue #2621). A reserved name goes to that position when it
        registers; a definition above it still takes the plain name first,
        and one below takes the `@line` variant. Each call replaces the last
        file's reservations, which only ever name that file's definitions.
        """
        self._reserved = reservations

    def hold_unparsed(self, qualified_names: frozenset[QualifiedName]) -> None:
        """Keep the names the files a sync does not re-parse hold from the
        definitions it does, until the graph is read back into the registry.

        A fresh index meets every file's names as it registers; a sync reads
        the unchanged files' back only after its definition pass, so a
        re-parsed definition found a name an unchanged file holds free and
        kept it where a fresh index gives the `@line` variant (issue #3946).
        Each call replaces the last; an empty set lifts them.
        """
        self._unparsed = qualified_names
        self._held_taken = set()

    def held_taken(self) -> frozenset[QualifiedName]:
        """The held names a registration since the hold met and so took
        the `@line` variant of."""
        return frozenset(self._held_taken)

    @staticmethod
    def _natural_leaf(qualified_name: QualifiedName) -> str:
        return qn_markers.strip_dup_marker(qualified_name).rsplit(cs.SEPARATOR_DOT, 1)[
            -1
        ]

    def mark_property(self, qualified_name: QualifiedName) -> None:
        self._properties.add(qualified_name)
        self._property_names.add(self._natural_leaf(qualified_name))

    def is_property(self, qualified_name: QualifiedName) -> bool:
        return qualified_name in self._properties

    def property_names(self) -> set[str]:
        return self._property_names

    def mark_python_accessor(
        self, qualified_name: QualifiedName, decorators: Iterable[str]
    ) -> None:
        # A property's variants have the same name. The decorator, not
        # the order the graph restores the definitions in, names the role.
        for decorator in decorators:
            owner, _, role = decorator.removeprefix(cs.DECORATOR_AT).rpartition(
                cs.SEPARATOR_DOT
            )
            if role in cs.PY_PROPERTY_ACCESSOR_ATTRS and owner.rsplit(
                cs.SEPARATOR_DOT, 1
            )[-1] == self._natural_leaf(qualified_name):
                self.mark_property(qualified_name)
                self._python_accessors[qualified_name] = role
                return

    def python_property_target(
        self, qualified_name: QualifiedName, role: str
    ) -> QualifiedName | None:
        # In source order, as definitions can arrive in another one during
        # rehydration. @x.getter replaces the getter but leaves its setter
        # intact, while a new @property, or a plain def, starts again.
        roles: dict[str, QualifiedName] = {}
        for variant in sorted(
            self.variants(qualified_name),
            key=lambda name: qn_markers.marker_position(name) or (0, 0),
        ):
            accessor = self._python_accessors.get(variant)
            if accessor is None:
                roles.clear()
            if accessor is not None or self.is_property(variant):
                roles[accessor or cs.PY_PROPERTY_GETTER] = variant
        return roles.get(role)

    def mark_setter(self, qualified_name: QualifiedName) -> None:
        self._setters.add(qualified_name)
        self._setter_names.add(self._natural_leaf(qualified_name))

    def is_setter(self, qualified_name: QualifiedName) -> bool:
        return qualified_name in self._setters

    def setter_names(self) -> set[str]:
        return self._setter_names

    def mark_static(self, qualified_name: QualifiedName) -> None:
        self._statics.add(qualified_name)

    def is_static(self, qualified_name: QualifiedName) -> bool:
        return qualified_name in self._statics

    def mark_object_member(self, qualified_name: QualifiedName) -> None:
        self._object_members.add(qualified_name)

    def is_object_member(self, qualified_name: QualifiedName) -> bool:
        return qualified_name in self._object_members

    def mark_object_binding(
        self, qualified_name: QualifiedName, binding_qn: QualifiedName, key: str
    ) -> None:
        """Record that `binding.key` names this object member.

        `const api = { fetchUser() {} }` registers `fetchUser` under its scope,
        without the object's name; this is how `api.fetchUser()` finds it.
        """
        # A member bound before under another name (the object renamed)
        # leaves that binding first.
        if self._object_binding_of.get(qualified_name) != (binding_qn, key):
            self._forget_object_binding(qualified_name)
        self._object_bindings.setdefault(binding_qn, {}).setdefault(key, set()).add(
            qualified_name
        )
        self._object_binding_of[qualified_name] = (binding_qn, key)

    def object_binding_member(
        self, binding_qn: QualifiedName, key: str
    ) -> QualifiedName | None:
        # Two literals bound to one name in sibling blocks of a function
        # share its qn, and which one a call means is not known here, so
        # neither is chosen (bot review on PR #3118).
        members = self._object_bindings.get(binding_qn, {}).get(key)
        if not members or len(members) != 1:
            return None
        return next(iter(members))

    def has_object_bindings(self) -> bool:
        return bool(self._object_bindings)

    def has_object_binding(self, binding_qn: QualifiedName) -> bool:
        return binding_qn in self._object_bindings

    def mark_abstract(self, qualified_name: QualifiedName) -> None:
        self._abstracts.add(qualified_name)

    def is_abstract(self, qualified_name: QualifiedName) -> bool:
        return qualified_name in self._abstracts

    def mark_module_private(self, qualified_name: QualifiedName) -> None:
        self._module_private.add(qualified_name)

    def is_module_private(self, qualified_name: QualifiedName) -> bool:
        return qualified_name in self._module_private

    def mark_rust_visibility(self, qualified_name: QualifiedName, path: str) -> None:
        self._rust_visibility[qualified_name] = path

    def rust_visibility(self, qualified_name: QualifiedName) -> str | None:
        return self._rust_visibility.get(qualified_name)

    def mark_body_scoped_name(self, qualified_name: QualifiedName) -> None:
        self._body_scoped_names.add(qualified_name)

    def is_body_scoped_name(self, qualified_name: QualifiedName) -> bool:
        return qualified_name in self._body_scoped_names

    def mark_internal_linkage(
        self, qualified_name: QualifiedName, module_qn: str
    ) -> None:
        self._internal_linkage[qualified_name] = module_qn

    def internal_linkage_module(self, qualified_name: QualifiedName) -> str | None:
        """The module defining `qualified_name` if it has internal linkage."""
        return self._internal_linkage.get(qualified_name)

    def mark_same_definition(self, first: QualifiedName, second: QualifiedName) -> None:
        if first != second:
            self._same_definition.setdefault(first, set()).add(second)
            self._same_definition.setdefault(second, set()).add(first)

    def same_definition(self, qualified_name: QualifiedName) -> set[QualifiedName]:
        return self._same_definition.get(qualified_name, set())

    def register_unique_qn(
        self,
        natural_qn: QualifiedName,
        start_line: int,
        start_col: int = 0,
        kind: NodeType | None = None,
        origin: str | None = None,
    ) -> QualifiedName:
        """A name for this definition that no other definition holds.

        The line alone named two same-line twins identically, so they became
        one node and one of them left the graph (issue #1071). The column
        joins only for a definition at a DIFFERENT column on a line already
        claimed, which keeps every variant that was already unique spelled the
        way it always was, and keeps the call idempotent: two passes
        registering one definition must agree on its name, not mint a second.

        `kind` is passed only by languages with separate type and value
        declaration spaces (TypeScript): there a definition from the other
        space keeps the natural name under its own label (see
        `claim_other_space`). Without it every collision is a duplicate.

        `origin`, the declaring file, is passed where one natural name spans
        files (a Go method `t_linux.go` and `t_windows.go` each declare at
        line 3): there the same line and column in another file is another
        definition, and takes the next free column slot past the real ones.
        """
        # A definition written above this one but registered by a later pass
        # is still owed the plain name (issue #2621, see `reserve_qns`).
        held = self._reserved.get(natural_qn, (start_line, start_col))
        free = natural_qn not in self._entries
        if free and natural_qn in self._unparsed:
            self._held_taken.add(natural_qn)
        elif free and held >= (start_line, start_col):
            return natural_qn
        if kind is not None and self.claim_other_space(natural_qn, kind):
            return natural_qn
        variant = f"{natural_qn}{cs.DUP_QN_MARKER}{start_line}"
        claimed_col = self._variant_columns.setdefault(variant, start_col)
        if claimed_col != start_col:
            variant = f"{variant}{cs.DUP_QN_COLUMN_MARKER}{start_col}"
        if origin is not None:
            variant = self._variant_from(
                variant, natural_qn, start_line, start_col, origin
            )
        bucket = self._duplicates.setdefault(natural_qn, [natural_qn])
        if variant not in bucket:
            bucket.append(variant)
        return variant

    def _variant_from(
        self,
        variant: QualifiedName,
        natural_qn: QualifiedName,
        start_line: int,
        start_col: int,
        origin: str,
    ) -> QualifiedName:
        # `variant`, unless another file holds it: then the first column slot
        # past any real column (`@3_10000`) that this file holds or none does.
        slot = 0
        while self._variant_origins.setdefault(variant, origin) != origin:
            slot += 1
            variant = (
                f"{natural_qn}{cs.DUP_QN_MARKER}{start_line}"
                f"{cs.DUP_QN_COLUMN_MARKER}{start_col + _ORIGIN_SLOT * slot}"
            )
        return variant

    def held_name(self, qualified_name: QualifiedName) -> HeldName:
        """`qualified_name` as another engine takes it into its naming: its
        natural name and, for a variant, the line it names, the column that
        line is claimed at and the file it carried. The claims are the
        registry's final ones, so the engine can hold the name before any
        registration of its own whatever order Python registered them in."""
        natural = qn_markers.natural_qn(qualified_name)
        line = qn_markers.marker_line(qualified_name)
        if qualified_name == natural or line is None:
            return HeldName(qualified_name, natural, 0, 0, None)
        claim = f"{natural}{cs.DUP_QN_MARKER}{line}"
        return HeldName(
            qualified_name,
            natural,
            line,
            self._variant_columns.get(claim, 0),
            self._variant_origins.get(qualified_name),
        )

    def replace_definitions(
        self,
        dropped: Collection[QualifiedName],
        adopted: Iterable[EngineDefinition],
        held: Iterable[HeldName] = (),
        languages: Iterable[cs.SupportedLanguage] | None = None,
    ) -> None:
        """Hold another engine's definitions in place of `dropped`.

        The Rust engine registers a language's definitions itself, with
        `register_unique_qn`'s rules, and hands them back in the order it
        made them (docs/reports/PHASE3_GO.md, section 3). What `dropped`
        registered leaves every name it was found by; a name the engine took
        as well keeps its place in the registry. The duplicate buckets and
        the lines and files each variant claimed are rebuilt from the
        engine's order, as registering them here would have built them, so a
        later registration of one of these names is numbered as it would be
        on a registry that had registered them itself.

        `held` are the names other languages' definitions hold, which the
        engine named around (`held_name`): they stay as they are, and their
        variants' claims and places in their buckets are made again first.

        With `languages`, each definition's, they are recorded as theirs, and
        a type and a value of one name keep it both (TypeScript's
        declaration spaces, `claim_other_space`). So does another language's
        type whose name a value of `dropped` shared: it keeps the name beside
        the engine's value, or alone once the engine has none.
        """
        adopted = list(adopted)
        taken = {entry.qualified_name for entry in adopted}
        naturals = {qn_markers.natural_qn(qn) for qn in dropped}
        naturals.update(entry.natural for entry in adopted)
        others = self._types_of_others(dropped)
        self._forget_definitions(dropped, taken)
        self._forget_variants(naturals)
        for name in held:
            if name.natural in naturals:
                self._claim_variant(
                    name.qualified_name,
                    name.natural,
                    name.line,
                    name.column,
                    name.origin,
                )
        if languages is None:
            for entry in adopted:
                self._adopt_definition(entry)
        else:
            for name in taken | set(dropped):
                self._type_twins.pop(name, None)
                self._twin_languages.pop(name, None)
            self._adopt_in_languages(adopted, languages, dropped)
        for name, (kind, language) in others.items():
            self._keep_type(name, kind, language)

    def _adopt_in_languages(
        self,
        adopted: Iterable[EngineDefinition],
        languages: Iterable[cs.SupportedLanguage],
        dropped: Collection[QualifiedName],
    ) -> None:
        adopting: set[QualifiedName] = set()
        for entry, language in zip(adopted, languages, strict=True):
            name = entry.qualified_name
            with self.in_language(language):
                # Its entry is another definition's, one of these or another
                # language's, and no name it held itself before.
                if name in adopting or name not in dropped:
                    self.claim_other_space(name, entry.label)
                self._adopt_definition(entry)
            adopting.add(name)

    def _types_of_others(
        self, names: Iterable[QualifiedName]
    ) -> dict[QualifiedName, tuple[NodeType, cs.SupportedLanguage]]:
        """The type each of `names` shares its name with (`claim_other_space`)
        where it is another language family's, with that language."""
        found: dict[QualifiedName, tuple[NodeType, cs.SupportedLanguage]] = {}
        for name in names:
            if (kind := self._type_twins.get(name)) is None:
                continue
            if (own := self._languages.get(name)) is None:
                continue
            family = language_family(own)
            for language in self._twin_languages.get(name, ()):
                if language is not None and language not in family:
                    found[name] = kind, language
        return found

    def _keep_type(
        self, name: QualifiedName, kind: NodeType, language: cs.SupportedLanguage
    ) -> None:
        # `language`'s type under a name whose value was handed back: beside
        # the new value, or the name's own entry where there is none. A type
        # that took the name holds its only place.
        with self.in_language(language):
            if name not in self._entries or self.claim_other_space(name, kind):
                self.insert(name, kind)

    def _forget_definitions(
        self,
        dropped: Collection[QualifiedName],
        taken: Collection[QualifiedName],
    ) -> None:
        # What `dropped` registered leaves the registry and every simple name
        # it was found by; a name the engine took as well keeps its place.
        for qualified_name in dropped:
            if qualified_name not in taken:
                del self[qualified_name]
        if self._simple_name_lookup is None:
            return
        for name, qualified_names in self._simple_name_lookup.items():
            if not qualified_names.isdisjoint(dropped):
                qualified_names.difference_update(dropped)
                self._invalidate_ending_with_cache(name)

    def _forget_variants(self, naturals: Collection[QualifiedName]) -> None:
        # The buckets and claims are rebuilt from the engine's order.
        for natural in naturals:
            self._duplicates.pop(natural, None)
        for claims in (self._variant_columns, self._variant_origins):
            for variant in [v for v in claims if qn_markers.natural_qn(v) in naturals]:
                del claims[variant]

    def _adopt_definition(self, entry: EngineDefinition) -> None:
        self.insert(entry.qualified_name, entry.label)
        if self._simple_name_lookup is not None:
            self._simple_name_lookup[entry.name].add(entry.qualified_name)
        self._invalidate_ending_with_cache(entry.name)
        self._claim_variant(
            entry.qualified_name, entry.natural, entry.line, entry.column, entry.origin
        )

    def _claim_variant(
        self,
        qualified_name: QualifiedName,
        natural: QualifiedName,
        line: int,
        column: int,
        origin: str | None,
    ) -> None:
        # A variant's place in its bucket and its claims, as registering it
        # would have made them.
        if qualified_name == natural:
            return
        bucket = self._duplicates.setdefault(natural, [natural])
        if qualified_name not in bucket:
            bucket.append(qualified_name)
        line_variant = f"{natural}{cs.DUP_QN_MARKER}{line}"
        self._variant_columns.setdefault(line_variant, column)
        if origin is not None:
            self._variant_origins.setdefault(qualified_name, origin)

    def restore_variant(self, qualified_name: QualifiedName) -> None:
        """Rejoin a `@line` variant read back from the graph to its natural qn.

        Parsing records the bucket as `register_unique_qn` mints the name, but
        an incremental run reads the definitions of files it did not re-parse
        back from the graph instead. Without the bucket `variants` answered
        the natural qn alone there, so a re-parsed caller bound one target
        where a clean index fans out to every same-named definition (issue
        #2403). A name without a trailing marker is not a variant.
        """
        natural = qn_markers.natural_qn(qualified_name)
        if natural == qualified_name:
            return
        bucket = self._duplicates.setdefault(natural, [natural])
        if qualified_name in bucket:
            return
        bucket.append(qualified_name)
        # Graph rows arrive in no fixed order. Parsing mints variants in
        # document order and readers take the head as the natural qn, so keep
        # it first and the rest by position: the list then reads the same
        # whichever files this run happened to re-parse.
        bucket[1:] = sorted(bucket[1:], key=_variant_position)

    def claim_other_space(self, natural_qn: QualifiedName, kind: NodeType) -> bool:
        """Let `kind` share `natural_qn` if its holder is in the other space.

        TypeScript lets `type input<T>` and `function input` coexist, and Zod
        v4 relies on it. They are two entities, not two definitions of one:
        suffixing the second `@line` made every call fan out as `overload`
        over a Type, and the fan-outs that do not check kinds sent CALLS rows
        at it (issue #2520). The graph's uniqueness is per label, so both keep
        the natural name. The value keeps the entry, since calls and
        instantiations resolve through it; the type is held beside it. A
        value arriving second takes the entry over, which is what lets
        `class Box` keep its name after an earlier `interface Box`.

        False, changing nothing, for a free name, a name both spaces already
        hold, or a holder in the same space (a genuine duplicate).
        """
        held = self._entries.get(natural_qn)
        if held is None or natural_qn in self._type_twins:
            return False
        incoming_is_type = kind in TYPE_SPACE_KINDS
        if incoming_is_type == (held in TYPE_SPACE_KINDS):
            return False
        self._type_twins[natural_qn] = kind if incoming_is_type else held
        languages = {self._languages.get(natural_qn)}
        if self._language is not None:
            languages.add(self._language)
        self._twin_languages[natural_qn] = languages
        return True

    def type_kind(self, qualified_name: QualifiedName) -> NodeType | None:
        """The kind a TYPE position binds `qualified_name` to.

        The type-space twin when a value shares the name (issue #2520),
        otherwise the registered kind, as `get` gives it.
        """
        twin = self._type_twins.get(qualified_name)
        return twin if twin is not None else self._entries.get(qualified_name)

    def variants(self, qualified_name: QualifiedName) -> list[QualifiedName]:
        """Every definition sharing `qualified_name`'s natural name, the
        natural first, in the family `in_language` resolves for.

        A bucket holds every language's `@line` variants, but only those of
        one family are duplicates of each other (build variants, overloads,
        redefinitions); another language's namesake is a different entity.
        A definition of unknown language stays, and a bucket with nothing in
        the family is answered whole, as before the languages were told
        apart.
        """
        bucket = self._duplicates.get(qualified_name)
        if bucket is None:
            return [qualified_name]
        if (family := self._family) is None:
            return bucket
        languages = self._languages
        own = [
            qn
            for qn in bucket
            if (language := languages.get(qn)) is None or language in family
        ]
        return own or bucket

    def register_overload_qn(
        self,
        natural_qn: QualifiedName,
        signature: OverloadSignature,
        start_line: int,
        start_col: int = 0,
        declared_in_class: bool = False,
    ) -> QualifiedName:
        """The name of one C++ member overload (issue #2455).

        A C++ member is written twice, declared in its class and defined out
        of it, often in another file, and both must land on one node; but
        `register_unique_qn` would give the second sighting an `@line` of its
        own, which is why C++ members skipped it and every overload merged
        into one node. Keying on the signature keeps both properties: the
        first overload keeps the plain name, as a member that is not
        overloaded always did, and each other overload gets `@<line>` of the
        place it is first seen, which is its in-class declaration whenever
        the class body was parsed.
        """
        held = [qn for qn in self.variants(natural_qn) if qn in self._entries]
        for qn in held:
            if (known := self._overloads.get(qn)) and known.text == signature.text:
                return self._record_overload(qn, signature, declared_in_class)
        # A holder with no signature on record (a member whose parameter list
        # could not be read, or a graph written before overloads were told
        # apart) stands for every overload, as it did. It stays unrecorded so
        # the next overload lands on it too.
        if unrecorded := [qn for qn in held if qn not in self._overloads]:
            return unrecorded[0]
        qualified_name = self._matching_declaration(
            held, signature, declared_in_class
        ) or self.register_unique_qn(natural_qn, start_line, start_col)
        return self._record_overload(qualified_name, signature, declared_in_class)

    def _record_overload(
        self,
        qualified_name: QualifiedName,
        signature: OverloadSignature,
        declared_in_class: bool,
    ) -> QualifiedName:
        self._overloads.setdefault(qualified_name, signature)
        if declared_in_class:
            self._declared_overloads.add(qualified_name)
        return qualified_name

    def _matching_declaration(
        self,
        held: list[QualifiedName],
        signature: OverloadSignature,
        declared_in_class: bool,
    ) -> QualifiedName | None:
        # Two members written in one class body are two overloads.
        if declared_in_class:
            return None
        # An out-of-class definition must define a member its class declares,
        # so one that matches no declaration verbatim is a respelling
        # (`string` for `std::string` under a using-directive, `int` for a
        # `Count` typedef) of one of them, when the spelling settles which.
        return pick_overload(
            signature,
            [
                (qn, self._overloads[qn])
                for qn in held
                if qn in self._declared_overloads
            ],
        )

    def overload_signature(
        self, qualified_name: QualifiedName
    ) -> OverloadSignature | None:
        return self._overloads.get(qualified_name)

    def restore_overload(
        self,
        qualified_name: QualifiedName,
        signature_text: str,
        declared_in_class: bool,
    ) -> None:
        """Re-record an overload read back from the graph on an incremental run.

        Without it, a definition re-parsed beside an unchanged header could
        not tell which of the class's overloads it defines, and a call from
        the re-parsed file would see only the plain-named one.
        """
        # The arity is read off the text: without it two read-back
        # declarations of different arity could not be told apart for a
        # respelled definition, and it would mint a node a clean index has not.
        self._overloads.setdefault(
            qualified_name, overload_signature_from_text(signature_text)
        )
        # Only a member its class body declared is a declaration a definition
        # may pair with by respelling. One known only from a definition is
        # just that definition, and treating it as declared would hand a
        # different overload defined beside it the same node.
        if declared_in_class:
            self._declared_overloads.add(qualified_name)
        # The `@line` overload rejoins its natural qn as any read-back variant
        # does (#2403): once, and in line order whatever order rows arrive in.
        self.restore_variant(qualified_name)

    def insert(self, qualified_name: QualifiedName, func_type: NodeType) -> None:
        qualified_name = sys.intern(qualified_name)
        held = self._entries.get(qualified_name)
        if (
            held is not None
            and held != func_type
            and self._type_twins.get(qualified_name) == func_type
        ):
            # The type-space twin registering under the value's name: the
            # value keeps the entry, and the trie already holds the name.
            return
        self._entries[qualified_name] = func_type
        self._invalidate_lua_modules(qualified_name)
        if self._language is not None:
            self._languages[qualified_name] = self._language

        simple_name = qualified_name.rsplit(cs.SEPARATOR_DOT, 1)[-1]
        if self._simple_name_lookup is not None:
            self._simple_name_lookup[simple_name].add(qualified_name)
        self._invalidate_ending_with_cache(simple_name)

        parts = qualified_name.split(cs.SEPARATOR_DOT)
        current: TrieNode = self.root

        for part in parts:
            if part not in current:
                current[part] = {}
            child = current[part]
            assert isinstance(child, dict)
            current = child

        current[cs.TRIE_TYPE_KEY] = func_type
        current[cs.TRIE_QN_KEY] = qualified_name

    def index_name(self, qualified_name: QualifiedName, name: str) -> None:
        """Make `qualified_name` findable by `name` too.

        `insert` indexes a qn's last segment, which for a signature-suffixed
        qn (`ILog.Info(string)`) or a duplicate's variant (`sep@7`) is not
        the definition's name. Parsing indexes the name as well; a definition
        read back from the graph comes through here (issues #3261, #2403). An
        empty name indexes nothing.
        """
        if not name:
            return
        if self._simple_name_lookup is not None:
            self._simple_name_lookup[name].add(qualified_name)
        self._invalidate_ending_with_cache(name)

    def invalidate_name(self, name: str) -> None:
        """Drop a `find_ending_with` answer cached for `name`.

        For a caller that removes qns from the simple-name index itself:
        `__delitem__` invalidates only a qn's last segment, never the name
        `index_name` or a parser added it under (`Info` for
        `ILog.Info(string)`).
        """
        self._invalidate_ending_with_cache(name)

    def get(
        self, qualified_name: QualifiedName, default: NodeType | None = None
    ) -> NodeType | None:
        return self._entries.get(qualified_name, default)

    def __contains__(self, qualified_name: QualifiedName) -> bool:
        return qualified_name in self._entries

    def __getitem__(self, qualified_name: QualifiedName) -> NodeType:
        return self._entries[qualified_name]

    def __setitem__(self, qualified_name: QualifiedName, func_type: NodeType) -> None:
        self.insert(qualified_name, func_type)

    def _drop_indexed_mark(
        self,
        qualified_name: QualifiedName,
        natural_simple: str,
        marks: set[QualifiedName],
        names: set[str],
    ) -> None:
        if qualified_name not in marks:
            return
        marks.discard(qualified_name)
        if not any(self._natural_leaf(m) == natural_simple for m in marks):
            names.discard(natural_simple)

    def _forget_duplicate(self, qualified_name: QualifiedName) -> None:
        for natural, bucket in list(self._duplicates.items()):
            if qualified_name in bucket:
                bucket.remove(qualified_name)
                if len(bucket) <= 1:
                    self._duplicates.pop(natural, None)

    def _forget_sources(self, qualified_name: QualifiedName) -> None:
        for path in self._sources.pop(qualified_name, ()):
            names = self._by_source[path]
            names.discard(qualified_name)
            if not names:
                del self._by_source[path]

    def __delitem__(self, qualified_name: QualifiedName) -> None:
        if qualified_name not in self._entries:
            return

        del self._entries[qualified_name]
        self._invalidate_lua_modules(qualified_name)
        self._duplicates.pop(qualified_name, None)
        self._type_twins.pop(qualified_name, None)
        self._twin_languages.pop(qualified_name, None)
        # The line this variant claimed is free again, so the next definition
        # written there takes the plain `@line` rather than inheriting a column
        # from something the graph no longer holds. Without this the name a
        # definition gets depends on what was indexed before it.
        self._variant_columns.pop(qualified_name, None)
        self._variant_origins.pop(qualified_name, None)
        self._overloads.pop(qualified_name, None)
        self._declared_overloads.discard(qualified_name)
        self._forget_duplicate(qualified_name)
        simple_name = qualified_name.rsplit(cs.SEPARATOR_DOT, 1)[-1]

        natural_simple = self._natural_leaf(qualified_name)
        self._drop_indexed_mark(
            qualified_name, natural_simple, self._properties, self._property_names
        )
        self._python_accessors.pop(qualified_name, None)
        self._statics.discard(qualified_name)
        self._drop_indexed_mark(
            qualified_name, natural_simple, self._setters, self._setter_names
        )
        self._object_members.discard(qualified_name)
        self._forget_object_binding(qualified_name)
        self._abstracts.discard(qualified_name)
        self._module_private.discard(qualified_name)
        self._rust_visibility.pop(qualified_name, None)
        self._body_scoped_names.discard(qualified_name)
        self._internal_linkage.pop(qualified_name, None)
        self._callable_params.pop(qualified_name, None)
        self._languages.pop(qualified_name, None)
        self._forget_sources(qualified_name)
        self._forget_same_definition(qualified_name)

        self._invalidate_ending_with_cache(simple_name)
        self._drop_member_alias_target(qualified_name)
        self.set_non_method_members(qualified_name, ())

        if self._simple_name_lookup is not None:
            if simple_name in self._simple_name_lookup:
                self._simple_name_lookup[simple_name].discard(qualified_name)

        parts = qualified_name.split(cs.SEPARATOR_DOT)
        self._cleanup_trie_path(parts, self.root)

    def _forget_object_binding(self, qualified_name: QualifiedName) -> None:
        # Drop the `binding.key` entry mark_object_binding recorded for a
        # removed object member, and the binding once it has no members left.
        if (bound := self._object_binding_of.pop(qualified_name, None)) is None:
            return
        binding_qn, key = bound
        members = self._object_bindings.get(binding_qn, {})
        if (named := members.get(key)) is not None:
            named.discard(qualified_name)
            if not named:
                del members[key]
        if not members:
            self._object_bindings.pop(binding_qn, None)

    def _forget_same_definition(self, qualified_name: QualifiedName) -> None:
        for other in self._same_definition.pop(qualified_name, set()):
            if partners := self._same_definition.get(other):
                partners.discard(qualified_name)
                if not partners:
                    del self._same_definition[other]

    def _cleanup_trie_path(self, parts: list[str], node: TrieNode) -> bool:
        if not parts:
            node.pop(cs.TRIE_QN_KEY, None)
            node.pop(cs.TRIE_TYPE_KEY, None)
            return not node

        part = parts[0]
        if part not in node:
            return False

        child = node[part]
        assert isinstance(child, dict)
        if self._cleanup_trie_path(parts[1:], child):
            del node[part]

        is_endpoint = cs.TRIE_QN_KEY in node
        # A child is any node below, named like a dunder (`__hidden__`) or
        # not: only the endpoint's own keys hold anything else. Counting
        # dunder-named parts out pruned a branch whose only definitions sat
        # under one, which left them registered but out of the trie.
        has_children = any(isinstance(below, dict) for below in node.values())
        return not has_children and not is_endpoint

    def _navigate_to_prefix(self, prefix: str) -> TrieNode | None:
        parts = prefix.split(cs.SEPARATOR_DOT) if prefix else []
        current: TrieNode = self.root
        for part in parts:
            if part not in current:
                return None
            child = current[part]
            assert isinstance(child, dict)
            current = child
        return current

    def _collect_from_subtree(
        self,
        node: TrieNode,
        filter_fn: Callable[[QualifiedName], bool] | None = None,
    ) -> list[tuple[QualifiedName, NodeType]]:
        results: list[tuple[QualifiedName, NodeType]] = []

        def dfs(n: TrieNode) -> None:
            if cs.TRIE_QN_KEY in n:
                qn = n[cs.TRIE_QN_KEY]
                func_type = n[cs.TRIE_TYPE_KEY]
                assert isinstance(qn, str) and isinstance(func_type, NodeType)
                if filter_fn is None or filter_fn(qn):
                    results.append((qn, func_type))

            for key, child in n.items():
                if isinstance(child, dict) and not key.startswith(
                    cs.TRIE_INTERNAL_PREFIX
                ):
                    dfs(child)

        dfs(node)
        return results

    def keys(self) -> KeysView[QualifiedName]:
        return self._entries.keys()

    def items(self) -> ItemsView[QualifiedName, NodeType]:
        return self._entries.items()

    def __len__(self) -> int:
        return len(self._entries)

    def _find_with_prefix_and_suffix_indexed(
        self, prefix: str, suffix: str, suffix_pattern: str
    ) -> list[QualifiedName]:
        assert self._simple_name_lookup is not None
        tail = suffix.rsplit(cs.SEPARATOR_DOT, 1)[-1]
        bucket = self._simple_name_lookup.get(tail)
        if not bucket:
            return []
        if not prefix:
            return sorted(
                qn
                for qn in bucket
                if qn in self._entries and qn.endswith(suffix_pattern)
            )
        prefix_dot = f"{prefix}{cs.SEPARATOR_DOT}"
        return sorted(
            qn
            for qn in bucket
            if qn in self._entries
            and qn.endswith(suffix_pattern)
            and (qn == prefix or qn.startswith(prefix_dot))
        )

    def find_with_prefix_and_suffix(
        self, prefix: str, suffix: str
    ) -> list[QualifiedName]:
        suffix_pattern = f"{cs.SEPARATOR_DOT}{suffix}"
        if self._simple_name_lookup is not None:
            return self._find_with_prefix_and_suffix_indexed(
                prefix, suffix, suffix_pattern
            )
        node = self._navigate_to_prefix(prefix)
        if node is None:
            return []
        matches = self._collect_from_subtree(
            node, lambda qn: qn.endswith(suffix_pattern)
        )
        return [qn for qn, _ in matches]

    def lua_module_members(self, module: str, name: str) -> list[QualifiedName]:
        """Index a returned table's `M.f` and `M:f` once per Lua module.

        The caller has already tried its known alias. The alias-free lookup
        needs every matching table (for ambiguity), but no nested members.
        """
        if module not in self._lua_module_members:
            by_name: dict[str, list[QualifiedName]] = {}
            prefix = f"{module}{cs.SEPARATOR_DOT}"
            for qn, _ in self.find_with_prefix(module):
                if qn == module:
                    continue
                table, dot, member = qn.removeprefix(prefix).partition(cs.SEPARATOR_DOT)
                if not dot:
                    member = table.partition(cs.LUA_METHOD_SEPARATOR)[2]
                if member and cs.SEPARATOR_DOT not in member:
                    by_name.setdefault(member, []).append(qn)
            self._lua_module_members[module] = by_name
        return list(self._lua_module_members[module].get(name, ()))

    def _invalidate_lua_modules(self, qn: QualifiedName) -> None:
        if not self._lua_module_members:
            return
        # The table is either part of the final segment (M:f) or its own
        # segment (M.f). No other cached module can contain this member.
        owner, _, leaf = qn.rpartition(cs.SEPARATOR_DOT)
        if cs.LUA_METHOD_SEPARATOR in leaf:
            self._lua_module_members.pop(owner, None)
        self._lua_module_members.pop(owner.rpartition(cs.SEPARATOR_DOT)[0], None)

    def _invalidate_ending_with_cache(self, simple_name: str) -> None:
        if not self._ending_with_cache:
            return
        self._ending_with_cache.pop(simple_name, None)
        # dotted suffixes are cached too (#513); a qn can only end with a
        # dotted key whose last segment is its own simple name, so only that
        # bucket is consulted. Dropping the whole bucket over-invalidates
        # (keys the qn does not end with are recomputed on the next lookup),
        # which is cheap and never wrong.
        for key in self._ending_with_tails.pop(simple_name, ()):
            self._ending_with_cache.pop(key, None)

    def find_ending_with(self, suffix: str) -> list[QualifiedName]:
        cached = self._ending_with_cache.get(suffix)
        if cached is not None:
            return cached
        if self._simple_name_lookup is not None:
            if suffix in self._simple_name_lookup:
                result = sorted(self._simple_name_lookup[suffix])
            elif cs.SEPARATOR_DOT in suffix:
                # #513 / #3823: a dotted suffix ("Class.method") shares its last
                # dot-segment with every matching qn, which insert() indexes in
                # _simple_name_lookup; filter that bucket instead of scanning all
                # entries.
                tail = suffix.rsplit(cs.SEPARATOR_DOT, 1)[1]
                suffix_pattern = f"{cs.SEPARATOR_DOT}{suffix}"
                result = sorted(
                    qn
                    for qn in self._simple_name_lookup.get(tail, ())
                    if qn in self._entries and qn.endswith(suffix_pattern)
                )
            else:
                # dot-free miss is authoritative: insert() indexes every
                # entry's last segment, so nothing can end with ".suffix".
                result = []
        else:
            result = sorted(
                qn for qn in self._entries.keys() if qn.endswith(f".{suffix}")
            )
        self._ending_with_cache[suffix] = result
        if cs.SEPARATOR_DOT in suffix:
            tail = suffix.rsplit(cs.SEPARATOR_DOT, 1)[-1]
            self._ending_with_tails.setdefault(tail, set()).add(suffix)
        return result

    def find_with_prefix(self, prefix: str) -> list[tuple[QualifiedName, NodeType]]:
        node = self._navigate_to_prefix(prefix)
        return [] if node is None else self._collect_from_subtree(node)

    def names_under(self, prefix: str) -> list[QualifiedName]:
        """Every registered qn that is `prefix` or sits beneath it, read off
        the trie: a part named like a dunder (`__init__`) is a child too,
        which `find_with_prefix`'s walk passes over. An empty prefix names
        every qn."""
        node = self._navigate_to_prefix(prefix)
        found: list[QualifiedName] = []
        stack = [node] if node is not None else []
        while stack:
            current = stack.pop()
            if isinstance(qualified_name := current.get(cs.TRIE_QN_KEY), str):
                found.append(qualified_name)
            stack.extend(child for child in current.values() if isinstance(child, dict))
        return found

    def has_prefix(self, prefix: str) -> bool:
        """Whether anything is registered at or under `prefix`.

        `bool(find_with_prefix(...))` without the listing: it stops at the
        first entry, so asking about a 2,000-definition module costs the
        walk to its first one, not a copy of all of them (issue #2919).
        """
        node = self._navigate_to_prefix(prefix)
        return node is not None and self._subtree_has_entry(node)

    def _subtree_has_entry(self, node: TrieNode) -> bool:
        # Descends into a child before looking at its siblings: a module's
        # first child leads to an entry, so a wide module costs the walk down
        # to one, not a pass over all of its children.
        if cs.TRIE_QN_KEY in node:
            return True
        for key, child in node.items():
            if (
                isinstance(child, dict)
                and not key.startswith(cs.TRIE_INTERNAL_PREFIX)
                and self._subtree_has_entry(child)
            ):
                return True
        return False

    def add_member_alias(
        self, alias_qn: QualifiedName, target_qn: QualifiedName
    ) -> None:
        targets = self._member_aliases.setdefault(alias_qn, [])
        if target_qn not in targets:
            targets.append(target_qn)
        self._aliases_by_target.setdefault(target_qn, set()).add(alias_qn)
        class_qn, _, member = alias_qn.rpartition(cs.SEPARATOR_DOT)
        self._alias_holders.setdefault(member, set()).add(class_qn)

    def member_alias_targets(
        self, alias_qn: QualifiedName
    ) -> tuple[QualifiedName, ...]:
        return tuple(self._member_aliases.get(alias_qn, ()))

    def set_non_method_members(
        self, class_qn: QualifiedName, names: Iterable[str]
    ) -> None:
        for name in self._non_method_members.pop(class_qn, ()):
            holders = self._non_method_holders.get(name)
            if holders is not None:
                holders.discard(class_qn)
                if not holders:
                    del self._non_method_holders[name]
        if members := frozenset(names):
            self._non_method_members[class_qn] = members
            for name in members:
                self._non_method_holders.setdefault(name, set()).add(class_qn)

    def binds_non_method(self, class_qn: QualifiedName, member: str) -> bool:
        return member in self._non_method_members.get(class_qn, ())

    def non_method_holders(self, member: str) -> frozenset[QualifiedName]:
        return frozenset(self._non_method_holders.get(member, ()))

    def alias_holders(self, member: str) -> frozenset[QualifiedName]:
        return frozenset(self._alias_holders.get(member, ()))

    def _drop_member_alias_target(self, target_qn: QualifiedName) -> None:
        # A re-parsed file registers its aliases again with its methods, so a
        # removed method takes its alias entries with it.
        for alias_qn in self._aliases_by_target.pop(target_qn, ()):
            targets = self._member_aliases.get(alias_qn, [])
            if target_qn in targets:
                targets.remove(target_qn)
            if not targets:
                self._member_aliases.pop(alias_qn, None)
                self._drop_alias_holder(alias_qn)

    def _drop_alias_holder(self, alias_qn: QualifiedName) -> None:
        class_qn, _, member = alias_qn.rpartition(cs.SEPARATOR_DOT)
        if (holders := self._alias_holders.get(member)) is not None:
            holders.discard(class_qn)
            if not holders:
                del self._alias_holders[member]
