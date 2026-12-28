"""Follow a JS/TS import through the barrels that re-export it (issue #2464).

A library exposes its API through barrels (`lib/index.ts`): `export * from`,
`export { add as plus } from`, `export { default as times } from`, or an
import the barrel exports again. An importer's map names the barrel
(`lib.plus`), where nothing is registered; what the barrel exports under that
name is in its export table and its `export *` sources. Only exports are
followed: a barrel may import `foo` for its own use and export another `foo`.
"""

from __future__ import annotations

from bisect import bisect_left
from collections.abc import Collection, Iterator, Mapping
from collections.abc import Set as AbstractSet
from pathlib import Path
from typing import NamedTuple

from ... import constants as cs
from ...types_defs import FunctionRegistryTrieProtocol


class JsExport(NamedTuple):
    """What one name a JS/TS module exports stands for."""

    # `<module>.<binding>` for the module's own binding (`local`), or
    # `<source>.<name>` for another module's export it re-exports.
    target: str
    local: bool


class JsNamespaceExport(JsExport):
    """`export * as ns from "./x"`: the whole `x` module, whose qn may also
    spell another module's export, so the walk stops there (PR #3282)."""

    __slots__ = ()


class JsMemberExport(JsExport):
    """Export forwarding a property destructured from a CommonJS or module
    object (`const { default: fn } = require("./obj")`), so a `.default`
    target reads the property rather than an ES default import."""

    __slots__ = ()


def follow_js_reexports(
    qn: str,
    import_mapping: Mapping[str, Mapping[str, str]],
    exports: Mapping[str, Mapping[str, JsExport]],
    module_paths: Mapping[str, Path],
    function_registry: FunctionRegistryTrieProtocol,
    missing_files: Collection[str] = (),
    *,
    member: bool = False,
    member_imports: Mapping[str, AbstractSet[str]] | None = None,
    require_exported: bool = False,
) -> str:
    """Where the import of `qn` (`<module>.<name>`) leads through barrels.

    The registered definition the chain of barrels reaches, or the last name
    it reached when it ends anywhere else: a name no barrel exports, two star
    sources exporting it, a cycle, or `<module>.default` for a default export
    known by no name.
    """
    target, exported, _walked = _ReexportWalk(
        import_mapping,
        exports,
        module_paths,
        function_registry,
        missing_files,
        member_imports=member_imports,
        require_exported=require_exported,
    ).follow(qn, member=member)
    if require_exported and not exported:
        return ""
    return target


def js_ts_module_qn(module_qn: str, module_paths: Mapping[str, Path]) -> str | None:
    """The JS/TS module a specifier's qn names, else None.

    A specifier names `lib.ts` when it exists, else `lib/index.ts`. Only a
    JS/TS module's maps hold JS export semantics.
    """
    for candidate in (
        module_qn,
        f"{module_qn}{cs.SEPARATOR_DOT}{cs.JS_INDEX_STEM}",
    ):
        path = module_paths.get(candidate)
        if path is not None and path.suffix in cs.JS_TS_ALL_EXTENSIONS:
            return candidate
    return None


class _Step(NamedTuple):
    """A qn the walk reached: a module's export, or (`local`) one of its own
    bindings, or (`module`) a whole module a namespace export names."""

    qn: str
    local: bool
    module: bool = False
    member: bool = False


class _Walked(NamedTuple):
    """What a walk read of the path: whether it met a step on it, which cuts
    the walk there (`cut`), and which of the steps it met were on the path
    before the walk began (`met`), not entered by the walk itself."""

    cut: bool
    met: frozenset[_Step]

    def joined(self, other: _Walked) -> _Walked:
        return _Walked(self.cut or other.cut, self.met | other.met)


_UNCUT = _Walked(cut=False, met=frozenset())
_CUT = _Walked(cut=True, met=frozenset())

# What one lookup may keep of the walks cycles cut, counted in steps: the
# steps they met, the shared trails, and the steps a reuse copies onto the
# trail. A walk past it keeps and takes again no cut walk, and walks each
# as the walk before #4017 did, which changes no answer: some graphs (a long
# chain whose steps each meet another ancestor, many barrels re-exporting
# one long cut chain) would otherwise keep the square of their size (review
# on #4017). Converging barrels keep a few hundred steps.
_CUT_WALK_BUDGET = 100_000


class _CutWalk(NamedTuple):
    """A walk a cycle cut: where it ended (`qn`), the steps on the path before
    it that it met (`met`), and the steps it entered, with those of the cut
    walks it took again in place of walking them, each once: `trail` from
    `start` on.

    The cut walks of one `follow` share its trail, so a long cycle keeps one
    copy of its steps, not one per step it entered (review on #4017)."""

    qn: str
    exported: bool
    met: frozenset[_Step]
    trail: tuple[_Step, ...]
    start: int

    def size(self) -> int:
        return len(self.trail) - self.start

    def entered(self) -> Iterator[_Step]:
        # By index: `islice` would step through the shared steps before
        # `start` on every reuse (review on #4017).
        return (self.trail[at] for at in range(self.start, len(self.trail)))


class _SharedTrail:
    """The steps one `follow` entered, from its first step on, each once and
    in the order it last stands on the trail: what the walk from any of its
    steps entered is then a run of them to the end, so all its cut walks
    share one copy."""

    __slots__ = ("steps", "start", "_last", "_lasts")

    def __init__(self, trail: list[_Step], start: int) -> None:
        # Read from the end, each step is first seen where it last stands.
        steps: list[_Step] = []
        lasts: list[int] = []
        seen: set[_Step] = set()
        for at in range(len(trail) - 1, start - 1, -1):
            if trail[at] not in seen:
                seen.add(trail[at])
                steps.append(trail[at])
                lasts.append(at - start)
        steps.reverse()
        lasts.reverse()
        self.steps = tuple(steps)
        self.start = start
        self._lasts = lasts
        self._last = dict(zip(steps, lasts, strict=True))

    def first(self, place: int) -> int:
        # Where the steps the walk from `place` entered begin: those standing
        # on the trail at `place` or after it.
        return bisect_left(self._lasts, place - self.start)

    def not_entered(self, met: frozenset[_Step], place: int) -> frozenset[_Step]:
        # The steps of `met` the walk from `place` on did not enter itself:
        # those that stand nowhere on the trail from there.
        offset = place - self.start
        return frozenset(step for step in met if self._last.get(step, -1) < offset)


class _ReexportWalk:
    """One `follow_js_reexports` lookup.

    A module two `export *` paths reach is walked on each: the first path can
    end ambiguous where the second does not, so marking the module visited
    for the whole lookup lost the export the second path provides. Only a
    step on the current path stops a walk, which still ends every cycle.

    A walk reads the path only by asking whether a step is on it, so wherever
    each answer is the same it ends where it ended before. A walk that met no
    step on the path is settled for the lookup. A walk a cycle cut is kept
    with the steps it met and those it entered, and taken again while the
    path holds every step it met and none it entered: each answer is then the
    same. Barrels that converge on one barrel and lead back to an ancestor
    are so walked once each, not once per path to them (review on #4012).
    Both checks matter: reached again from a step it entered, a walk meets
    that step where it walked on from it before, and reached again once a
    step it met has left the path, it walks on from that step.
    """

    __slots__ = (
        "_imports",
        "_exports",
        "_modules",
        "_missing_files",
        "_registry",
        "_member_imports",
        "_require_exported",
        "_path",
        "_trail",
        "_settled",
        "_cut",
        "_kept",
    )

    def __init__(
        self,
        import_mapping: Mapping[str, Mapping[str, str]],
        exports: Mapping[str, Mapping[str, JsExport]],
        module_paths: Mapping[str, Path],
        function_registry: FunctionRegistryTrieProtocol,
        missing_files: Collection[str],
        *,
        member_imports: Mapping[str, AbstractSet[str]] | None = None,
        require_exported: bool = False,
    ) -> None:
        self._imports = import_mapping
        self._exports = exports
        self._modules = module_paths
        self._missing_files = missing_files
        self._registry = function_registry
        self._member_imports: Mapping[str, AbstractSet[str]] = member_imports or {}
        self._require_exported = require_exported
        self._path: set[_Step] = set()
        # The steps entered, in order, and in place of a cut walk taken again
        # the steps it entered: what a walk entered is the trail from its
        # first step on.
        self._trail: list[_Step] = []
        self._settled: dict[_Step, tuple[str, bool]] = {}
        self._cut: dict[_Step, _CutWalk] = {}
        self._kept = 0

    def follow(self, qn: str, *, member: bool = False) -> tuple[str, bool, _Walked]:
        # `qn` names a module's export, then possibly one of its own bindings
        # (`local`). Also says what the walk read of the path. A registered
        # export the module publishes for another binding does not end it.
        step = _Step(qn, local=False, member=self._effective_member(qn, member))
        places: list[int] = []
        walks: list[_Walked] = []
        end = _UNCUT
        exported = True
        while step.qn not in self._registry or (
            not step.local and self._not_own_export(step.qn)
        ):
            if (recalled := self._recall(step)) is not None:
                step, exported, end = recalled
                break
            self._path.add(step)
            places.append(len(self._trail))
            self._trail.append(step)
            following, walked = self._next(step)
            walks.append(walked)
            if following is None:
                exported = False
                break
            step = following
            if step.module:
                # A namespace (`export * as math from "./ops"`) has reached
                # its module. Walked on, `src.lib.ops` read as the `ops`
                # export of `src/lib/index.ts`, which may name another
                # module (bot review on PR #3282). Only a namespace stops
                # the walk: a named re-export landing on a qn that also
                # spells a file goes on.
                break
        return (
            step.qn,
            exported,
            self._leave(places, walks, end, step.qn, exported),
        )

    def _effective_member(self, qn: str, member: bool) -> bool:
        """Whether `member=True` changes the lookup for `qn`.

        Keeping `member=False` on steps that never touch `.default` on an
        `export =` module ensures cycle detection and cut-walk reuse treat
        equivalent steps identically.
        """
        if not member:
            return False
        current = qn
        while True:
            module_qn, separator, name = current.rpartition(cs.SEPARATOR_DOT)
            if not separator:
                return False
            barrel = js_ts_module_qn(module_qn, self._modules)
            if barrel is not None:
                return (
                    name == cs.TS_EXPORT_DEFAULT
                    and cs.TS_EXPORT_ASSIGNMENT_TOKEN in self._exports.get(barrel, {})
                )
            current = module_qn

    def _recall(self, step: _Step) -> tuple[_Step, bool, _Walked] | None:
        """Where the walk from `step` ends without walking it, if known: a
        settled walk, a cut walk whose every answer from the path would be
        the same, or `step` itself when the path holds it."""
        if (settled := self._settled.get(step)) is not None:
            settled_qn, settled_exported = settled
            return _Step(settled_qn, local=False), settled_exported, _UNCUT
        cut = self._cut.get(step)
        if cut is not None and self._reusable(cut):
            self._kept += cut.size()
            self._trail.extend(cut.entered())
            return (
                _Step(cut.qn, local=False),
                cut.exported,
                _Walked(cut=True, met=cut.met),
            )
        if step in self._path:
            return step, False, _Walked(cut=True, met=frozenset((step,)))
        return None

    def _reusable(self, cut: _CutWalk) -> bool:
        # Within the budget, and every answer the path gives it the same.
        return (
            self._kept + cut.size() <= _CUT_WALK_BUDGET
            and self._path.issuperset(cut.met)
            and self._path.isdisjoint(cut.entered())
        )

    def _leave(
        self,
        places: list[int],
        walks: list[_Walked],
        end: _Walked,
        qn: str,
        exported: bool,
    ) -> _Walked:
        # Each step entered ends where the walk does. It read what its own
        # `_next` read and what the steps after it read, and the steps it met
        # that it entered itself were not on the path before it.
        self._path.difference_update(self._trail[place] for place in places)
        walked = end
        shared: _SharedTrail | None = None
        for place, own in zip(reversed(places), reversed(walks), strict=True):
            walked = own.joined(walked)
            step = self._trail[place]
            if not walked.cut:
                self._settled[step] = (qn, exported)
                continue
            if self._kept >= _CUT_WALK_BUDGET:
                # No cut walk is kept or taken again past the budget, so
                # what this one met is never read.
                walked = _CUT
                continue
            if shared is None:
                # Made at the last step a cycle cut, once: every step
                # before it was cut too, as a cut walk's steps all are.
                shared = _SharedTrail(self._trail, places[0])
                self._kept += len(shared.steps)
            walked = _Walked(cut=True, met=shared.not_entered(walked.met, place))
            self._kept += len(walked.met)
            self._cut[step] = _CutWalk(
                qn, exported, walked.met, shared.steps, shared.first(place)
            )
        if places and (not walked.cut or self._kept >= _CUT_WALK_BUDGET):
            # A walk that met no step on the path ends the same wherever it
            # is reached, which is why it is settled, so the cut walks around
            # it need not stay off the steps it entered. Past the budget no
            # cut walk is kept, so nothing reads the trail again.
            del self._trail[places[0] :]
        return walked

    def _not_own_export(self, qn: str) -> bool:
        """Whether `qn` is not what its module exports under that name.

        Always skips `export { beta as renamed }` or `module.exports =
        { renamed: beta }` beside a local `renamed` (PR #2994). When
        `require_exported` is set, also looks past private declarations
        (`is_module_private`) and declarations omitted from the barrel's
        recorded export table so a local decoy cannot hide `export *`
        (Greptile P1, #4154).
        """
        if self._require_exported and self._registry.is_module_private(qn):
            return True
        module_qn, separator, name = qn.rpartition(cs.SEPARATOR_DOT)
        barrel = js_ts_module_qn(module_qn, self._modules) if separator else None
        if barrel is None:
            return self._require_exported
        exports = self._exports.get(barrel)
        if not exports:
            return self._require_exported
        export = exports.get(name)
        if export is None:
            return self._require_exported
        return export.target != qn

    def _next(self, step: _Step) -> tuple[_Step | None, _Walked]:
        if step.local:
            return self._binding(step.qn), _UNCUT
        return self._export(step.qn, member=step.member)

    def _export(self, qn: str, *, member: bool = False) -> tuple[_Step | None, _Walked]:
        module_qn, separator, name = qn.rpartition(cs.SEPARATOR_DOT)
        # An explicit file specifier cannot name a directory index, even
        # when a namespace, named export or star led us to it (#3661).
        if not separator or (
            module_qn in self._missing_files and module_qn not in self._modules
        ):
            return None, _UNCUT
        barrel = js_ts_module_qn(module_qn, self._modules)
        if barrel is None:
            # `math.add` where `math` is a namespace a barrel re-exports
            # (`export * as math from "./math"`): the member is looked up in
            # the module the namespace names (issue #3249).
            namespace, resolved, walked = self.follow(module_qn, member=member)
            if (
                (self._require_exported and not resolved)
                or namespace == module_qn
                or js_ts_module_qn(namespace, self._modules) is None
            ):
                return None, walked
            next_qn = f"{namespace}{cs.SEPARATOR_DOT}{name}"
            return (
                _Step(
                    next_qn,
                    local=False,
                    member=self._effective_member(next_qn, True),
                ),
                walked,
            )
        barrel_exports = self._exports.get(barrel, {})
        # Under TypeScript `esModuleInterop`, an ES default import (`import ops
        # from "./obj"`, `member=False`) reads the module's whole `export =`
        # value, while a property lookup or CommonJS destructure (`ops.default()`,
        # `const { default: fn } = require("./obj")`, `member=True`) reads the
        # property named `default` (Greptile P1, #4093).
        lookup = (
            cs.TS_EXPORT_ASSIGNMENT_TOKEN
            if not member
            and name == cs.TS_EXPORT_DEFAULT
            and cs.TS_EXPORT_ASSIGNMENT_TOKEN in barrel_exports
            else name
        )
        if (export := barrel_exports.get(lookup)) is not None:
            is_namespace = isinstance(export, JsNamespaceExport)
            is_member = (
                not export.local
                and not is_namespace
                and self._effective_member(
                    export.target, isinstance(export, JsMemberExport)
                )
            )
            return (
                _Step(
                    export.target,
                    export.local,
                    module=is_namespace,
                    member=is_member,
                ),
                _UNCUT,
            )
        # `export *` passes on every name a source exports except `default`
        # (and TypeScript's whole-module `export =` slot).
        if name in (cs.TS_EXPORT_DEFAULT, cs.TS_EXPORT_ASSIGNMENT_TOKEN):
            return None, _UNCUT
        star, walked = self._star_source(barrel, name)
        if star is None:
            return None, walked
        # A namespace another module exports, passed on by `export *`.
        # Any other resolved star target already completed `follow()`, so it is
        # a terminal local definition (possibly reached through an alias) and
        # must not be re-checked under its own declaration name.
        is_module = star in self._modules
        return _Step(star, local=not is_module, module=is_module), walked

    def _binding(self, qn: str) -> _Step | None:
        # A binding the module exports but does not define is an import of
        # it: `import { pad } from "./pad"; export { pad as leftPad }`.
        module_qn, _separator, name = qn.rpartition(cs.SEPARATOR_DOT)
        imported = self._imports.get(module_qn, {}).get(name)
        if imported is None:
            return None
        return _Step(
            imported,
            local=False,
            member=self._effective_member(
                imported, name in self._member_imports.get(module_qn, ())
            ),
        )

    def _starred_names(self, barrel: str, name: str) -> Iterator[str]:
        """`name` in each module `barrel` stars. A file the project does not
        hold exports nothing. Its name looked up as a namespace asked every
        star of the barrel about it in turn: nine missing files took
        minutes."""
        for key, source in self._imports.get(barrel, {}).items():
            if not key.startswith(cs.IMPORTED_NAME_WILDCARD):
                continue
            exported = f"{source}{cs.SEPARATOR_DOT}{name}"
            if (
                exported in self._registry
                or js_ts_module_qn(source, self._modules) is not None
            ):
                yield exported

    def _star_source(self, barrel: str, name: str) -> tuple[str | None, _Walked]:
        # Each `export * from` source may export the name, itself possibly
        # through further barrels. Two that reach different definitions make
        # the name ambiguous, and TypeScript exports neither, so nothing is
        # guessed; one reached along two paths is one binding. A declaration
        # its module does not export is never passed on. A namespace a source
        # exports (`export * as math`) reaches a module, which is passed on
        # too; a name no export moved stays put even where it spells one.
        reached: set[str] = set()
        # Gathered in place and frozen once: joining each source's walk into
        # a new set copied the growing one per source, the square of their
        # number for a barrel that stars a long chain (review on #4017).
        cut = False
        met: set[_Step] = set()
        for exported in self._starred_names(barrel, name):
            target, resolved, branch = self.follow(exported)
            cut = cut or branch.cut
            met.update(branch.met)
            if self._require_exported and not resolved:
                continue
            if (
                target in self._registry
                and not self._registry.is_module_private(target)
            ) or (
                target != exported and js_ts_module_qn(target, self._modules) == target
            ):
                reached.add(target)
        target = reached.pop() if len(reached) == 1 else None
        return target, _Walked(cut=cut, met=frozenset(met))
