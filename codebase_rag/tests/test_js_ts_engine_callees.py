"""What a JS/TS call calls on the Rust engine against Python's call pass.

docs/reports/PHASE4_JSTS.md, step 7, part 3c: a name binds `recv.run()` to
the one visible class with a `run`, or to the class `recv` is named after,
and both are guesses. `CallProcessor._resolve_call_callee` checks them against
what the call site says: the annotation or the JSDoc of the receiver, the
value it was given, the fields it is read through. That proves the guess,
names another class's member instead, or shows that the project defines none
of them. The engine answers the same of its own index and trees
(`js_ts_engine.js_ts_callees`), the name each call is written by included.

As `test_js_ts_engine_names.py` does for the names, these tests record what
Python answered for every call of every JS/TS file, then ask the engine for
the same calls in the same order and hold its answers to Python's: the same
name and definition, found the same way.
"""

from __future__ import annotations

import random
import re
from collections import Counter
from collections.abc import Mapping
from itertools import groupby
from pathlib import Path
from typing import NamedTuple

import pytest
from tree_sitter import Node

from codebase_rag import constants as cs
from codebase_rag import engine_frame, js_ts_engine
from codebase_rag import exceptions as ex
from codebase_rag.graph_updater import GraphUpdater
from codebase_rag.parsers.call_processor import CallProcessor, _CallScanContext
from codebase_rag.parsers.call_resolver import (
    CallResolver,
    NameMatch,
    resolution_label,
)
from codebase_rag.tests.js_ts_calls_harness import (
    PROJECT,
    Indexed,
    Recorder,
    damaged,
    written_repo,
)
from codebase_rag.tests.js_ts_engine_corpus import written_snippets
from codebase_rag.tests.js_ts_names_corpus import (
    NAMES_LIBRARY,
    generated_name_sources,
)
from codebase_rag.types_defs import JsTsCallee, JsTsCallsQuery

_SHOWN = 10
_SEEDS = (4401, 4402, 4403)
_GENERATED = 90
_DAMAGED = 260
_UNNAMED = JsTsCallee(None, None, cs.EdgeResolution.EXACT, None, None)


_FOUND_BY = {
    cs.EdgeResolution.EXACT: "",
    cs.EdgeResolution.HEURISTIC: " ~",
    cs.HeuristicKind.MODULE_MEMBER: " ~module",
    cs.HeuristicKind.WILDCARD_IMPORT: " ~wildcard",
    cs.HeuristicKind.RECEIVER_NAME: " ~receiver",
}


class Corner(NamedTuple):
    """Files, and what the calls some callers of theirs make call, in order:
    by the caller's name after the project's, each call's name, a colon and
    the definition it calls or `-`, with a `~` and how it was guessed when it
    was (the number of definitions a pick was made among). `None` is a call
    that names nothing."""

    files: Mapping[str, str]
    callees: Mapping[str, tuple[str, ...]]


_KIT = """\
export class Lid { seal() { return this; } open() {} static open() {} }
export class Box {
  open() {}
  close() {}
  static create(): Box { return new Box(); }
}
export class Crate extends Box { close() {} }
export class Bin { open() {} empty() {} }
export interface Holder { hold(): void }
"""

CORNERS: dict[str, Corner] = {
    # A guess names one visible class; the annotation proves it, or names
    # another's member. A union with null is its one member; one of two classes
    # says nothing.
    "an_annotation_names_the_class": Corner(
        {
            "kit.ts": _KIT,
            "a.ts": (
                'import { Box, Lid, Bin, Holder } from "./kit";\n'
                "function f(box: Box, lid?: Lid, bin: Bin | null | undefined, any, either: Box | Bin) {\n"
                "  box.open(); lid.open(); bin.open(); any.open(); any.empty(); either.open(); either.empty();\n"
                "  box.gone(); box.empty(); lid.seal();\n"
                "}\n"
                "const g = (box: Box): void => { [1].map(() => box.close()); };\n"
                "function h(box: Holder, lid: (Lid), bin: readonly Bin) { box.hold(); lid.open(); bin.open(); box.empty(); }\n"
                "function k() { const bin: Bin = make(); let lid: Lid; bin.open(); lid.open(); bin.empty(); const held: Map<string, Bin> = make(); held.empty(); const either: string | number = make(); either.empty(); }\n"
                "function l() { const either: Bin | Box = Box.create(); either.empty(); const held: Map<string, Box> = Box.create(); held.empty(); }\n"
            ),
        },
        {
            "a.f": (
                "box.open: kit.Box.open",
                "lid.open: kit.Lid.open",
                "bin.open: kit.Bin.open",
                "any.open: - ~",
                "any.empty: kit.Bin.empty ~1",
                "either.open: - ~",
                "either.empty: kit.Bin.empty ~1",
                "box.gone: - ~",
                "box.empty: kit.Bin.empty ~1",
                "lid.seal: kit.Lid.seal",
            ),
            "a.g": (
                "[1].map: - ~",
                "box.close: kit.Box.close",
            ),
            "a.h": (
                "box.hold: kit.Holder.hold",
                "lid.open: kit.Lid.open",
                "bin.open: kit.Bin.open",
                "box.empty: kit.Bin.empty ~1",
            ),
            "a.k": (
                "make: -",
                "bin.open: kit.Bin.open",
                "lid.open: kit.Lid.open",
                "bin.empty: kit.Bin.empty",
                "make: -",
                "held.empty: -",
                "make: -",
                "either.empty: -",
            ),
            "a.l": (
                "Box.create: kit.Box.create",
                "either.empty: kit.Bin.empty ~1",
                "Box.create: kit.Box.create",
                "held.empty: - ~1",
            ),
        },
    ),
    # A primitive, an array, a type of the platform or of a package proves that no
    # class here is meant; a type parameter or a type nothing declares proves
    # nothing.
    "a_type_of_no_class_of_the_project": Corner(
        {
            "kit.ts": _KIT,
            "a.ts": (
                'import { Box } from "./kit";\n'
                'import { Bin } from "bins";\n'
                'import type * as shelf from "shelf";\n'
                "class Tub { empty() {} }\n"
                "function f<T>(a: string, b: Box[], c: Map<string, Box>, d: [Box], e: any) {\n"
                "  a.empty(); b.empty(); c.empty(); d.empty(); e.empty();\n"
                "}\n"
                "function g<T>(a: Bin, b: T, c: Gone, d: shelf.Bin, e: string | number, i: string | Gone, j: { empty(): void }) {\n"
                "  a.empty(); b.empty(); c.empty(); d.empty(); e.empty(); i.empty(); j.empty();\n"
                "}\n"
                "function h(a: Request, b: ReadonlyArray<Box>, c: Buffer, d: Error, e: Boolean) {\n"
                "  a.empty(); b.empty(); c.empty(); d.empty(); e.empty();\n"
                "}\n"
            ),
            "b.ts": (
                "class Tub { empty() {} }\n"
                "class Request { open() {} }\n"
                "function f(a: Request, b) { a.empty(); a.open(); b.empty(); }\n"
            ),
            "c.ts": (
                'import { Bin } from "./kit";\n'
                "function f(a: string, b, c: Map<string, Bin>) { a.empty(); b.empty(); c.empty(); }\n"
            ),
        },
        {
            "a.f": (
                "a.empty: - ~1",
                "b.empty: -",
                "c.empty: - ~1",
                "d.empty: - ~1",
                "e.empty: - ~1",
            ),
            "a.g": (
                "a.empty: - ~1",
                "b.empty: a.Tub.empty ~1",
                "c.empty: a.Tub.empty ~1",
                "d.empty: a.Tub.empty ~1",
                "e.empty: - ~1",
                "i.empty: a.Tub.empty ~1",
                "j.empty: a.Tub.empty ~1",
            ),
            "a.h": (
                "a.empty: - ~1",
                "b.empty: -",
                "c.empty: - ~1",
                "d.empty: - ~1",
                "e.empty: - ~1",
            ),
            "b.f": (
                "a.empty: b.Tub.empty ~1",
                "a.open: b.Request.open",
                "b.empty: b.Tub.empty ~1",
            ),
            "c.f": (
                "a.empty: - ~1",
                "b.empty: kit.Bin.empty ~1",
                "c.empty: - ~1",
            ),
        },
    ),
    # The nearest declaration of the type's name decides: the module's own proves
    # a guess, a function's or a namespace's names no definition that can be
    # compared.
    "a_type_declared_around_the_call": Corner(
        {
            "kit.ts": _KIT,
            "a.ts": (
                'import { Box as Case, Bin } from "./kit";\n'
                "export class Tub { empty() {} fill() {} }\n"
                "enum Kind { One }\n"
                "export abstract class Urn { abstract pour(): void; fill() {} }\n"
                "function f(a: Tub, b: Case, c: Urn, d: Kind) { a.empty(); b.open(); c.pour(); c.fill(); d.fill(); }\n"
                "function g() { class Tub { fill() {} } return (a: Tub, b: Bin) => { a.fill(); b.fill(); }; }\n"
                "function h<Tub>(a: Tub) { a.fill(); a.empty(); }\n"
                "class Shelf<Bin> { m(a: Bin) { a.empty(); } }\n"
                "namespace inner { export class Bin { open() {} } function k(a: Bin) { a.open(); a.empty(); } }\n"
            ),
        },
        {
            "a.f": (
                "a.empty: a.Tub.empty",
                "b.open: kit.Box.open",
                "c.pour: a.Urn.pour",
                "c.fill: a.Urn.fill",
                "d.fill: - ~",
            ),
            "a.g": (
                "a.fill: - ~",
                "b.fill: - ~",
            ),
            "a.h": (
                "a.fill: - ~",
                "a.empty: - ~",
            ),
            "a.Shelf.m": ("a.empty: - ~",),
            "a.inner.k": (
                "a.open: - ~",
                "a.empty: - ~",
            ),
        },
    ),
    # Read where it is declared, its parameters bound to the arguments, no deeper
    # than a bound: aliases of each other name nothing.
    "an_alias_stands_for_its_type": Corner(
        {
            "kit.ts": _KIT
            + (
                "export type Case = Box;\n"
                "export type Maybe<T> = T | null;\n"
                "export type Deep = Maybe<Case>;\n"
                "export type Text = string;\n"
                "export type Pair<A, B> = B;\n"
                "export type Turn<T> = Pair<Text, T>;\n"
                "type Loop = Pool; type Pool = Loop;\n"
                "export type Round = Loop | Pool;\n"
            ),
            "a.ts": (
                'import { Case, Maybe, Deep, Text, Pair, Turn, Round } from "./kit";\n'
                'import * as kit from "./kit";\n'
                "type Local = kit.Bin;\n"
                "export type Shown = Local;\n"
                "function f(a: Case, b: Maybe<Case>, c: Deep, d: Text, e: Round, g: Pair<Text, Case>) {\n"
                "  a.open(); b.open(); c.open(); d.open(); e.open(); g.open();\n"
                "}\n"
                "function h(a: kit.Box, b: Local, c: Shown, d: Turn<kit.Bin>, e: kit.Case, g: Pair<Case, Text>, i: kit.Text, j: kit.Maybe<Local>) {\n"
                "  a.open(); b.open(); c.open(); d.open(); e.open(); g.open(); i.open(); j.open(); j.empty();\n"
                "}\n"
            ),
            "chain.ts": (
                'import { Bin } from "./kit";\n'
                "type A0 = A1;\n"
                "type A1 = A2;\n"
                "type A2 = A3;\n"
                "type A3 = A4;\n"
                "type A4 = A5;\n"
                "type A5 = A6;\n"
                "type A6 = A7;\n"
                "type A7 = A8;\n"
                "type A8 = A9;\n"
                "type A9 = Bin;\n"
                "function f(a: A1, b: A0, c: A2) { a.open(); b.open(); c.open(); }\n"
            ),
        },
        {
            "a.f": (
                "a.open: kit.Box.open",
                "b.open: kit.Box.open",
                "c.open: kit.Box.open",
                "d.open: - ~",
                "e.open: - ~",
                "g.open: kit.Box.open",
            ),
            "a.h": (
                "a.open: kit.Box.open",
                "b.open: kit.Bin.open",
                "c.open: kit.Bin.open",
                "d.open: kit.Bin.open",
                "e.open: kit.Box.open",
                "g.open: - ~",
                "i.open: - ~",
                "j.open: kit.Bin.open",
                "j.empty: kit.Bin.empty",
            ),
            "chain.f": (
                "a.open: kit.Bin.open ~1",
                "b.open: kit.Bin.open ~1",
                "c.open: kit.Bin.open",
            ),
        },
    ),
    # `Readonly` and its like are read through, in an annotation and in a cast,
    # unless the project declares the name; `Pick` may have lost any member.
    "a_utility_type_keeps_its_members": Corner(
        {
            "kit.ts": _KIT,
            "a.ts": (
                'import { Box, Bin } from "./kit";\n'
                'function f(a: Readonly<Box>, b: Partial<Readonly<Bin>>, c: Pick<Box, "open">, d: Record<string, Bin>, e: Promise<Box>, g: NonNullable<Bin>, h: Readonly) {\n'
                "  a.open(); b.open(); c.open(); d.open(); e.open(); g.open(); h.open(); d.empty(); e.empty();\n"
                "}\n"
                "function g(a) {\n"
                "  (a as Readonly<Box>).open(); (a as Required<Partial<Bin>>).open(); (a as Readonly).open();\n"
                '  (a as Required<Gone<Bin>>).open(); (a as Pick<Box, "open">).open(); (a as Readonly<string[]>).open(); (a as Readonly<unknown>).empty();\n'
                "}\n"
            ),
            "b.ts": (
                'import { Bin } from "./kit";\n'
                "class Readonly<T> { open() {} }\n"
                "type Partial<T> = Bin;\n"
                "function h(a: Gone<Bin>, b) { a.open(); (b as Required<Gone<Bin>>).open(); }\n"
                "function f(a: Readonly<Bin>, b) { a.open(); (b as Readonly<Bin>).open(); (b as Partial<string>).open(); }\n"
                "function g(b) { type Required<T> = T; (b as Required<Bin>).open(); (b as Required<Bin>).empty(); }\n"
            ),
        },
        {
            "a.f": (
                "a.open: kit.Box.open",
                "b.open: kit.Bin.open",
                "c.open: - ~",
                "d.open: - ~",
                "e.open: - ~",
                "g.open: kit.Bin.open",
                "h.open: - ~",
                "d.empty: kit.Bin.empty ~1",
                "e.empty: - ~1",
            ),
            "a.g": (
                "Box.open: kit.Box.open",
                "Bin.open: kit.Bin.open",
                "Readonly.open: b.Readonly.open",
                "Gone.open: -",
                "Pick.open: -",
                "Readonly.open: b.Readonly.open",
                "Readonly.empty: - ~1",
            ),
            "b.h": (
                "a.open: - ~",
                "Required.open: - ~",
            ),
            "b.f": (
                "a.open: b.Readonly.open",
                "Readonly.open: b.Readonly.open",
                "Partial.open: kit.Bin.open",
            ),
            "b.g": (
                "(b as Required<Bin>).open: -",
                "(b as Required<Bin>).empty: -",
            ),
        },
    ),
    # In place of the receiver: an instance of it, so no static member, whatever a
    # variable of the name holds.
    "a_cast_names_the_type": Corner(
        {
            "kit.ts": _KIT,
            "a.ts": (
                'import { Box, Lid, Bin } from "./kit";\n'
                'import * as kit from "./kit";\n'
                'import * as far from "far";\n'
                "function f(a, Lid) {\n"
                "  (a as Box).open(); (<Lid>a).open(); (a as Box<number>)!.close(); (a as kit.Lid).open(); (a as kit.Gone).open();\n"
                "  (a as any).empty(); (a as Box | Bin).empty(); (a as far.Bin).empty(); ((a as Lid)).seal(); (a satisfies Bin).empty();\n"
                "  (a as kit.Box).create(); (a as Box).inner.open(); (a as Bin).open.call(a);\n"
                "}\n"
                "function g<T>(a) { class Box { open() {} } (a as Box).open(); (a as T).empty(); (a as kit.Crate).open(); }\n"
                "function h(Box: { open(): void }) { (Box as Box).open(); Box.open(); }\n"
            ),
        },
        {
            "a.f": (
                "Box.open: kit.Box.open",
                "Lid.open: kit.Lid.open",
                "Box.close: kit.Box.close",
                "kit.Lid.open: kit.Lid.open",
                "kit.Gone.open: - ~",
                "(a as any).empty: -",
                "(a as Box | Bin).empty: -",
                "far.Bin.empty: kit.Bin.empty ~1",
                "Lid.seal: kit.Lid.seal",
                "a.empty: kit.Bin.empty ~1",
                "kit.Box.create: -",
                "(a as Box).inner.open: -",
                "(a as Bin).open.call: -",
            ),
            "a.g": (
                "(a as Box).open: -",
                "(a as T).empty: -",
                "kit.Crate.open: kit.Box.open",
            ),
            "a.h": (
                "Box.open: kit.Box.open",
                "Box.open: - ~receiver",
            ),
        },
    ),
    # A plain name, perhaps marked, of `@param` or `@type`; not a `@template`
    # name, a union or a function type.
    "jsdoc_types_a_javascript_receiver": Corner(
        {
            "kit.js": (
                "export class Lid { seal() {} open() {} }\n"
                "export class Box { open() {} }\n"
                "export class Bin { open() {} empty() {} }\n"
            ),
            "a.js": (
                'import { Box, Lid, Bin } from "./kit";\n'
                'import * as kit from "./kit";\n'
                'import { far } from "bins";\n'
                "const Tub = class { open() {} };\n"
                "/**\n"
                " * @template T, U\n"
                " * @template {Bin} V\n"
                " * @param {Box} a\n"
                " * @param {?Lid} b the lid\n"
                " * @param {!Bin=} [c]\n"
                " * @param {*} d\n"
                " * @param {T} e\n"
                " * @param {kit.Bin} g\n"
                " */\n"
                "function f(a, b, c, d, e, g) { a.open(); b.open(); c.open(); d.open(); d.empty(); e.empty(); g.open(); }\n"
                "/**\n"
                " * @template Lid\n"
                " * @param {Lid} a\n"
                " * @param {Tub} b\n"
                " * @param {far.Bin[]} c\n"
                " */\n"
                "function h(a, b, c) { a.open(); b.open(); c.empty(); }\n"
                "/** @param {Box|Bin} a @param {function(Bin)} b @param {V} c @param {string} d @param {Array<Bin>} e\n"
                " * @template U , V */\n"
                "const g = (a, b, c, d, e) => { a.empty(); b.empty(); c.empty(); d.empty(); e.empty(); };\n"
                "class Shelf {\n"
                "  /** @type {Bin} */\n"
                "  bin = make();\n"
                "  /** @type {Lid | null} */\n"
                "  lid;\n"
                "  constructor() {\n"
                "    /** @type {Box} */\n"
                "    this.box = make();\n"
                "    /** @type {Gone} */\n"
                "    this.gone = make();\n"
                "  }\n"
                "  m() { this.bin.open(); this.lid.open(); this.box.open(); this.gone.open(); this.bin.gone(); }\n"
                "}\n"
            ),
            "b.ts": (
                'import { Bin } from "./kit";\n'
                "/** @param {Bin} a */\n"
                "function f(a) { a.open(); }\n"
                "class Shelf { /** @type {Bin} */ bin = make(); m() { this.bin.open(); } }\n"
            ),
        },
        {
            "a.f": (
                "a.open: kit.Box.open",
                "b.open: kit.Lid.open",
                "c.open: kit.Bin.open",
                "d.open: - ~",
                "d.empty: - ~1",
                "e.empty: kit.Bin.empty ~1",
                "g.open: kit.Bin.open",
            ),
            "a.h": (
                "a.open: - ~",
                "b.open: a.Tub.open",
                "c.empty: kit.Bin.empty ~1",
            ),
            "a.g": (
                "a.empty: kit.Bin.empty ~1",
                "b.empty: kit.Bin.empty ~1",
                "c.empty: kit.Bin.empty ~1",
                "d.empty: kit.Bin.empty ~1",
                "e.empty: kit.Bin.empty ~1",
            ),
            "a.Shelf.m": (
                "this.bin.open: kit.Bin.open",
                "this.lid.open: - ~",
                "this.box.open: kit.Box.open",
                "this.gone.open: - ~",
                "this.bin.gone: - ~",
            ),
            "b.f": ("a.open: kit.Bin.open",),
            "b.Shelf.m": ("this.bin.open: kit.Bin.open ~1",),
        },
    ),
    # By the class it constructs or a factory hands back, when no other write can
    # have come before the read.
    "a_value_types_its_variable": Corner(
        {
            "kit.js": (
                "export class Lid { open() {} }\n"
                "export class Box { open() {} empty() {} }\n"
                "export class Bin { open() {} empty() {} }\n"
                "export function pack() { return new Box(); }\n"
                "export function open() { const lid = new Lid(); return { lid, box: new Box(), bin: other }; }\n"
                "export const either = (x) => x ? new Box() : new Bin();\n"
                "export function many(x) { if (x) { return new Box(); } return new Bin(); }\n"
                "export function maybe(x) { if (x) { return null; } return new Bin(); }\n"
                "export function* walk() { return new Bin(); }\n"
            ),
            "a.js": (
                'import { Box, Lid, Bin, pack, open, either, many, maybe, walk } from "./kit";\n'
                "const top = new Box();\n"
                "const outer = (0, make)();\n"
                "function f(x) {\n"
                "  const a = pack(); a.open(); const { lid, box: b, bin } = open(); lid.open(); bin.open();\n"
                "  const c = many(); c.open(); const d = maybe(); d.open(); const e = walk(); e.open(); top.open(); outer.open();\n"
                "}\n"
                "function g() { let a = new Box(); a = other(); a.open(); let b = new Box(); b.open(); b = other(); }\n"
                "function h() { let a = new Box(); for (;;) { a.open(); a = other(); } }\n"
                "function k() { let a = new Box(); const later = () => { a = other(); }; a.open(); return () => a.open(); }\n"
                "function m() { for (let a = new Box(); a.open(); a = other()) { a.open(); } }\n"
                "function n(pack, x) { const a = pack(); a.open(); const b = x; b.open(); const [c] = pack(); c.open(); }\n"
                "function p() { while (x) { const a = pack(); a.open(); } a.open(); try { q(); } catch (a) { a.open(); } }\n"
                "let late = new Box(); function r() { late.open(); } late = other();\n"
                "let soon = new Box(); function s() { soon.open(); soon = other(); }\n"
            ),
        },
        {
            "a.f": (
                "pack: kit.pack",
                "a.open: kit.Box.open",
                "open: kit.open",
                "lid.open: kit.Lid.open",
                "bin.open: - ~",
                "many: kit.many",
                "c.open: - ~",
                "maybe: kit.maybe",
                "d.open: kit.Bin.open",
                "walk: kit.walk",
                "e.open: - ~",
                "top.open: kit.Box.open",
                "outer.open: - ~",
            ),
            "a.g": (
                "Box: kit.Box",
                "other: -",
                "a.open: - ~",
                "Box: kit.Box",
                "b.open: kit.Box.open",
                "other: -",
            ),
            "a.h": (
                "Box: kit.Box",
                "a.open: kit.Box.open",
                "other: -",
            ),
            "a.k": (
                "Box: kit.Box",
                "a.open: kit.Box.open",
            ),
            "a.m": (
                "Box: kit.Box",
                "a.open: kit.Box.open",
                "other: -",
                "a.open: - ~",
            ),
            "a.n": (
                "pack: -",
                "a.open: - ~",
                "b.open: - ~",
                "pack: -",
                "c.open: - ~",
            ),
            "a.p": (
                "pack: kit.pack",
                "a.open: kit.Box.open",
                "a.open: - ~",
                "q: -",
                "a.open: - ~",
            ),
            "a.r": ("late.open: - ~",),
            "a.s": (
                "soon.open: - ~",
                "other: -",
            ),
        },
    ),
    # A generator, an async function, a name the call or the `new` reads from
    # nearer, returns that differ: each leaves the variable without a class.
    "a_factory_that_cannot_be_read": Corner(
        {
            "kit.js": (
                "export class Lid { open() {} }\n"
                "export class Box { open() {} }\n"
                "export class Bin { open() {} }\n"
                "export const hide = (Box) => new Box();\n"
                "export function via() { const made = new Box(); return made; }\n"
                "Box.build = function () { return new Bin(); };\n"
                "export function inner() { class Box { open() {} } return new Box(); }\n"
                "export function mixed(x) { if (x) { return new Bin(); } return x; }\n"
                "export async function later() { return new Bin(); }\n"
                "export function* walk() { return new Bin(); }\n"
                'export function open() { const other = { lid: new Bin() }; return { lid: new Lid(), "box": new Box() }; }\n'
                "export function pair(x) { if (x) { return { lid: new Lid(), box: new Box() }; } return { lid: new Bin(), box: new Box() }; }\n"
            ),
            "index.js": ('export { open, pair, inner } from "./kit";\n'),
            "b.js": (
                'import { Box, hide, inner, mixed, later, walk, via } from "./kit";\n'
                "class A { constructor() { this.x = hide(); this.y = inner(); this.z = mixed(); } m() { this.x.open(); this.y.open(); this.z.open(); } }\n"
                "class B { constructor() { this.x = later(); this.y = walk(); this.z = via(); } m() { this.x.open(); this.y.open(); this.z.open(); } }\n"
                'import * as kit from "./kit";\n'
                "function own() { return new Box(); }\n"
                "class D { constructor(own, kit) { this.x = own(); this.y = kit.via(); } m() { this.x.open(); this.y.open(); } }\n"
                "class E { constructor() { this.x = own(); this.y = kit.via(); } m() { this.x.open(); this.y.open(); } }\n"
                "class C { constructor(via, Bin) { this.x = via(); this.y = new Bin(); this.z = Box.build(); } m() { this.x.open(); this.y.open(); this.z.open(); } }\n"
            ),
            "a.js": (
                'import { Box, hide, mixed, later, walk } from "./kit";\n'
                'import { open, pair, inner } from "./index";\n'
                "function f() {\n"
                "  const a = hide(); a.open(); const b = inner(); b.open(); const c = mixed(); c.open();\n"
                "  const d = later(); d.open(); const e = walk(); e.open();\n"
                "  const { lid, box } = open(); lid.open(); box.open();\n"
                "}\n"
                "function g() { const { lid, box } = pair(); lid.open(); box.open(); }\n"
                "function h(open, Box) { const { lid } = open(); lid.open(); const a = new Box(); a.open(); }\n"
            ),
        },
        {
            "a.f": (
                "hide: kit.hide",
                "a.open: kit.Box.open ~1",
                "inner: kit.inner",
                "b.open: kit.inner.Box.open",
                "mixed: kit.mixed",
                "c.open: kit.Box.open ~1",
                "later: kit.later",
                "d.open: kit.Box.open ~1",
                "walk: kit.walk",
                "e.open: kit.Box.open ~1",
                "open: kit.open",
                "lid.open: kit.Lid.open",
                "box.open: kit.Box.open ~1",
            ),
            "a.g": (
                "pair: kit.pair",
                "lid.open: kit.Box.open ~1",
                "box.open: kit.Box.open",
            ),
            "a.h": (
                "open: -",
                "lid.open: kit.Box.open ~1",
                "Box: -",
                "a.open: kit.Box.open ~1",
            ),
            "b.A.m": (
                "this.x.open: - ~",
                "this.y.open: kit.inner.Box.open",
                "this.z.open: - ~",
            ),
            "b.B.m": (
                "this.x.open: - ~",
                "this.y.open: - ~",
                "this.z.open: kit.Box.open",
            ),
            "b.C.m": (
                "this.x.open: - ~",
                "this.y.open: - ~",
                "this.z.open: kit.Bin.open",
            ),
            "b.D.m": (
                "this.x.open: - ~",
                "this.y.open: - ~",
            ),
            "b.E.m": (
                "this.x.open: kit.Box.open",
                "this.y.open: kit.Box.open",
            ),
        },
    ),
    # It may still run first in a loop the read is in, unless each round declares
    # the variable again.
    "a_write_after_the_read": Corner(
        {
            "a.js": (
                "class Pen { log() {} }\n"
                "class Cup { only() {} static make() { return new Cup(); } }\n"
                "Cup.named = tip;\n"
                "function tip() { return new Cup(); }\n"
                "function plain() { let a = Cup.named(); a.only(); a = other(); }\n"
                "function loop() { let a = Cup.named(); for (;;) { a.only(); a = other(); } }\n"
                "function inner() { for (;;) { let a = Cup.named(); a.only(); a = other(); } }\n"
                "function head() { for (let a = Cup.named(); a.only(); a = other()) {} }\n"
                "function own() { let Date = Cup.named(); Date = other(); Date.log(); }\n"
                "function ends() { let Date = make(); function in1() { Date.log(); } Date = new Pen(); return in1; }\n"
                "function holds() { let Date = Cup.named(); function in2() { Date.log(); Date.only(); } return in2; }\n"
                "function lost() { let Date = make(); function in3() { Date.log(); } Date = make(); return in3; }\n"
            ),
        },
        {
            "a.plain": (
                "Cup.named: - ~",
                "a.only: a.Cup.only",
                "other: -",
            ),
            "a.loop": (
                "Cup.named: - ~",
                "a.only: a.Cup.only ~1",
                "other: -",
            ),
            "a.inner": (
                "Cup.named: - ~",
                "a.only: a.Cup.only",
                "other: -",
            ),
            "a.head": (
                "Cup.named: - ~",
                "a.only: a.Cup.only ~1",
                "other: -",
            ),
            "a.own": (
                "Cup.named: - ~",
                "other: -",
                "Date.log: a.Pen.log ~1",
            ),
            "a.ends.in1": ("Date.log: - ~1",),
            "a.holds.in2": (
                "Date.log: a.Pen.log ~1",
                "Date.only: a.Cup.only",
            ),
            "a.lost.in3": ("Date.log: a.Pen.log ~1",),
        },
    ),
    # A static factory, one assigned to the class, and a chain through an
    # instance.
    "a_member_of_what_a_call_hands_back": Corner(
        {
            "kit.js": (
                "export class Lid { open() {} }\n"
                "export class Box { static make() { return new Box(); } turn() { return new Bin(); } self() { return this; } open() {} }\n"
                "export class Bin { open() {} empty() {} }\n"
                "Box.build = function () { return new Bin(); };\n"
                "Box.named = helper;\n"
                "Box.extra ||= helper;\n"
                "Box.inner = function (x) { if (x) { class Lid { open() {} } return new Lid(); } };\n"
                "Box.hide = (Lid) => new Lid();\n"
                "function helper() { return new Lid(); }\n"
            ),
            "a.js": (
                'import { Box, Bin, Lid } from "./kit";\n'
                'import * as kit from "./kit";\n'
                "function f() {\n"
                "  const a = Box.make(); a.open(); const b = new Box().turn(); b.open(); const c = Box.build(); c.open();\n"
                "  const d = Box.named(); d.open(); const e = new Box().self().turn(); e.open(); const g = kit.helper(); g.open();\n"
                "  const h = new Box().gone(); h.open(); const i = Box.make().self(); i.open();\n"
                "  const j = Box.extra(); j.open(); const k = Box.inner(); k.open(); const l = Box.hide(); l.open();\n"
                "}\n"
            ),
        },
        {
            "a.f": (
                "Box.make: kit.Box.make",
                "a.open: kit.Box.open",
                "Box: kit.Box",
                "new Box().turn: kit.Box.turn",
                "b.open: kit.Bin.open",
                "Box.build: - ~",
                "c.open: kit.Bin.open",
                "Box.named: - ~",
                "d.open: kit.Lid.open",
                "Box: kit.Box",
                "new Box().self: kit.Box.self",
                "new Box().self().turn: kit.Box.turn",
                "e.open: kit.Bin.open",
                "kit.helper: kit.helper",
                "g.open: kit.Lid.open",
                "Box: kit.Box",
                "new Box().gone: -",
                "h.open: - ~",
                "Box.make: kit.Box.make",
                "Box.make().self: kit.Box.self",
                "i.open: kit.Box.open",
                "Box.extra: - ~",
                "j.open: - ~",
                "Box.inner: - ~",
                "k.open: - ~",
                "Box.hide: - ~",
                "l.open: - ~",
            ),
        },
    ),
    # By its annotation, its getter's return, or the one class of every value the
    # class writes to it; the nearest class that has the field decides.
    "a_field_types_what_is_read_through_it": Corner(
        {
            "kit.ts": _KIT,
            "a.ts": (
                'import { Box, Lid, Bin, Crate } from "./kit";\n'
                "class Rack { bin: Bin; low = new Box(); static top = new Lid(); hidden: Bin; get lit(): Lid { return make(); } }\n"
                "class Shelf extends Rack {\n"
                "  box = new Box(); lid; made; either; key; hidden; count = 0; private crate: Crate;\n"
                "  constructor(private bag: Bin, plain: Lid) { super(); this.lid = new Lid(); this.either = new Box(); }\n"
                "  set made(x) { this.either = new Bin(); }\n"
                "  get got(): Bin { return make(); }\n"
                "  get loose() { return new Bin(); }\n"
                "  m() {\n"
                "    this.box.open(); this.lid.open(); this.either.open(); this.bin.open(); this.low.open(); this.top.open();\n"
                "    this.hidden.open(); this.bag.open(); this.plain.open(); this.got.open(); this.loose.open(); this.lit.open();\n"
                "    this.crate.open(); this.crate.close(); this.count.open(); this.gone.open(); this.made.open();\n"
                "  }\n"
                "  static s() { this.box.open(); this.lid.open(); }\n"
                "  static { this.box.open(); }\n"
                "  n = () => { this.box.open(); };\n"
                "  o() { const self = this; return function () { this.box.open(); self.box.open(); }; }\n"
                "}\n"
                "class Case { static get spot(): Lid { return make(); } constructor() { this.spot = new Box(); } m() { this.spot.open(); } }\n"
                "function f(shelf: Shelf, rack: Rack) { shelf.box.open(); shelf.bin.open(); shelf.lit.open(); rack.low.open(); shelf.gone.open(); }\n"
                'class Room { shelf: Shelf; m() { this.shelf.bin.open(); this.shelf!.lit.open(); this.shelf.gone.bin.open(); this["shelf"].bin.open(); } }\n'
                "export default class { bin: Bin; m() { this.bin.open(); } }\n"
            ),
        },
        {
            "a.Shelf.m": (
                "this.box.open: kit.Box.open",
                "this.lid.open: kit.Lid.open",
                "this.either.open: - ~",
                "this.bin.open: kit.Bin.open",
                "this.low.open: kit.Box.open",
                "this.top.open: - ~",
                "this.hidden.open: - ~",
                "this.bag.open: kit.Bin.open",
                "this.plain.open: - ~",
                "this.got.open: kit.Bin.open",
                "this.loose.open: - ~",
                "this.lit.open: kit.Lid.open",
                "this.crate.open: kit.Box.open",
                "this.crate.close: kit.Crate.close",
                "this.count.open: - ~",
                "this.gone.open: - ~",
                "this.made.open: - ~",
            ),
            "a.Case.m": ("this.spot.open: kit.Box.open",),
            "a.Shelf.s": (
                "this.box.open: - ~",
                "this.lid.open: - ~",
            ),
            "a.Shelf.n": ("this.box.open: kit.Box.open",),
            "a.f": (
                "shelf.box.open: kit.Box.open",
                "shelf.bin.open: kit.Bin.open",
                "shelf.lit.open: kit.Lid.open",
                "rack.low.open: kit.Box.open",
                "shelf.gone.open: - ~",
            ),
            "a.Room.m": (
                "this.shelf.bin.open: kit.Bin.open",
                "this.shelf.lit.open: kit.Lid.open",
                "this.shelf.gone.bin.open: - ~",
                'this["shelf"].bin.open: - ~',
            ),
        },
    ),
    # A computed key, a pattern or an operator may write any value; a string key
    # and another object's field are read for what they are.
    "a_write_that_hides_its_value": Corner(
        {
            "kit.js": (
                "export class Box { open() {} }\nexport class Bin { open() {} }\n"
            ),
            "a.js": (
                'import { Box, Bin } from "./kit";\n'
                "class A { constructor() { this.x = new Box(); this[key] = 1; } m() { this.x.open(); } }\n"
                "class B { constructor() { this.x = new Box(); [this.x] = make(); } m() { this.x.open(); } }\n"
                "class C { constructor() { this.x = new Box(); this.x ||= new Box(); } m() { this.x.open(); } }\n"
                'class D { constructor() { this["x"] = new Box(); this["y"] = 1; } m() { this.x.open(); } }\n'
                "class E { constructor() { this.x = new Box(); other.x = new Bin(); [this.y] = make(); } m() { this.x.open(); } }\n"
                "class F { constructor() { this.x = new Box(); this.x++; } m() { this.x.open(); } }\n"
                "class G { constructor() { this.x = new Box(); class In { m() { this.x = new Bin(); } } } static s() { this.x = new Bin(); } m() { this.x.open(); } }\n"
                "class H { constructor() { this.x = new Box(); this.x = new Bin(); } m() { this.x.open(); } }\n"
                "class I { constructor() { this.x = new Box(); this[`x`] = 1; } m() { this.x.open(); } }\n"
                "class J { constructor() { this.x = new Box(); } m() { this.x.open(); const o = { x() { this.x = new Bin(); } }; } }\n"
            ),
        },
        {
            "a.A.m": ("this.x.open: - ~",),
            "a.B.m": ("this.x.open: - ~",),
            "a.C.m": ("this.x.open: - ~",),
            "a.D.m": ("this.x.open: kit.Box.open",),
            "a.E.m": ("this.x.open: kit.Box.open",),
            "a.F.m": ("this.x.open: - ~",),
            "a.G.m": ("this.x.open: kit.Box.open",),
            "a.H.m": ("this.x.open: - ~",),
            "a.I.m": ("this.x.open: - ~",),
            "a.J.m": ("this.x.open: kit.Box.open",),
        },
    ),
    # Of the module's function, a class's static method or a namespace's; a nearer
    # binding of the name is read instead, and one that may be written over is
    # not.
    "an_awaited_call_is_its_result": Corner(
        {
            "kit.ts": (
                "export class Box { open() {} static async load(): Promise<Box> { return new Box(); } }\n"
                "export class Bin { open() {} static open() {} }\n"
                "export async function pack() { return new Box(); }\n"
                "export function far(): Promise<Bin> { return gone(); }\n"
                'export async function text(): Promise<string> { return ""; }\n'
            ),
            "a.ts": (
                'import { Box, Bin, pack, far, text } from "./kit";\n'
                'import * as kit from "./kit";\n'
                "async function own() { return new Bin(); }\n"
                "async function f() {\n"
                "  (await pack()).open(); (await far()).open(); (await own()).open(); (await Box.load()).open(); (await kit.pack()).open();\n"
                "  (await text()).open(); (await gone()).open(); (await kit.gone()).open(); (await pack).open(); (await kit.Box.load()).open();\n"
                "  const a = await pack(); a.open(); const b = await (own()); b.open(); const c = await gone(); c.open();\n"
                "}\n"
                "async function g(far) {\n"
                "  async function pack() { return new Bin(); }\n"
                "  const own = async () => new Box();\n"
                "  let late = async () => new Box(); late = other;\n"
                "  (await pack()).open(); (await own()).open(); (await far()).open(); (await late()).open(); (await own.x()).open();\n"
                "}\n"
            ),
        },
        {
            "a.f": (
                "(await pack()).open: kit.Box.open",
                "pack: kit.pack",
                "(await far()).open: kit.Bin.open",
                "far: kit.far",
                "(await own()).open: -",
                "own: a.own",
                "(await Box.load()).open: kit.Box.open",
                "Box.load: kit.Box.load",
                "(await kit.pack()).open: kit.Box.open",
                "kit.pack: kit.pack",
                "(await text()).open: -",
                "text: kit.text",
                "(await gone()).open: -",
                "gone: -",
                "(await kit.gone()).open: -",
                "kit.gone: - ~",
                "(await pack).open: -",
                "(await kit.Box.load()).open: -",
                "kit.Box.load: kit.Box.load",
                "pack: kit.pack",
                "a.open: kit.Box.open",
                "own: a.own",
                "b.open: - ~",
                "gone: -",
                "c.open: - ~",
            ),
            "a.g": (
                "(await pack()).open: kit.Bin.open",
                "pack: a.g.pack",
                "(await own()).open: kit.Box.open",
                "own: a.g.own",
                "(await far()).open: -",
                "far: -",
                "(await late()).open: -",
                "late: a.g.late",
                "(await own.x()).open: -",
                "own.x: - ~",
            ),
        },
    ),
    # `Box.open()` where a parameter or a local is called `Box` is a guess, until
    # its declaration says what it is.
    "a_class_a_nearer_value_hides": Corner(
        {
            "kit.ts": _KIT + ("export default Box;\n"),
            "a.ts": (
                'import { Box, Lid, Bin } from "./kit";\n'
                'import Case from "./kit";\n'
                "class Tub { static fill() {} fill() {} }\n"
                "function f(Box, Lid: Lid, Bin: Box) { Box.create(); Lid.open(); Bin.open(); Lid.seal(); Box.gone(); }\n"
                "function g() { const Tub = new Bin(); Tub.fill(); Tub.open(); { const Bin = make(); Bin.open(); } Bin.open(); }\n"
                "function h(Tub) { Tub.fill(); Tub?.fill(); return () => Tub.fill(); }\n"
                "const Own = class Own { static make() {} m() { Own.make(); } };\n"
                "export const Shown = class Shown { static make() {} m() { Shown.make(); } };\n"
                "function k() { const Tub = class Tub { static fill() {} m() { Tub.fill(); } }; Tub.fill(); }\n"
                "Tub.fill();\n"
            ),
        },
        {
            "a.f": (
                "Box.create: - ~receiver",
                "Lid.open: kit.Lid.open",
                "Bin.open: kit.Box.open",
                "Lid.seal: kit.Lid.seal",
                "Box.gone: - ~receiver",
            ),
            "a.g": (
                "Bin: kit.Bin",
                "Tub.fill: - ~receiver",
                "Tub.open: kit.Bin.open",
                "make: -",
                "Bin.open: kit.Bin.open ~receiver",
                "Bin.open: kit.Bin.open",
            ),
            "a.h": ("Tub.fill: a.Tub.fill ~receiver",),
            "a.Own.m": ("Own.make: a.Own.make",),
            "a.Shown.m": ("Shown.make: a.Shown.make",),
            "a.k": ("Tub.fill: a.Tub.fill ~receiver",),
            "a": ("Tub.fill: a.Tub.fill",),
        },
    ),
    # The class an import names has it, though the barrel exports the class alone;
    # no local of the name, no namespace.
    "a_static_member_through_a_barrel": Corner(
        {
            "kit.ts": _KIT,
            "index.ts": (
                'export { Box, Lid as Cap } from "./kit";\n'
                'export * as all from "./kit";\n'
            ),
            "a.ts": (
                'import { Box, Cap, all } from "./index";\n'
                'import * as whole from "./index";\n'
                "function f() { Box.create(); Cap.open(); Box.gone(); all.Box.create(); whole.Cap.open(); all.create(); Cap.seal(); }\n"
                "function g(Cap) { Cap.open(); { const Box = make(); Box.create(); } }\n"
            ),
        },
        {
            "a.f": (
                "Box.create: kit.Box.create",
                "Cap.open: kit.Lid.open@1",
                "Box.gone: - ~",
                "all.Box.create: - ~",
                "whole.Cap.open: - ~",
                "all.create: - ~",
                "Cap.seal: - ~",
            ),
            "a.g": (
                "Cap.open: - ~",
                "make: -",
                "Box.create: -",
            ),
        },
    ),
    # `console.log()` where nothing binds the name; one the module declares, or a
    # property the project adds to `globalThis`, is its own.
    "a_global_value_is_not_the_projects": Corner(
        {
            "a.js": (
                "class Pen { log() {} now() {} mark() {} }\n"
                "function f(console) { console.log(); Date.now(); }\n"
                "function g() { console.log(); Date.now(); globalThis.console.log(); globalThis.pen.mark(); gone.mark(); globalThis.Date.now(); Math.console.log(); }\n"
                "function h(globalThis) { globalThis.console.log(); }\n"
                "const k = function Date() { Date.log(); return () => Date.log(); };\n"
            ),
            "b.js": (
                "class Pen { log() {} }\n"
                "const console = new Pen();\n"
                "function f() { console.log(); Math.log(); }\n"
            ),
            "e.ts": ("function f(a: Request) { a.console.log(); }\n"),
            "c.js": (
                'import { Pen as Date } from "./d";\n'
                'import { cap as Math, gone as JSON } from "./d";\n'
                "function f() { Date.now(); Math.mark(); JSON.only(); }\n"
            ),
            "d.js": (
                "export class Pen { static now() {} }\n"
                "export class Cap { now() {} mark() {} only() {} }\n"
                "export const cap = new Cap();\n"
            ),
        },
        {
            "a.f": (
                "console.log: a.Pen.log ~1",
                "Date.now: - ~1",
            ),
            "a.g": (
                "console.log: - ~1",
                "Date.now: - ~1",
                "globalThis.console.log: - ~1",
                "globalThis.pen.mark: a.Pen.mark ~1",
                "gone.mark: a.Pen.mark ~1",
                "globalThis.Date.now: - ~1",
                "Math.console.log: a.Pen.log ~1",
            ),
            "a.h": ("globalThis.console.log: a.Pen.log ~1",),
            "a.k": ("Date.log: a.Pen.log ~1",),
            "b.f": (
                "console.log: b.Pen.log",
                "Math.log: - ~1",
            ),
            "c.f": (
                "Date.now: d.Pen.now",
                "Math.mark: d.Cap.mark",
                "JSON.only: - ~",
            ),
            "e.f": ("a.console.log: - ~",),
        },
    ),
    # The nearest class that declares it: a base's is hidden by a field, an
    # accessor or an abstract signature, never by a static member, which no
    # instance reaches.
    "the_member_an_instance_runs": Corner(
        {
            "kit.ts": (
                "export class Base { size() {} open() {} fill() {} pour() {} stay() {} }\n"
                "export class Box extends Base { size() {} static open() {} fill = 1; get pour() { return 1; } }\n"
                "export abstract class Tub extends Base { abstract size(): void; stay(): void; }\n"
                "export interface Cup extends Base { stay(): void }\n"
                "export class Both { static turn() {} turn() {} static only() {} static slot = 1; slot() {} }\n"
                "export class Key extends Base { ['size']() {} 'open'() {} }\n"
                "export function Fn() { function help() {} }\n"
                "Fn.prototype.run = function () {};\n"
            ),
            "a.ts": (
                'import { Base, Box, Tub, Cup, Both, Key, Fn } from "./kit";\n'
                "function g(a: Key) { a.size(); a.open(); a.pour(); }\n"
                "function f(a: Box, b: Tub, c: Cup, d: Both, e: Fn) {\n"
                "  a.size(); a.open(); a.fill(); a.pour(); a.stay(); b.size(); b.stay(); b.open(); c.stay(); c.open();\n"
                "  d.turn(); d.only(); d.slot(); e.run(); e.help();\n"
                "}\n"
            ),
        },
        {
            "a.g": (
                "a.size: - ~",
                "a.open: - ~",
                "a.pour: kit.Base.pour",
            ),
            "a.f": (
                "a.size: kit.Box.size",
                "a.open: kit.Base.open",
                "a.fill: kit.Base.fill ~1",
                "a.pour: kit.Box.pour",
                "a.stay: kit.Base.stay",
                "b.size: kit.Tub.size",
                "b.stay: kit.Base.stay ~1",
                "b.open: kit.Base.open",
                "c.stay: kit.Cup.stay",
                "c.open: kit.Base.open",
                "d.turn: kit.Both.turn@5",
                "d.only: kit.Both.only ~1",
                "d.slot: kit.Both.slot",
                "e.run: kit.Fn.run",
                "e.help: kit.Fn.help",
            ),
        },
    ),
    # By the annotation of the array it is read from; a string index names a
    # property.
    "an_element_of_an_array": Corner(
        {
            "kit.ts": _KIT + ("export type Boxes = Box[];\n"),
            "a.ts": (
                'import { Box, Bin, Lid, Boxes } from "./kit";\n'
                "function f(a: Box[], b: Array<Bin>, c: readonly Lid[], d: Boxes, e: ReadonlyArray<Bin>, g: Bin, h, i: Map<number, Bin>) {\n"
                "  a[0].open(); b[1].open(); c[i].open(); d[0].open(); e[0].open(); g[0].open(); h[0].open(); i[0].open();\n"
                '  a["x"].open(); a[`x`].open(); a.b[0].open(); a[0][1].open();\n'
                "  const j: (Bin)[] = make(); j[0].open(); const [k]: Bin[] = make(); k[0].open();\n"
                "}\n"
            ),
            "b.ts": (
                'import { Bin, Lid } from "./kit";\n'
                "type Array<T> = Lid[];\n"
                "type Loop = Pool; type Pool = Loop;\n"
                "function f(a: Array<Bin>, b: ReadonlyArray, c: Loop) { a[0].open(); b[0].open(); c[0].open(); }\n"
            ),
            "c.ts": (
                'import { ReadonlyArray } from "arrays";\n'
                'import { Bin } from "./kit";\n'
                "function f(a: ReadonlyArray<Bin>) { a[0].open(); }\n"
            ),
        },
        {
            "a.f": (
                "a[0].open: kit.Box.open",
                "b[1].open: kit.Bin.open",
                "c[i].open: kit.Lid.open",
                "d[0].open: kit.Box.open",
                "e[0].open: kit.Bin.open",
                "g[0].open: - ~",
                "h[0].open: - ~",
                "i[0].open: - ~",
                'a["x"].open: - ~',
                "a[`x`].open: - ~",
                "a.b[0].open: - ~",
                "a[0][1].open: - ~",
                "make: -",
                "j[0].open: kit.Bin.open",
                "make: -",
                "k[0].open: - ~",
            ),
            "b.f": (
                "a[0].open: kit.Lid.open",
                "b[0].open: - ~",
                "c[0].open: - ~",
            ),
            "c.f": ("a[0].open: kit.Bin.open ~1",),
        },
    ),
    # An invoked function's place, the function a `bind` wraps, the callee under
    # an operator the grammar puts around it, the class a `new` constructs.
    "the_name_a_call_is_written_by": Corner(
        {
            "kit.ts": _KIT,
            "a.ts": (
                'import { Box } from "./kit";\n'
                'import * as kit from "./kit";\n'
                "function go() {}\n"
                "function f(box: Box) {\n"
                "  (function () {})(); (function named() {})(); (() => {})(); (go)(); go.bind(null)(); go.call(null); go!.bind(1).bind(2)(); kit.Box.create.bind(null)(); (go as any).call(1);\n"
                "  new Box(); new (Box)(); new kit.Bin(); new (class {})(); new (make())(); box?.open(); box!.open(); (box).open();\n"
                '  make()(); go<number>(); box["open"](); `${go()}`; import("./kit"); super.x(); (0, go)(); (box.open)();\n'
                "}\n"
                "async function g(box: Box) { await box.open<number>(1); !go<string>(1); !await box.close<string>(2); await go(); (await go)(); }\n"
                "const h = function () {}();\n"
                "const k = function named() {}();\n"
            ),
        },
        {
            "a.f": (
                "iife_func_4_3: a.f.iife_func_4_3",
                "None: -",
                "iife_arrow_4_48: a.f.iife_arrow_4_48",
                "None: -",
                "go.bind: - ~",
                "go: a.go",
                "go.call: - ~",
                "go.bind: - ~",
                "go!.bind(1).bind: -",
                "go: a.go",
                "kit.Box.create.bind: - ~",
                "kit.Box.create: kit.Box.create",
                "(go as any).call: -",
                "Box: kit.Box",
                "kit.Bin: kit.Bin",
                "(class {}): -",
                "(make()): -",
                "make: -",
                "box.open: kit.Box.open",
                "make: -",
                "None: -",
                "go: a.go",
                "None: -",
                "go: a.go",
                "None: -",
                "super.x: -",
                "None: -",
            ),
            "a.g": (
                "box.open: kit.Box.open",
                "go: a.go",
                "box.close: kit.Box.close",
                "go: a.go",
                "None: -",
            ),
            "a": (
                "iife_direct_9_10: a.iife_direct_9_10",
                "None: -",
            ),
        },
    ),
    # A constructor function's instance runs what its prototype is given, and none
    # of its helpers.
    "a_prototype_gives_its_members": Corner(
        {
            "kit.js": (
                "export function Pen() { this.cap = new Cap(); function help() {} }\n"
                "Pen.prototype.draw = function () { this.cap.shut(); };\n"
                "function Cap() {}\n"
                "Cap.prototype = { shut() {} };\n"
                "export class Other { draw() {} shut() {} help() {} }\n"
                "Other.pen = function () { return new Pen(); };\n"
            ),
            "a.js": (
                'import { Pen, Other } from "./kit";\n'
                'import { Pen as Quill } from "./index";\n'
                "function make() { return new Pen(); }\n"
                "async function made() { return new Pen(); }\n"
                "async function g() { (await made()).draw(); (await made()).help(); const a = new Quill(); a.draw(); }\n"
                "class Desk { constructor() { this.pen = new Quill(); } m() { this.pen.draw(); } }\n"
                "/** @param {Pen} p */\n"
                "function f(p) { p.draw(); p.help(); const a = new Pen(); a.draw(); const b = make(); b.draw(); const c = Other.pen(); c.draw(); c.help(); }\n"
            ),
            "index.js": ('export { Pen } from "./kit";\n'),
        },
        {
            "kit.Pen.draw": ("this.cap.shut: - ~",),
            "a.Desk.m": ("this.pen.draw: kit.Pen.draw",),
            "a.g": (
                "(await made()).draw: -",
                "made: a.made",
                "(await made()).help: -",
                "made: a.made",
                "Quill: kit.Pen",
                "a.draw: kit.Pen.draw",
            ),
            "a.f": (
                "p.draw: kit.Pen.draw",
                "p.help: - ~",
                "Pen: kit.Pen",
                "a.draw: kit.Pen.draw",
                "make: a.make",
                "b.draw: kit.Pen.draw",
                "Other.pen: - ~",
                "c.draw: kit.Pen.draw",
                "c.help: - ~",
            ),
        },
    ),
}


def _placed(node: Node) -> tuple[int, int, str]:
    return node.start_byte, node.end_byte, node.type


class _Recorder(Recorder):
    """What the call pass made of each call of a run's JS/TS files, by
    module, in the order it resolved them."""

    def __init__(self, updater: GraphUpdater) -> None:
        super().__init__(updater)
        self.asked: dict[str, list[JsTsCallsQuery]] = {}
        self.answers: dict[str, list[list[JsTsCallee]]] = {}

    def note(self, ctx: _CallScanContext, call: Node, answer: JsTsCallee) -> None:
        caller = JsTsCallsQuery(
            _placed(ctx.caller_node), ctx.caller_qn, ctx.class_context, []
        )
        asked = self.asked.setdefault(ctx.module_qn, [])
        answers = self.answers.setdefault(ctx.module_qn, [])
        if not asked or asked[-1][:-1] != caller[:-1]:
            asked.append(caller)
            answers.append([])
        asked[-1].calls.append(_placed(call))
        answers[-1].append(answer)

    def patch(self, patch: pytest.MonkeyPatch) -> None:
        super().patch(patch)
        # Under `--engine-mode both` other updaters run beside this one.
        own = self.updater.factory.call_processor
        read_name = CallProcessor._read_call_name
        resolve = CallProcessor._resolve_call_callee

        def named(
            processor: CallProcessor, ctx: _CallScanContext, call_node: Node
        ) -> str | None:
            name = read_name(processor, ctx, call_node)
            if processor is own and ctx.is_js_ts and not name:
                self.note(ctx, call_node, _UNNAMED)
            return name

        def resolved(
            processor: CallProcessor,
            ctx: _CallScanContext,
            call_node: Node,
            call_name: str,
            call_var_types: dict[str, str] | None,
        ) -> tuple[str, str] | None:
            found = resolve(processor, ctx, call_node, call_name, call_var_types)
            if processor is own and ctx.is_js_ts:
                answer = _answer(processor._resolver, call_name, found)
                self.note(ctx, call_node, answer)
            return found

        patch.setattr(CallProcessor, "_read_call_name", named)
        patch.setattr(CallProcessor, "_resolve_call_callee", resolved)


def _answer(
    resolver: CallResolver, name: str, found: tuple[str, str] | None
) -> JsTsCallee:
    """What the call pass has just answered, as the engine hands it back."""
    callee = None if found is None else (str(found[0]), found[1])
    verdict = resolver.last_verdict
    winner = None
    if isinstance(verdict, NameMatch):
        winner, verdict = (
            (verdict.target, verdict.candidates),
            resolution_label(verdict),
        )
    return JsTsCallee(name, callee, str(verdict), winner, resolver.last_bound_member)


class Read(Indexed[_Recorder]):
    """An indexed repository with what each JS/TS call calls, Python's
    answers and the engine's."""

    def __init__(self, repo: Path, scratch: Path) -> None:
        super().__init__(repo, scratch, _Recorder)

    def engine(self) -> dict[str, list[list[JsTsCallee | None] | None]]:
        return js_ts_engine.js_ts_callees(
            self.linked, self.python.asked, self.python.expression_types
        )

    def of(self, caller: str) -> tuple[str, ...]:
        """What the callers of a name after the project's call, as
        `Corner.callees` writes it, each once in a row."""
        caller_qn = f"{PROJECT}.{caller}"
        shown = [
            f"{answer.name}: {_shown(answer)}"
            for module_qn, asked in self.python.asked.items()
            for query, answers in zip(
                asked, self.python.answers[module_qn], strict=True
            )
            if query.qualified_name == caller_qn
            for answer in answers
        ]
        return tuple(callee for callee, _ in groupby(shown))


def _shown(answer: JsTsCallee) -> str:
    name = answer.callee[1].removeprefix(f"{PROJECT}.") if answer.callee else "-"
    if answer.winner is not None:
        return f"{name} ~{answer.winner[1]}"
    return f"{name}{_FOUND_BY[answer.verdict]}"


class Size(NamedTuple):
    """How many calls were compared, how many reach a definition, and how
    many of those exactly."""

    calls: int
    found: int
    exact: int


def _differences(
    where: str,
    query: JsTsCallsQuery,
    python: list[JsTsCallee],
    engine: list[JsTsCallee | None] | None,
) -> list[str]:
    if engine is None:
        return [f"{where} {query[:-1]}: the engine does not know the caller"]
    return [
        f"{where} {query.qualified_name} {call}\n  - {ours}\n  + {found}"
        for call, ours, found in zip(query.calls, python, engine, strict=True)
        if ours != found
    ]


def _assert_same(read: Read) -> Size:
    engine = read.engine()
    differences: list[str] = []
    seen: Counter[bool] = Counter()
    calls = 0
    for module_qn, asked in read.python.asked.items():
        for query, python, found in zip(
            asked, read.python.answers[module_qn], engine[module_qn], strict=True
        ):
            calls += len(python)
            seen.update(
                answer.verdict == cs.EdgeResolution.EXACT
                for answer in python
                if answer.callee is not None
            )
            differences += _differences(read.paths[module_qn], query, python, found)
    assert not differences, (
        f"{len(differences)} calls call another definition, Python's as - and "
        f"the engine's as +; the first {_SHOWN}:\n" + "\n".join(differences[:_SHOWN])
    )
    return Size(calls, seen.total(), seen[True])


class TestTheCalleesArePythons:
    @pytest.mark.parametrize("corner", sorted(CORNERS))
    def test_on_each_corner(self, corner: str, tmp_path: Path) -> None:
        files, callees = CORNERS[corner]
        read = Read(written_repo(tmp_path / "repo", files), tmp_path)

        assert {caller: read.of(caller) for caller in callees} == callees
        assert _assert_same(read).calls

    def test_on_every_js_ts_source_the_tests_write(self, tmp_path: Path) -> None:
        files = {
            f"s{index:04d}/s{extension}": text
            for index, (extension, text) in enumerate(written_snippets())
        }

        size = _assert_same(Read(written_repo(tmp_path / "repo", files), tmp_path))
        # The corpus must not shrink unnoticed.
        assert size.calls > 6_300
        assert size.found > 2_200
        assert size.exact > 1_800

    @pytest.mark.parametrize("seed", _SEEDS)
    def test_on_generated_calls(self, seed: int, tmp_path: Path) -> None:
        sources = generated_name_sources(random.Random(seed), _GENERATED)
        files = {
            f"g{index:04d}{extension}": text
            for index, (extension, text) in enumerate(sources)
        }

        size = _assert_same(
            Read(written_repo(tmp_path / "repo", NAMES_LIBRARY | files), tmp_path)
        )
        assert size.calls > 2_700
        assert size.found > 790
        assert size.exact > 580

    def test_on_damaged_sources(self, tmp_path: Path) -> None:
        rng = random.Random(_SEEDS[0])
        sources = rng.sample(written_snippets(), _DAMAGED)
        sources += generated_name_sources(rng, _DAMAGED // 4)
        files = {
            f"d{index:04d}{extension}": damaged(rng, text)
            for index, (extension, text) in enumerate(sources)
        }

        size = _assert_same(
            Read(written_repo(tmp_path / "repo", NAMES_LIBRARY | files), tmp_path)
        )
        assert size.found > 700
        assert size.exact > 500


@pytest.fixture(scope="module")
def generated(tmp_path_factory: pytest.TempPathFactory) -> Read:
    """One generated repository, for the tests that ask the engine again."""
    root = tmp_path_factory.mktemp("read")
    sources = generated_name_sources(random.Random(_SEEDS[0]), 40)
    files = {
        f"g{index:04d}{extension}": text
        for index, (extension, text) in enumerate(sources)
    }
    return Read(written_repo(root / "repo", NAMES_LIBRARY | files), root)


class TestTheEngineIsAsked:
    def test_on_one_thread_two_and_every_core(self, generated: Read) -> None:
        def on(threads: int) -> dict[str, list[list[JsTsCallee | None] | None]]:
            made = engine_frame.new_engine(threads)
            assert made is not None, "the extension lacks the engine; rebuild it"
            with pytest.MonkeyPatch.context() as patch:
                patch.setattr(engine_frame, "engine", lambda: made)
                return generated.engine()

        one = on(1)

        assert one == generated.engine()
        assert on(2) == one

    def test_a_node_its_file_does_not_hold_has_no_answer(self, tmp_path: Path) -> None:
        source = "function go() {}\nfunction f() { go(); }\n"
        read = Read(written_repo(tmp_path / "repo", {"a.js": source}), tmp_path)
        (query,) = read.python.asked[f"{PROJECT}.a"]
        (start, end, kind) = query.node
        ((at, until, call),) = query.calls
        other_caller = query._replace(node=(start, end - 1, kind))
        other_call = query._replace(calls=[(at, until + 1, call)])

        found = js_ts_engine.js_ts_callees(
            read.linked,
            {
                f"{PROJECT}.a": [other_caller, other_call, query],
                f"{PROJECT}.gone": [query],
            },
        )

        assert found == {
            f"{PROJECT}.a": [None, None, *read.python.answers[f"{PROJECT}.a"]],
            f"{PROJECT}.gone": [None],
        }

    def test_a_file_gone_since_the_fold_has_no_answer(self, tmp_path: Path) -> None:
        source = "function go() {}\nfunction f() { go(); }\n"
        read = Read(written_repo(tmp_path / "repo", {"a.js": source}), tmp_path)
        assert _assert_same(read).exact == 1
        read.linked = read.linked_to_the_disk()
        assert read.engine()[f"{PROJECT}.a"][0] is not None
        (read.repo / "a.js").unlink()

        assert read.engine() == {f"{PROJECT}.a": [None]}

    def test_an_extension_without_it_is_named(
        self, generated: Read, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setattr(engine_frame, "engine", object)

        with pytest.raises(RuntimeError, match=re.escape(ex.JS_TS_ENGINE_MISSING)):
            js_ts_engine.js_ts_callees(generated.linked, {})
