"""Python binding targets that never typed their target (issue #3340).

Three binding forms left their name untyped in the flat type map, so a
method call through it got no CALLS edge (or only the name-only guess when
the method name was unique):

- `with opened() as t`, where `opened` is a `@contextmanager` /
  `@asynccontextmanager` generator: the entered value is the generator's
  yield type, from the `Iterator[T]` / `Generator[T, ...]` return
  annotation, else from the `yield` expressions. A plain factory returning
  a manager instance keeps today's behaviour: the target is typed by the
  manager's `__enter__`, never by the factory's return type.
- `(t := expr)`: the walrus binds `t` to `expr`'s type, exactly as
  `t = expr` does, including in a comprehension filter, where the walrus
  leaks into the enclosing function (PEP 572) while the loop variable
  does not.
- `case Thing() as t`: the alias is the matched class.

Some assertions read the type map directly: the fallback can pick the
right method by coincidence, which would let an edge-level check pass
either way.
"""

from __future__ import annotations

from collections.abc import Iterator

import pytest
from tree_sitter import Node

from codebase_rag import constants as cs
from codebase_rag.graph_updater import GraphUpdater
from codebase_rag.parser_loader import load_parsers
from evals.cgr_graph import _StatefulIngestor

PROJECT = "proj"
THING_GO = f"{PROJECT}.m.Thing.go"
OTHER_GO = f"{PROJECT}.m.Other.go"
HTHING_GO = f"{PROJECT}.helpers.HThing.go"
PTHING_GO = f"{PROJECT}.pkg.contexts.PThing.go"
THING = f"{PROJECT}.m.Thing"
OTHER = f"{PROJECT}.m.Other"
INNER = f"{PROJECT}.m.Inner"
INNER_GO = f"{PROJECT}.m.Inner.go"

SOURCE = (
    "from contextlib import asynccontextmanager, contextmanager\n"
    "from contextlib import contextmanager as cm_alias\n"
    "import contextlib\n"
    "from helpers import contextmanager as fake_contextmanager\n"
    "import helpers\n"
    "from helpers import HBase\n"
    "from helpers import Iterator as HIter\n"
    "from typing import AsyncGenerator, AsyncIterator, Generator, Iterator\n"
    "from typing import Iterator as It\n"
    "import collections.abc\n"
    "import collections.abc as cabc\n"
    "import typing\n"
    "import pkg.contexts\n"
    "\n"
    "\n"
    "class Thing:\n"
    "    def go(self):\n"
    "        return 2\n"
    "\n"
    "    def pair(self) -> tuple['Thing', 'Thing']:\n"
    "        return Thing(), Thing()\n"
    "\n"
    "    def clone(self) -> 'Thing':\n"
    "        return Thing()\n"
    "\n"
    "    def __enter__(self):\n"
    "        return self\n"
    "\n"
    "    def __exit__(self, *exc):\n"
    "        return False\n"
    "\n"
    "\n"
    "class Other:\n"
    "    def go(self):\n"
    "        return 1\n"
    "\n"
    "    def pair(self) -> tuple['Other', 'Other']:\n"
    "        return Other(), Other()\n"
    "\n"
    "    def clone(self) -> 'Other':\n"
    "        return Other()\n"
    "\n"
    "\n"
    "class Inner:\n"
    "    def go(self):\n"
    "        return 3\n"
    "\n"
    "\n"
    "class CustomCM:\n"
    "    def __enter__(self):\n"
    "        return Inner()\n"
    "\n"
    "    def __exit__(self, *exc):\n"
    "        return False\n"
    "\n"
    "\n"
    "def deco(fn):\n"
    "    return fn\n"
    "\n"
    "\n"
    "@contextmanager\n"
    "def opened() -> Iterator[Thing]:\n"
    "    yield Thing()\n"
    "\n"
    "\n"
    "@asynccontextmanager\n"
    "async def aopened() -> AsyncIterator[Thing]:\n"
    "    yield Thing()\n"
    "\n"
    "\n"
    "@contextmanager\n"
    "def generated() -> Generator[Thing, None, None]:\n"
    "    yield Thing()\n"
    "\n"
    "\n"
    "@contextmanager\n"
    "def unannotated():\n"
    "    yield Thing()\n"
    "\n"
    "\n"
    "@contextmanager\n"
    "def mixed_yields(flag):\n"
    "    if flag:\n"
    "        yield Thing()\n"
    "    else:\n"
    "        yield Other()\n"
    "\n"
    "\n"
    "@cm_alias\n"
    "def aliased() -> Iterator[Thing]:\n"
    "    yield Thing()\n"
    "\n"
    "\n"
    "@contextlib.contextmanager\n"
    "def qualified() -> Iterator[Thing]:\n"
    "    yield Thing()\n"
    "\n"
    "\n"
    "@deco\n"
    "@contextmanager\n"
    "def stacked() -> Iterator[Thing]:\n"
    "    yield Thing()\n"
    "\n"
    "\n"
    "def plain_gen() -> Iterator[Thing]:\n"
    "    yield Thing()\n"
    "\n"
    "\n"
    "def make_cm() -> CustomCM:\n"
    "    return CustomCM()\n"
    "\n"
    "\n"
    "def plain_with():\n"
    "    with Thing() as t:\n"
    "        return t.go()\n"
    "\n"
    "\n"
    "def cm_with():\n"
    "    with opened() as t:\n"
    "        return t.go()\n"
    "\n"
    "\n"
    "async def acm_with():\n"
    "    async with aopened() as t:\n"
    "        return t.go()\n"
    "\n"
    "\n"
    "def gen_with():\n"
    "    with generated() as t:\n"
    "        return t.go()\n"
    "\n"
    "\n"
    "def unannotated_with():\n"
    "    with unannotated() as t:\n"
    "        return t.go()\n"
    "\n"
    "\n"
    "def mixed_with(flag):\n"
    "    with mixed_yields(flag) as t:\n"
    "        return t.go()\n"
    "\n"
    "\n"
    "def aliased_with():\n"
    "    with aliased() as t:\n"
    "        return t.go()\n"
    "\n"
    "\n"
    "def qualified_with():\n"
    "    with qualified() as t:\n"
    "        return t.go()\n"
    "\n"
    "\n"
    "def stacked_with():\n"
    "    with stacked() as t:\n"
    "        return t.go()\n"
    "\n"
    "\n"
    "def plain_gen_with():\n"
    "    with plain_gen() as t:\n"
    "        return t.go()\n"
    "\n"
    "\n"
    "def factory_with():\n"
    "    with make_cm() as t:\n"
    "        return t.go()\n"
    "\n"
    "\n"
    "def walrus():\n"
    "    if (t := Thing()) is not None:\n"
    "        return t.go()\n"
    "\n"
    "\n"
    "def walrus_while():\n"
    "    while (t := Thing()) is not None:\n"
    "        return t.go()\n"
    "\n"
    "\n"
    "def walrus_and():\n"
    "    if (t := Thing()) and True:\n"
    "        return t.go()\n"
    "\n"
    "\n"
    "def walrus_comp():\n"
    "    return [t.go() for x in [Thing()] if (t := x) is not None]\n"
    "\n"
    "\n"
    "def walrus_nested():\n"
    "    def inner():\n"
    "        if (t := Thing()) is not None:\n"
    "            return t.go()\n"
    "    inner()\n"
    "\n"
    "\n"
    "def matched(shape):\n"
    "    match shape:\n"
    "        case Thing() as t:\n"
    "            return t.go()\n"
    "\n"
    "\n"
    "def matched_union(shape):\n"
    "    match shape:\n"
    "        case Thing() | Other() as u:\n"
    "            return u.go()\n"
    "\n"
    "\n"
    "def matched_bare(shape):\n"
    "    match shape:\n"
    "        case t:\n"
    "            return t.go()\n"
    "\n"
    "\n"
    "def matched_wildcard(shape):\n"
    "    match shape:\n"
    "        case _ as w:\n"
    "            return w.go()\n"
    "\n"
    "\n"
    "class Holder:\n"
    "    @contextmanager\n"
    "    def release(self) -> Iterator[Thing]:\n"
    "        yield Thing()\n"
    "\n"
    "    def use_release(self):\n"
    "        with self.release() as t:\n"
    "            return t.go()\n"
    "\n"
    "\n"
    "@contextmanager\n"
    "def local_yield():\n"
    "    t = Thing()\n"
    "    yield t\n"
    "\n"
    "\n"
    "@contextmanager\n"
    'def quoted() -> Iterator["Thing"]:\n'
    "    yield Thing()\n"
    "\n"
    "\n"
    "@asynccontextmanager\n"
    "async def aopen_unann():\n"
    "    yield Thing()\n"
    "\n"
    "\n"
    "@asynccontextmanager\n"
    "async def agenerated() -> AsyncGenerator[Thing, None]:\n"
    "    yield Thing()\n"
    "\n"
    "\n"
    "@fake_contextmanager\n"
    "def fake_cm() -> Iterator[Thing]:\n"
    "    yield Thing()\n"
    "\n"
    "\n"
    "class BaseHolder:\n"
    "    @contextmanager\n"
    "    def release(self) -> Iterator[Thing]:\n"
    "        yield Thing()\n"
    "\n"
    "\n"
    "class SubHolder(BaseHolder):\n"
    "    def use_inherited_release(self):\n"
    "        with self.release() as t:\n"
    "            return t.go()\n"
    "\n"
    "\n"
    "def make_thing_cm() -> Thing:\n"
    "    return Thing()\n"
    "\n"
    "\n"
    "def local_yield_with():\n"
    "    with local_yield() as t:\n"
    "        return t.go()\n"
    "\n"
    "\n"
    "def quoted_with():\n"
    "    with quoted() as t:\n"
    "        return t.go()\n"
    "\n"
    "\n"
    "async def aopen_unann_with():\n"
    "    async with aopen_unann() as t:\n"
    "        return t.go()\n"
    "\n"
    "\n"
    "async def agenerated_with():\n"
    "    async with agenerated() as t:\n"
    "        return t.go()\n"
    "\n"
    "\n"
    "def fake_cm_with():\n"
    "    with fake_cm() as t:\n"
    "        return t.go()\n"
    "\n"
    "\n"
    "def walrus_lambda():\n"
    "    f = lambda: (t := Thing())\n"  # noqa: E731 - a lambda is the point here
    "    return f()\n"
    "\n"
    "\n"
    "def walrus_then_assign():\n"
    "    if (t := Thing()) is not None:\n"
    "        pass\n"
    "    t = Other()\n"
    "    return t.go()\n"
    "\n"
    "\n"
    "def retry_walrus():\n"
    "    mgr = make_thing_cm()\n"
    "    with mgr as s:\n"
    "        if (w := s) is not None:\n"
    "            return w.go()\n"
    "\n"
    "\n"
    "def matched_then_assign(shape):\n"
    "    match shape:\n"
    "        case Thing() as t:\n"
    "            pass\n"
    "    t = Other()\n"
    "    return t.go()\n"
    "\n"
    "\n"
    "@contextmanager\n"
    "def aliased_ann() -> It[Thing]:\n"
    "    yield Thing()\n"
    "\n"
    "\n"
    "@contextmanager\n"
    "def multi_same():\n"
    "    yield Thing()\n"
    "    yield Thing()\n"
    "\n"
    "\n"
    "def aliased_ann_with():\n"
    "    with aliased_ann() as t:\n"
    "        return t.go()\n"
    "\n"
    "\n"
    "def multi_same_with():\n"
    "    with multi_same() as t:\n"
    "        return t.go()\n"
    "\n"
    "\n"
    "def matched_qualified(shape):\n"
    "    match shape:\n"
    "        case helpers.HThing() as t:\n"
    "            return t.go()\n"
    "\n"
    "\n"
    "def matched_bare_typed():\n"
    "    s = Thing()\n"
    "    match s:\n"
    "        case t:\n"
    "            return t.go()\n"
    "\n"
    "\n"
    "class CrossSub(HBase):\n"
    "    def use_cross_release(self):\n"
    "        with self.release() as t:\n"
    "            return t.go()\n"
    "\n"
    "\n"
    "def matched_alias_then_unknown(shape):\n"
    "    match shape:\n"
    "        case Thing() as t:\n"
    "            pass\n"
    "        case Unknown() as t:\n"
    "            pass\n"
    "    return t.go()\n"
    "\n"
    "\n"
    "def matched_bare_direct():\n"
    "    match Thing():\n"
    "        case t:\n"
    "            return t.go()\n"
    "\n"
    "\n"
    "@contextmanager\n"
    "def weird_ann(x) -> HIter[Thing]:\n"
    "    yield x\n"
    "\n"
    "\n"
    "def weird_ann_with():\n"
    "    with weird_ann(Thing()) as t:\n"
    "        return t.go()\n"
    "\n"
    "\n"
    "@contextmanager\n"
    "def rebound_factory():\n"
    "    t = Other()\n"
    "    t = Thing()\n"
    "    yield t\n"
    "\n"
    "\n"
    "@contextmanager\n"
    "def stale_rebind_factory():\n"
    "    t = Thing()\n"
    "    t = opaque()\n"
    "    yield t\n"
    "\n"
    "\n"
    "def stale_rebind_with():\n"
    "    with stale_rebind_factory() as t:\n"
    "        return t.go()\n"
    "\n"
    "\n"
    "@contextmanager\n"
    "def annotated_factory():\n"
    "    t = Thing()\n"
    "    t: Thing\n"
    "    yield t\n"
    "\n"
    "\n"
    "def annotated_factory_with():\n"
    "    with annotated_factory() as t:\n"
    "        return t.go()\n"
    "\n"
    "\n"
    "@contextmanager\n"
    "def yield_before_binding():\n"
    "    yield t\n"
    "    t = Thing()\n"
    "\n"
    "\n"
    "def rebound_factory_with():\n"
    "    with rebound_factory() as t:\n"
    "        return t.go()\n"
    "\n"
    "\n"
    "def yield_before_binding_with():\n"
    "    with yield_before_binding() as t:\n"
    "        return t.go()\n"
    "\n"
    "\n"
    "def comprehension_walrus_shadow():\n"
    "    x = Other()\n"
    "    return [t.go() for x in [Thing()] if (t := x) is not None]\n"
    "\n"
    "\n"
    "def comprehension_walrus_then_rebound():\n"
    "    ys = [t.go() for x in [Thing()] if (t := x) is not None]\n"
    "    t = Other()\n"
    "    return t.go()\n"
    "\n"
    "\n"
    "def comprehension_walrus_then_match_alias(shape):\n"
    "    ys = [t.go() for x in [Thing()] if (t := x) is not None]\n"
    "    match shape:\n"
    "        case Other() as t:\n"
    "            return t.go()\n"
    "\n"
    "\n"
    "def matched_bare_subject_rebound_after_match():\n"
    "    s = Thing()\n"
    "    match s:\n"
    "        case t:\n"
    "            pass\n"
    "    s = Other()\n"
    "    return t.go()\n"
    "\n"
    "\n"
    "@contextmanager\n"
    "def dotted_abc_iterator(x) -> collections.abc.Iterator[Thing]:\n"
    "    yield x\n"
    "\n"
    "\n"
    "def dotted_abc_iterator_with():\n"
    "    with dotted_abc_iterator(Thing()) as t:\n"
    "        return t.go()\n"
    "\n"
    "\n"
    "@contextmanager\n"
    "def typing_iterator(x) -> typing.Iterator[Thing]:\n"
    "    yield x\n"
    "\n"
    "\n"
    "def typing_iterator_with():\n"
    "    with typing_iterator(Thing()) as t:\n"
    "        return t.go()\n"
    "\n"
    "\n"
    "@asynccontextmanager\n"
    "async def dotted_abc_async_iterator(x) -> collections.abc.AsyncIterator[Thing]:\n"
    "    yield x\n"
    "\n"
    "\n"
    "async def dotted_abc_async_iterator_with():\n"
    "    async with dotted_abc_async_iterator(Thing()) as t:\n"
    "        return t.go()\n"
    "\n"
    "\n"
    "@contextmanager\n"
    "def aliased_abc_iterator(x) -> cabc.Iterator[Thing]:\n"
    "    yield x\n"
    "\n"
    "\n"
    "def aliased_abc_iterator_with():\n"
    "    with aliased_abc_iterator(Thing()) as t:\n"
    "        return t.go()\n"
    "\n"
    "\n"
    "@contextmanager\n"
    "def branch_rebound_factory(flag):\n"
    "    t = Thing()\n"
    "    if flag:\n"
    "        t = Other()\n"
    "    yield t\n"
    "\n"
    "\n"
    "def branch_rebound_factory_with(flag):\n"
    "    with branch_rebound_factory(flag) as t:\n"
    "        return t.go()\n"
    "\n"
    "\n"
    "@contextmanager\n"
    "def branch_local_factory(flag):\n"
    "    t = Other()\n"
    "    if flag:\n"
    "        t = Thing()\n"
    "        yield t\n"
    "    else:\n"
    "        yield Thing()\n"
    "\n"
    "\n"
    "def branch_local_factory_with(flag):\n"
    "    with branch_local_factory(flag) as t:\n"
    "        return t.go()\n"
    "\n"
    "\n"
    "@contextmanager\n"
    "def short_circuit_walrus_factory(flag):\n"
    "    t = Thing()\n"
    "    if flag and (t := Other()):\n"
    "        pass\n"
    "    yield t\n"
    "\n"
    "\n"
    "def short_circuit_walrus_factory_with(flag):\n"
    "    with short_circuit_walrus_factory(flag) as t:\n"
    "        return t.go()\n"
    "\n"
    "\n"
    "@contextmanager\n"
    "def shadowed_factory():\n"
    "    yield Thing()\n"
    "\n"
    "\n"
    "def shadowed_factory_with():\n"
    "    with shadowed_factory() as t:\n"
    "        return t.go()\n"
    "\n"
    "\n"
    "def module_factory_with():\n"
    "    with helpers.h_opened() as t:\n"
    "        return t.go()\n"
    "\n"
    "\n"
    "def locally_defined_factory_with():\n"
    "    @contextmanager\n"
    "    def shadowed_factory():\n"
    "        yield Other()\n"
    "\n"
    "    with shadowed_factory() as t:\n"
    "        return t.go()\n"
    "\n"
    "\n"
    "def parameter_factory_with(shadowed_factory):\n"
    "    with shadowed_factory() as t:\n"
    "        return t.go()\n"
    "\n"
    "\n"
    "def shadowed_module_factory_with(helpers):\n"
    "    with helpers.h_opened() as t:\n"
    "        return t.go()\n"
    "\n"
    "\n"
    "def matched_rebound_class(shape):\n"
    "    Thing = Other\n"
    "    match shape:\n"
    "        case Thing() as t:\n"
    "            return t.go()\n"
    "\n"
    "\n"
    "def matched_parameter_class(shape, Thing):\n"
    "    match shape:\n"
    "        case Thing() as t:\n"
    "            return t.go()\n"
    "\n"
    "\n"
    "def dotted_package_factory_with():\n"
    "    with pkg.contexts.p_opened() as t:\n"
    "        return t.go()\n"
    "\n"
    "\n"
    "def matched_unresolved_after_binding(shape, Pattern):\n"
    "    t = Thing()\n"
    "    match shape:\n"
    "        case Pattern() as t:\n"
    "            return t.go()\n"
    "\n"
    "\n"
    "def matched_union_after_binding(shape):\n"
    "    t = Thing()\n"
    "    match shape:\n"
    "        case Thing() | Other() as t:\n"
    "            return t.go()\n"
    "\n"
    "\n"
    "def matched_capture_after_binding(shape):\n"
    "    t = Thing()\n"
    "    match shape:\n"
    "        case t:\n"
    "            return t.go()\n"
    "\n"
    "\n"
    "def matched_two_aliases(shape):\n"
    "    match shape:\n"
    "        case Thing() as t:\n"
    "            return t.go()\n"
    "        case Other() as t:\n"
    "            return t.go()\n"
    "\n"
    "\n"
    "@contextmanager\n"
    "def loop_rebound_factory(xs):\n"
    "    t = Thing()\n"
    "    for t in xs:\n"
    "        pass\n"
    "    yield t\n"
    "\n"
    "\n"
    "def loop_rebound_factory_with(xs):\n"
    "    with loop_rebound_factory(xs) as t:\n"
    "        return t.go()\n"
    "\n"
    "\n"
    "@contextmanager\n"
    "def unpacked_factory(pair):\n"
    "    t = Thing()\n"
    "    t, u = pair\n"
    "    yield t\n"
    "\n"
    "\n"
    "def unpacked_factory_with(pair):\n"
    "    with unpacked_factory(pair) as t:\n"
    "        return t.go()\n"
    "\n"
    "\n"
    "@contextmanager\n"
    "def loop_then_bound_factory(xs):\n"
    "    for t in xs:\n"
    "        pass\n"
    "    t = Thing()\n"
    "    yield t\n"
    "\n"
    "\n"
    "def loop_then_bound_factory_with(xs):\n"
    "    with loop_then_bound_factory(xs) as t:\n"
    "        return t.go()\n"
    "\n"
    "\n"
    "@contextmanager\n"
    "def yields_then_returns():\n"
    "    yield Thing()\n"
    "    return Other()\n"
    "\n"
    "\n"
    "def yields_then_returns_with():\n"
    "    with yields_then_returns() as t:\n"
    "        return t.go()\n"
    "\n"
    "\n"
    "@contextmanager\n"
    "def copied_local_factory():\n"
    "    original = Thing()\n"
    "    resource = original\n"
    "    yield resource\n"
    "\n"
    "\n"
    "def copied_local_factory_with():\n"
    "    with copied_local_factory() as t:\n"
    "        return t.go()\n"
    "\n"
    "\n"
    "def nested_capture_of_an_alias(shape):\n"
    "    t = Other()\n"
    "    match shape:\n"
    "        case Thing() as t:\n"
    "            match t:\n"
    "                case u:\n"
    "                    return u.go()\n"
    "\n"
    "\n"
    "def comprehension_walrus_then_unknown(opaque):\n"
    "    ys = [x for x in [Thing()] if (t := x) is not None]\n"
    "    t = opaque()\n"
    "    return t.go()\n"
    "\n"
    "\n"
    "def nonlocal_walrus_rebinding():\n"
    "    t = Thing()\n"
    "\n"
    "    def inner():\n"
    "        nonlocal t\n"
    "        if (t := Other()):\n"
    "            pass\n"
    "\n"
    "    inner()\n"
    "    return t.go()\n"
    "\n"
    "\n"
    "@contextmanager\n"
    "def parameter_branch_factory(t, flag):\n"
    "    if flag:\n"
    "        t = Thing()\n"
    "    yield t\n"
    "\n"
    "\n"
    "def parameter_branch_factory_with(x, flag):\n"
    "    with parameter_branch_factory(x, flag) as t:\n"
    "        return t.go()\n"
    "\n"
    "\n"
    "@contextmanager\n"
    "def elif_walrus_factory(a):\n"
    "    t = Thing()\n"
    "    if a:\n"
    "        pass\n"
    "    elif (t := Other()):\n"
    "        pass\n"
    "    yield t\n"
    "\n"
    "\n"
    "def elif_walrus_factory_with(a):\n"
    "    with elif_walrus_factory(a) as t:\n"
    "        return t.go()\n"
    "\n"
    "\n"
    "def annotated_then_union_alias(shape):\n"
    "    t: Thing = Thing()\n"
    "    match shape:\n"
    "        case Thing() | Other() as t:\n"
    "            return t.go()\n"
    "\n"
    "\n"
    "def nonlocal_walrus_copying_an_inner_local():\n"
    "    t = Other()\n"
    "    x = Thing()\n"
    "\n"
    "    def inner():\n"
    "        nonlocal t\n"
    "        x = Other()\n"
    "        if (t := x):\n"
    "            pass\n"
    "\n"
    "    inner()\n"
    "    return t.go()\n"
    "\n"
    "\n"
    "def matched_alias_then_unpack(shape):\n"
    "    t = Other()\n"
    "    match shape:\n"
    "        case Thing() as t:\n"
    "            a, b = t.pair()\n"
    "            return a.go()\n"
    "\n"
    "\n"
    "def make_pair() -> tuple[Thing, Other]:\n"
    "    return Thing(), Other()\n"
    "\n"
    "\n"
    "def unpacked_subject_capture():\n"
    "    s, other = make_pair()\n"
    "    match s:\n"
    "        case t:\n"
    "            return t.go()\n"
    "\n"
    "\n"
    "def capture_then_unpack():\n"
    "    s = Thing()\n"
    "    t = Other()\n"
    "    match s:\n"
    "        case t:\n"
    "            a, b = t.pair()\n"
    "            return a.go()\n"
    "\n"
    "\n"
    "def unpacked_subject_capture_then_unpack():\n"
    "    s, other = make_pair()\n"
    "    match s:\n"
    "        case t:\n"
    "            a, b = t.pair()\n"
    "            return a.go()\n"
    "\n"
    "\n"
    "def unpack_before_capture():\n"
    "    s = Other()\n"
    "    t = Thing()\n"
    "    a, b = t.pair()\n"
    "    match s:\n"
    "        case t:\n"
    "            return a.go()\n"
    "\n"
    "\n"
    "def unpack_before_alias(shape):\n"
    "    t = Thing()\n"
    "    a, b = t.pair()\n"
    "    match shape:\n"
    "        case Other() as t:\n"
    "            return a.go()\n"
    "\n"
    "\n"
    "def unpack_in_an_earlier_agreeing_arm(shape):\n"
    "    t = Other()\n"
    "    match shape:\n"
    "        case Thing(x=1) as t:\n"
    "            a, b = t.pair()\n"
    "            return a.go()\n"
    "        case Thing() as t:\n"
    "            return t.go()\n"
    "\n"
    "\n"
    "def alias_then_capture():\n"
    "    s = Other()\n"
    "    match s:\n"
    "        case Thing() as t:\n"
    "            a, b = t.pair()\n"
    "            return a.go()\n"
    "        case t:\n"
    "            return t.go()\n"
    "\n"
    "\n"
    "def captures_disagree():\n"
    "    x = Thing()\n"
    "    y = Other()\n"
    "    match x:\n"
    "        case t:\n"
    "            t.go()\n"
    "    match y:\n"
    "        case t:\n"
    "            return t.go()\n"
    "\n"
    "\n"
    "def loop_then_alias(shape):\n"
    "    for t in [Other()]:\n"
    "        pass\n"
    "    match shape:\n"
    "        case Thing() as t:\n"
    "            return t.go()\n"
    "\n"
    "\n"
    "def nonlocal_walrus_shadowed_constructor():\n"
    "    t = Other()\n"
    "\n"
    "    def inner(Thing):\n"
    "        nonlocal t\n"
    "        if (t := Thing()):\n"
    "            pass\n"
    "\n"
    "    inner(Other)\n"
    "    return t.go()\n"
    "\n"
    "\n"
    "def capture_arm_then_alias(shape, flag):\n"
    "    match shape:\n"
    "        case t if flag:\n"
    "            return t.go()\n"
    "        case Thing() as t:\n"
    "            return t.go()\n"
    "\n"
    "\n"
    "def mixed_factory_after_binding(flag):\n"
    "    t = Thing()\n"
    "    with mixed_yields(flag) as t:\n"
    "        return t.go()\n"
    "\n"
    "\n"
    "def mixed_factory_after_alias(flag):\n"
    "    other = Inner()\n"
    "    t = other\n"
    "    t = Thing()\n"
    "    with mixed_yields(flag) as t:\n"
    "        return t.go()\n"
    "\n"
    "\n"
    "@contextmanager\n"
    "def receiver_before_argument_factory():\n"
    "    t = Thing()\n"
    "    resource = t.clone(t := Other())\n"
    "    yield resource\n"
    "\n"
    "\n"
    "def receiver_before_argument_factory_with():\n"
    "    with receiver_before_argument_factory() as r:\n"
    "        return r.go()\n"
    "\n"
    "\n"
    "@contextmanager\n"
    "def local_callable_factory():\n"
    "    Thing = Other()\n"
    "    yield Thing()\n"
    "\n"
    "\n"
    "def local_callable_factory_with():\n"
    "    with local_callable_factory() as t:\n"
    "        return t.go()\n"
    "\n"
    "\n"
    "@contextmanager\n"
    "def parameter_constructor_factory(Thing):\n"
    "    t = Thing()\n"
    "    yield t\n"
    "\n"
    "\n"
    "def parameter_constructor_factory_with():\n"
    "    with parameter_constructor_factory(Other) as t:\n"
    "        return t.go()\n"
    "\n"
    "\n"
    "@contextmanager\n"
    "def parameter_constructor_yield_factory(Thing):\n"
    "    yield Thing()\n"
    "\n"
    "\n"
    "def parameter_constructor_yield_factory_with():\n"
    "    with parameter_constructor_yield_factory(Other) as t:\n"
    "        return t.go()\n"
    "\n"
    "\n"
    "@contextmanager\n"
    "def walrus_in_value_factory(consume):\n"
    "    t = Thing()\n"
    "    result = consume(t := Other())\n"
    "    yield t\n"
    "\n"
    "\n"
    "def walrus_in_value_factory_with(consume):\n"
    "    with walrus_in_value_factory(consume) as t:\n"
    "        return t.go()\n"
    "\n"
    "\n"
    "@contextmanager\n"
    "def target_after_walrus_factory(wrap):\n"
    "    t = wrap(t := Other())\n"
    "    yield t\n"
    "\n"
    "\n"
    "def target_after_walrus_factory_with(wrap):\n"
    "    with target_after_walrus_factory(wrap) as t:\n"
    "        return t.go()\n"
    "\n"
    "\n"
    "@contextmanager\n"
    "def thing_after_walrus_factory():\n"
    "    t = Thing(t := Other())\n"
    "    yield t\n"
    "\n"
    "\n"
    "def thing_after_walrus_factory_with():\n"
    "    with thing_after_walrus_factory() as t:\n"
    "        return t.go()\n"
    "\n"
    "\n"
    "def matched_same_alias_twice(shape):\n"
    "    match shape:\n"
    "        case Thing(x=1) as t:\n"
    "            return t.go()\n"
    "        case Thing() as t:\n"
    "            return t.go()\n"
)

PKG_CONTEXTS = (
    "from contextlib import contextmanager\n"
    "\n"
    "\n"
    "class PThing:\n"
    "    def go(self):\n"
    "        return 4\n"
    "\n"
    "\n"
    "@contextmanager\n"
    "def p_opened():\n"
    "    yield PThing()\n"
)

CHILD = (
    "from helpers import HBase\n"
    "\n"
    "\n"
    "class ChildSub(HBase):\n"
    "    def use_child_release(self):\n"
    "        with self.release() as t:\n"
    "            return t.go()\n"
)

HELPERS = (
    "from contextlib import contextmanager as cm\n"
    "from typing import Iterator\n"
    "\n"
    "\n"
    "def contextmanager(fn):\n"
    "    return fn\n"
    "\n"
    "\n"
    "class Iterator:\n"
    "    pass\n"
    "\n"
    "\n"
    "class HThing:\n"
    "    def go(self):\n"
    "        return 1\n"
    "\n"
    "\n"
    "class HBase:\n"
    "    @cm\n"
    "    def release(self) -> Iterator[HThing]:\n"
    "        yield HThing()\n"
    "\n"
    "\n"
    "@cm\n"
    "def h_opened():\n"
    "    yield HThing()\n"
)


@pytest.fixture(scope="module")
def built(tmp_path_factory: pytest.TempPathFactory) -> GraphUpdater:
    repo = tmp_path_factory.mktemp("binding_targets") / PROJECT
    repo.mkdir(parents=True, exist_ok=True)
    (repo / "m.py").write_text(SOURCE, encoding="utf-8")
    (repo / "helpers.py").write_text(HELPERS, encoding="utf-8")
    (repo / "child.py").write_text(CHILD, encoding="utf-8")
    (repo / "pkg").mkdir(exist_ok=True)
    (repo / "pkg" / "__init__.py").write_text("", encoding="utf-8")
    (repo / "pkg" / "contexts.py").write_text(PKG_CONTEXTS, encoding="utf-8")
    parsers, queries = load_parsers()
    updater = GraphUpdater(
        ingestor=_StatefulIngestor(), repo_path=repo, parsers=parsers, queries=queries
    )
    updater.run(force=True)
    return updater


def _calls(updater: GraphUpdater) -> dict[str, dict[str, str]]:
    """{caller's simple name: {callee qn: resolution}} for CALLS from m.py & child.py."""
    ingestor = updater.ingestor
    assert isinstance(ingestor, _StatefulIngestor)
    found: dict[str, dict[str, str]] = {}
    for edge in ingestor.keyed_edges:
        _src_label, src, rel, _dst_label, dst, _site = edge
        if rel != cs.RelationshipType.CALLS or not str(src).startswith(
            (f"{PROJECT}.m.", f"{PROJECT}.child.")
        ):
            continue
        resolution = ingestor.edge_props.get(edge, {}).get(cs.KEY_RESOLUTION)
        found.setdefault(str(src).rsplit(".", 1)[-1], {})[str(dst)] = str(resolution)
    return found


def _calls_at(updater: GraphUpdater, caller: str, statement: str) -> dict[str, str]:
    lines = SOURCE.splitlines()
    start = next(i for i, text in enumerate(lines) if text.startswith(f"def {caller}("))
    line = next(i for i in range(start, len(lines)) if lines[i].strip() == statement)
    ingestor = updater.ingestor
    assert isinstance(ingestor, _StatefulIngestor)
    found: dict[str, str] = {}
    for edge in ingestor.keyed_edges:
        _src_label, src, rel, _dst_label, dst, site = edge
        if (
            rel != cs.RelationshipType.CALLS
            or str(src) != f"{PROJECT}.m.{caller}"
            or dict(site or ()).get("line") != line + 1
        ):
            continue
        resolution = ingestor.edge_props.get(edge, {}).get(cs.KEY_RESOLUTION)
        found[str(dst)] = str(resolution)
    return found


def _functions(node: Node) -> Iterator[Node]:
    for child in node.children:
        if child.type == cs.TS_PY_FUNCTION_DEFINITION:
            yield child
        yield from _functions(child)


def _local_types(updater: GraphUpdater, function: str) -> dict[str, str]:
    parsers, _ = load_parsers()
    tree = parsers[cs.SupportedLanguage.PYTHON].parse(SOURCE.encode())
    node = next(
        candidate
        for candidate in _functions(tree.root_node)
        if (candidate.child_by_field_name("name").text or b"").decode() == function
    )
    engine = updater.factory.type_inference.python_type_inference
    return engine.build_local_variable_type_map(node, f"{PROJECT}.m")


EXACT = str(cs.EdgeResolution.EXACT)


def test_core_binding_targets_and_controls(built: GraphUpdater) -> None:
    calls = _calls(built)
    assert calls["plain_with"].get(THING_GO) == EXACT
    for fn in ("cm_with", "acm_with"):
        assert calls[fn].get(THING_GO) == EXACT, fn
        assert OTHER_GO not in calls[fn], fn
    assert calls["walrus"].get(THING_GO) == EXACT
    assert OTHER_GO not in calls["walrus"]
    assert _local_types(built, "walrus").get("t") == "Thing"
    assert calls["matched"].get(THING_GO) == EXACT
    assert OTHER_GO not in calls["matched"]
    assert _local_types(built, "matched").get("t") == THING
    assert calls["factory_with"].get(INNER_GO) == EXACT
    assert _local_types(built, "factory_with").get("t") == INNER
    assert calls["shadowed_factory_with"].get(THING_GO) == EXACT
    assert calls["module_factory_with"].get(HTHING_GO) == EXACT


def test_contextmanager_annotations_decorators_and_methods(built: GraphUpdater) -> None:
    calls = _calls(built)
    for fn in (
        "gen_with",
        "unannotated_with",
        "aliased_with",
        "qualified_with",
        "stacked_with",
        "use_release",
        "local_yield_with",
        "quoted_with",
        "aopen_unann_with",
        "agenerated_with",
        "use_inherited_release",
        "aliased_ann_with",
        "multi_same_with",
        "dotted_abc_iterator_with",
        "typing_iterator_with",
        "dotted_abc_async_iterator_with",
        "aliased_abc_iterator_with",
    ):
        assert calls[fn].get(THING_GO) == EXACT, fn
    assert OTHER_GO not in calls["use_release"]
    assert calls["use_cross_release"].get(HTHING_GO) == EXACT
    assert calls["use_child_release"].get(HTHING_GO) == EXACT
    assert calls["dotted_package_factory_with"].get(PTHING_GO) == EXACT


def test_contextmanager_untyped_and_shadowed_factories(built: GraphUpdater) -> None:
    calls = _calls(built)
    for fn in (
        "mixed_with",
        "plain_gen_with",
        "fake_cm_with",
        "weird_ann_with",
        "yield_before_binding_with",
        "stale_rebind_with",
        "locally_defined_factory_with",
        "parameter_factory_with",
        "local_callable_factory_with",
        "parameter_constructor_factory_with",
        "parameter_constructor_yield_factory_with",
    ):
        assert calls.get(fn, {}).get(THING_GO) != EXACT, fn
    assert calls.get("shadowed_module_factory_with", {}).get(HTHING_GO) != EXACT
    assert _local_types(built, "stale_rebind_with").get("t") is None
    assert "t" not in _local_types(built, "mixed_factory_after_binding")
    assert "t" not in _local_types(built, "mixed_factory_after_alias")
    assert calls.get("mixed_factory_after_alias", {}).get(INNER_GO) != EXACT


def test_contextmanager_factory_control_flow_and_rebindings(
    built: GraphUpdater,
) -> None:
    calls = _calls(built)
    for fn in (
        "rebound_factory_with",
        "annotated_factory_with",
        "branch_local_factory_with",
        "loop_then_bound_factory_with",
        "yields_then_returns_with",
        "copied_local_factory_with",
    ):
        assert calls[fn].get(THING_GO) == EXACT, fn
        assert calls[fn].get(OTHER_GO) != EXACT, fn

    for fn in (
        "branch_rebound_factory_with",
        "short_circuit_walrus_factory_with",
        "loop_rebound_factory_with",
        "unpacked_factory_with",
        "parameter_branch_factory_with",
        "elif_walrus_factory_with",
    ):
        assert calls.get(fn, {}).get(THING_GO) != EXACT, fn


def test_contextmanager_factory_walrus_evaluation_order(built: GraphUpdater) -> None:
    calls = _calls(built)
    assert calls["walrus_in_value_factory_with"].get(OTHER_GO) == EXACT
    assert THING_GO not in calls["walrus_in_value_factory_with"]
    assert calls["thing_after_walrus_factory_with"].get(THING_GO) == EXACT
    assert OTHER_GO not in calls["thing_after_walrus_factory_with"]
    assert calls["receiver_before_argument_factory_with"].get(THING_GO) == EXACT
    assert OTHER_GO not in calls["receiver_before_argument_factory_with"]
    assert calls["target_after_walrus_factory_with"].get(OTHER_GO) != EXACT


def test_walrus_positions_comprehension_leaking_and_scoping(
    built: GraphUpdater,
) -> None:
    calls = _calls(built)
    for fn in ("walrus_while", "walrus_and", "walrus_comp", "retry_walrus"):
        assert calls[fn].get(THING_GO) == EXACT, fn
    assert OTHER_GO not in calls["walrus_comp"]
    assert _local_types(built, "walrus_comp").get("t") == "Thing"
    assert "t" not in _local_types(built, "walrus_nested")
    assert "t" not in _local_types(built, "walrus_lambda")
    assert _local_types(built, "walrus_then_assign").get("t") == "Other"
    assert calls["comprehension_walrus_shadow"].get(THING_GO) == EXACT
    assert _local_types(built, "comprehension_walrus_shadow").get("t") == "Thing"


def test_comprehension_walrus_precedence_and_nonlocal_walrus(
    built: GraphUpdater,
) -> None:
    calls_rebound = _calls_at(
        built, "comprehension_walrus_then_rebound", "return t.go()"
    )
    assert calls_rebound.get(OTHER_GO) == EXACT
    assert THING_GO not in calls_rebound
    assert _local_types(built, "comprehension_walrus_then_rebound").get("t") == "Other"

    calls_alias = _calls_at(
        built, "comprehension_walrus_then_match_alias", "return t.go()"
    )
    assert calls_alias.get(OTHER_GO) == EXACT
    assert THING_GO not in calls_alias
    assert (
        _local_types(built, "comprehension_walrus_then_match_alias").get("t") == OTHER
    )

    calls = _calls(built)
    assert calls.get("comprehension_walrus_then_unknown", {}).get(THING_GO) != EXACT
    assert "t" not in _local_types(built, "comprehension_walrus_then_unknown")

    assert calls["nonlocal_walrus_rebinding"].get(OTHER_GO) == EXACT
    assert THING_GO not in calls["nonlocal_walrus_rebinding"]
    assert (
        calls.get("nonlocal_walrus_copying_an_inner_local", {}).get(THING_GO) != EXACT
    )
    assert calls.get("nonlocal_walrus_shadowed_constructor", {}).get(THING_GO) != EXACT


def test_match_captures_and_qualified_class_patterns(built: GraphUpdater) -> None:
    calls = _calls(built)
    assert calls["matched_qualified"].get(HTHING_GO) == EXACT
    assert calls["matched_bare_typed"].get(THING_GO) == EXACT
    assert calls["matched_bare_direct"].get(THING_GO) == EXACT
    assert calls["matched_same_alias_twice"].get(THING_GO) == EXACT
    assert OTHER_GO not in calls["matched_same_alias_twice"]
    assert calls["nested_capture_of_an_alias"].get(THING_GO) == EXACT
    assert OTHER_GO not in calls["nested_capture_of_an_alias"]
    assert _local_types(built, "matched_then_assign").get("t") == "Other"

    for fn in (
        "matched_union",
        "matched_bare",
        "matched_wildcard",
        "matched_alias_then_unknown",
        "matched_bare_subject_rebound_after_match",
        "matched_rebound_class",
        "matched_parameter_class",
        "matched_unresolved_after_binding",
        "matched_union_after_binding",
        "matched_capture_after_binding",
        "matched_two_aliases",
        "annotated_then_union_alias",
    ):
        assert calls.get(fn, {}).get(THING_GO) != EXACT, fn

    for fn in (
        "matched_alias_then_unknown",
        "matched_bare_subject_rebound_after_match",
        "matched_unresolved_after_binding",
        "matched_capture_after_binding",
        "annotated_then_union_alias",
    ):
        assert "t" not in _local_types(built, fn), fn
    assert _local_types(built, "matched_rebound_class").get("t") != THING
    assert _local_types(built, "matched_parameter_class").get("t") != THING


def test_match_unpacking_ordering_and_arm_agreement(built: GraphUpdater) -> None:
    for fn, stmt in (
        ("matched_alias_then_unpack", "return a.go()"),
        ("unpacked_subject_capture", "return t.go()"),
        ("capture_then_unpack", "return a.go()"),
        ("unpacked_subject_capture_then_unpack", "return a.go()"),
        ("unpack_before_capture", "return a.go()"),
        ("unpack_before_alias", "return a.go()"),
        ("unpack_in_an_earlier_agreeing_arm", "return a.go()"),
        ("loop_then_alias", "return t.go()"),
    ):
        site = _calls_at(built, fn, stmt)
        assert site.get(THING_GO) == EXACT, (fn, site)
        assert OTHER_GO not in site, (fn, site)

    assert _local_types(built, "unpack_before_capture").get("t") == "Other"
    assert _local_types(built, "unpack_before_alias").get("t") == OTHER
    assert _local_types(built, "loop_then_alias").get("t") == THING

    assert (
        _calls_at(built, "alias_then_capture", "return a.go()").get(OTHER_GO) != EXACT
    )
    assert "t" not in _local_types(built, "alias_then_capture")
    assert _calls_at(built, "captures_disagree", "t.go()").get(OTHER_GO) != EXACT
    assert "t" not in _local_types(built, "captures_disagree")
    assert (
        _calls_at(built, "capture_arm_then_alias", "return t.go()").get(THING_GO)
        != EXACT
    )
