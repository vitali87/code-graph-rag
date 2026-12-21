"""End-to-end contracts for SystemVerilog scopes and design-unit references."""

from __future__ import annotations

from pathlib import Path
from unittest.mock import MagicMock

import pytest

from codebase_rag import constants as cs
from codebase_rag.graph_updater import GraphUpdater
from codebase_rag.language_spec import get_language_for_extension
from codebase_rag.parser_loader import load_parsers

pytest.importorskip("tree_sitter_systemverilog")

_DESIGN = {
    "rtl/logic_pkg.sv": """package logic_pkg;
  function automatic int inc(input int x); return x + 1; endfunction
  task automatic show(input int x); $display("%d", inc(x)); endtask
endpackage
""",
    "rtl/flip.v": """module flip(d, q);
  input d;
  output q;
  assign q = !d;
endmodule
""",
    "rtl/bus.sv": """interface bus;
  logic valid;
  task push; valid = 1; endtask
endinterface
""",
    "rtl/helpers.svh": """function automatic int twice(input int value);
  return value * 2;
endfunction
""",
    "rtl/top.sv": """`include "helpers.svh"
module chip;
  import logic_pkg::*;
  wire q;
  bus channel();
  flip u0(.d(1'b1), .q(q));
  task run;
    show(twice(inc(0)));
    channel.push();
  endtask
  initial begin
    run();
    logic_pkg::show(3);
  end
endmodule
""",
    "rtl/testbench.sv": """program automatic testbench;
  initial logic_pkg::show(1);
endprogram
""",
}


def _index(root: Path, files: dict[str, str]) -> MagicMock:
    for name, source in files.items():
        path = root / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(source, encoding="utf-8")
    sink = MagicMock()
    parsers, queries = load_parsers()
    GraphUpdater(
        ingestor=sink,
        repo_path=root,
        project_name="hdl",
        parsers=parsers,
        queries=queries,
    ).run()
    return sink


def _nodes(sink: MagicMock, label: cs.NodeLabel) -> set[str]:
    return {
        c.args[1][cs.KEY_QUALIFIED_NAME]
        for c in sink.ensure_node_batch.call_args_list
        if c.args[0] == label and cs.KEY_QUALIFIED_NAME in c.args[1]
    }


def _edges(sink: MagicMock, kind: cs.RelationshipType) -> set[tuple[str, str]]:
    return {
        (c.args[0][2], c.args[2][2])
        for c in sink.ensure_relationship_batch.call_args_list
        if c.args[1] == kind
    }


@pytest.fixture
def design(tmp_path: Path) -> MagicMock:
    return _index(tmp_path, _DESIGN)


@pytest.mark.parametrize("suffix", [".sv", ".svh", ".v", ".vh"])
def test_systemverilog_extensions(suffix: str) -> None:
    assert get_language_for_extension(suffix) == "systemverilog"


def test_file_docs_stay_separate_from_design_unit_docs(tmp_path: Path) -> None:
    sink = _index(
        tmp_path,
        {
            "bus.sv": "/// Bus protocol.\n\n/** Bus ports. */\ninterface bus; endinterface\n",
            "top.sv": "/** Board wiring. */\n\nmodule top; endmodule\n",
            "fifo.sv": "/// FIFO controller.\nmodule fifo; endmodule\n",
            "test.v": "// Copyright 2025\n\nmodule test; endmodule\n",
        },
    )
    docs = {
        call.args[1][cs.KEY_NAME]: call.args[1].get(cs.KEY_DOCSTRING)
        for call in sink.ensure_node_batch.call_args_list
        if call.args[0] == cs.NodeLabel.MODULE
    }
    assert docs == {
        "bus.sv": "Bus protocol.",
        "top.sv": "Board wiring.",
        "fifo.sv": None,
        "test.v": None,
    }
    assert any(
        call.args[0] == cs.NodeLabel.CLASS
        and call.args[1][cs.KEY_NAME] == "fifo"
        and call.args[1].get(cs.KEY_DOCSTRING) == "FIFO controller."
        for call in sink.ensure_node_batch.call_args_list
    )


def test_design_unit_and_subroutine_ownership(design: MagicMock) -> None:
    assert _nodes(design, cs.NodeLabel.CLASS) == {
        "hdl.rtl.logic_pkg.logic_pkg",
        "hdl.rtl.top.chip",
        "hdl.rtl.flip.flip",
        "hdl.rtl.bus.bus",
        "hdl.rtl.testbench.testbench",
    }
    assert _nodes(design, cs.NodeLabel.FUNCTION) == {"hdl.rtl.helpers.twice"}
    assert _edges(design, cs.RelationshipType.DEFINES_METHOD) == {
        (f"hdl.rtl.{owner}", f"hdl.rtl.{owner}.{name}")
        for owner, name in (
            ("top.chip", "chip"),
            ("top.chip", "run"),
            ("bus.bus", "bus"),
            ("bus.bus", "push"),
            ("flip.flip", "flip"),
            ("logic_pkg.logic_pkg", "inc"),
            ("logic_pkg.logic_pkg", "show"),
            ("testbench.testbench", "testbench"),
        )
    }


def test_packages_and_includes_resolve_to_files(design: MagicMock) -> None:
    assert _edges(design, cs.RelationshipType.IMPORTS) == {
        ("hdl.rtl.top", "hdl.rtl.logic_pkg"),
        ("hdl.rtl.top", "hdl.rtl.helpers"),
        ("hdl.rtl.testbench", "hdl.rtl.logic_pkg"),
    }


def test_calls_start_at_the_enclosing_task_or_design_unit(design: MagicMock) -> None:
    unit = "hdl.rtl.top.chip.chip"
    run = "hdl.rtl.top.chip.run"
    package = "hdl.rtl.logic_pkg.logic_pkg"
    assert _edges(design, cs.RelationshipType.CALLS) == {
        (unit, "hdl.rtl.flip.flip.flip"),
        (unit, "hdl.rtl.bus.bus.bus"),
        (unit, run),
        (unit, f"{package}.show"),
        (run, f"{package}.inc"),
        (run, f"{package}.show"),
        (run, "hdl.rtl.helpers.twice"),
        (run, "hdl.rtl.bus.bus.push"),
        (f"{package}.show", f"{package}.inc"),
        ("hdl.rtl.testbench.testbench.testbench", f"{package}.show"),
    }
    assert _edges(design, cs.RelationshipType.INSTANTIATES) == {
        (unit, "hdl.rtl.bus.bus"),
        (unit, "hdl.rtl.flip.flip"),
    }


def test_header_macros_emit_the_declared_names_at_the_invocation(
    tmp_path: Path,
) -> None:
    files = {
        "rtl/templates.svh": """`ifndef TEMPLATES_SVH
`define TEMPLATES_SVH
`define LEAF(name) module name(input wire clk); endmodule
`define BUMP(name) function automatic int name(input int n); return n+1; endfunction
`endif
""",
        "rtl/user.sv": """`include "templates.svh"
`LEAF(worker)
module top(input wire clk);
  `BUMP(next_step)
  worker unit(clk);
  initial $display("%d",next_step(0));
endmodule
""",
    }
    sink = _index(tmp_path, files)
    assert _edges(sink, cs.RelationshipType.CALLS) == {
        ("hdl.rtl.user.top.top", "hdl.rtl.user.worker.worker"),
        ("hdl.rtl.user.top.top", "hdl.rtl.user.top.next_step"),
    }
    generated = {
        (str(c.args[0]), c.args[1][cs.KEY_NAME], c.args[1][cs.KEY_START_LINE])
        for c in sink.ensure_node_batch.call_args_list
        if c.args[1].get(cs.KEY_GENERATED)
    }
    assert generated == {
        ("Class", "worker", 2),
        ("Method", "worker", 2),
        ("Method", "next_step", 4),
    }


def test_unavailable_macros_and_compound_bodies_do_not_make_definitions(
    tmp_path: Path,
) -> None:
    sink = _index(
        tmp_path,
        {
            "header.vh": "`define UNIT(n) module n; endmodule\n",
            "missing.v": "`UNIT(unseen)\n",
            "computed.sv": "module `UNKNOWN(input logic clk); endmodule\n",
            "off.sv": """`include "header.vh"
`undef UNIT
`UNIT(disabled)
`define MANY(a,b) module a; endmodule module b; endmodule
`MANY(first,second)
`define SELF(n) `SELF(n)
`SELF(recursive)
""",
        },
    )
    assert not _nodes(sink, cs.NodeLabel.CLASS)
    assert not _nodes(sink, cs.NodeLabel.METHOD)


def test_scoped_imports_do_not_cross_modules_or_pick_a_wildcard_tie(
    tmp_path: Path,
) -> None:
    sink = _index(
        tmp_path,
        {
            "mix.sv": """package a; task run; endtask endpackage
package b; task run; endtask endpackage
module left; import a::*; initial run(); endmodule
module right; import b::run; initial run(); endmodule
module both; import a::*, b::*; initial run(); endmodule
module none; initial run(); endmodule
module local_user;
  import a::*;
  task run; endtask
  initial run();
endmodule
""",
        },
    )
    assert _edges(sink, cs.RelationshipType.CALLS) == {
        ("hdl.mix.left.left", "hdl.mix.a.run"),
        ("hdl.mix.right.right", "hdl.mix.b.run"),
        ("hdl.mix.local_user.local_user", "hdl.mix.local_user.run"),
    }
    assert not _edges(sink, cs.RelationshipType.IMPORTS)


def test_each_instance_has_its_own_utf8_site_and_target(tmp_path: Path) -> None:
    line = "  /* μ */ leaf #(.SIZE(2)) first(.clk(clk)), second(clk);"
    sink = _index(
        tmp_path,
        {
            "units.sv": "module leaf #(parameter int SIZE = 1)(input logic clk); endmodule\n",
            "top.sv": f"module top(input logic clk);\n{line}\nendmodule\n",
        },
    )
    sites = {
        (
            str(c.args[1]),
            c.args[2][2],
            props[cs.KEY_LINE],
            line.encode()[props[cs.KEY_COL] : props[cs.KEY_END_COL]].decode(),
        )
        for c in sink.ensure_relationship_batch.call_args_list
        if c.args[1] in (cs.RelationshipType.CALLS, cs.RelationshipType.INSTANTIATES)
        and (props := c.kwargs.get("properties"))
    }
    assert sites == {
        (rel, target, 2, site)
        for rel, target in (
            ("CALLS", "hdl.units.leaf.leaf"),
            ("INSTANTIATES", "hdl.units.leaf"),
        )
        for site in ("first(.clk(clk))", "second(clk)")
    }


@pytest.mark.parametrize("reingest", [False, True], ids=["batch", "watch"])
def test_editing_an_included_macro_retracts_the_old_unit_and_inbound_calls(
    tmp_path: Path, reingest: bool
) -> None:
    from codebase_rag.tests.test_incremental_interface_skip import (
        _clean,
        _edit_after_cache,
        _materialise,
        _snapshot,
        _updater,
    )
    from evals.cgr_graph import _StatefulIngestor

    root = tmp_path / "hdl"
    files = {
        "defs.svh": "`define UNIT(n) module n; endmodule\n",
        "units.sv": '`include "defs.svh"\n`UNIT(worker)\n',
        "top.sv": "module chip; worker u(); endmodule\n",
    }
    _materialise(root, files)
    store = _StatefulIngestor()
    _updater(store, root).run(force=True)
    assert any(
        str(target).endswith(".worker.worker") for _, _, _, _, target in store.edges
    )
    _edit_after_cache(
        root, {"defs.svh": "`define UNIT(n) module replacement; endmodule\n"}
    )
    updater = _updater(store, root)
    if reingest:
        updater.reingest([root / "defs.svh"])
    else:
        updater.run()
    assert _snapshot(store) == _clean(root)
    assert not any(
        str(target).endswith(".worker.worker") for _, _, _, _, target in store.edges
    )
    assert any(str(uid).endswith(".replacement.replacement") for _, uid in store.nodes)


def test_nested_headers_resolve_through_include_and_prefer_the_local_path(
    tmp_path: Path,
) -> None:
    sink = _index(
        tmp_path,
        {
            "include/bus/types.svh": "`define CELL(n) module n; endmodule\n",
            "include/bus/wrapper.svh": '`include "types.svh"\n',
            "include/local.vh": "`define ELSE(n) module n; endmodule\n",
            "rtl/local.vh": "task pulse; endtask\n",
            "rtl/local.sv": """`include "bus/wrapper.svh"
`include "local.vh"
`CELL(inner)
module circuit;
  inner u();
  initial pulse();
endmodule
""",
        },
    )
    assert _edges(sink, cs.RelationshipType.IMPORTS) == {
        ("hdl.rtl.local", "hdl.include.bus.wrapper"),
        ("hdl.include.bus.wrapper", "hdl.include.bus.types"),
        ("hdl.rtl.local", "hdl.rtl.local.vh"),
    }
    assert _edges(sink, cs.RelationshipType.CALLS) == {
        ("hdl.rtl.local.circuit.circuit", "hdl.rtl.local.inner.inner"),
        ("hdl.rtl.local.circuit.circuit", "hdl.rtl.local.vh.pulse"),
    }


def test_explicit_unresolved_import_cannot_fall_through_to_a_wildcard(
    tmp_path: Path,
) -> None:
    sink = _index(
        tmp_path,
        {
            "unresolved.sv": """package lib; task work; endtask endpackage
module chip;
  import lib::*;
  import unseen::work;
  initial work();
endmodule
""",
        },
    )
    assert not _edges(sink, cs.RelationshipType.CALLS)


def test_static_and_local_calls_retain_the_class_inside_its_package(
    tmp_path: Path,
) -> None:
    files = {
        "types.sv": """package ops;
  class Counter;
    int value;
    function new(); value = 0; endfunction
    function int read(); return value; endfunction
    static function int threshold(); return 8; endfunction
    task advance(); if (read() < threshold()) value++; endtask
  endclass
endpackage
""",
        "user.sv": """module tb;
  initial $display("%d",ops::Counter::threshold());
endmodule
""",
    }
    sink = _index(tmp_path, files)
    counter = "hdl.types.ops.Counter"
    assert _edges(sink, cs.RelationshipType.IMPORTS) == {("hdl.user", "hdl.types")}
    assert (counter, f"{counter}.new") in _edges(
        sink, cs.RelationshipType.DEFINES_METHOD
    )
    assert _edges(sink, cs.RelationshipType.CALLS) == {
        (f"{counter}.advance", f"{counter}.read"),
        (f"{counter}.advance", f"{counter}.threshold"),
        ("hdl.user.tb.tb", f"{counter}.threshold"),
    }
