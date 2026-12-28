"""End-to-end contracts for SystemVerilog scopes and design-unit references."""

from __future__ import annotations

from pathlib import Path
from unittest.mock import MagicMock, patch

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


def test_an_inner_import_hides_the_routine_of_the_module_around_it(
    tmp_path: Path,
) -> None:
    sink = _index(
        tmp_path,
        {
            "inner.sv": """package p; task run; endtask task halt; endtask endpackage
module chip;
  task run; endtask
  task explicit_one; import p::run; run(); endtask
  task starred; import p::*; run(); halt(); endtask
  task plain; run(); endtask
  initial begin run(); end
endmodule
""",
        },
    )
    chip = "hdl.inner.chip"
    assert _edges(sink, cs.RelationshipType.CALLS) == {
        (f"{chip}.explicit_one", "hdl.inner.p.run"),
        (f"{chip}.starred", "hdl.inner.p.run"),
        (f"{chip}.starred", "hdl.inner.p.halt"),
        (f"{chip}.plain", f"{chip}.run"),
        (f"{chip}.chip", f"{chip}.run"),
    }


def test_a_static_call_finds_its_class_through_the_scopes_around_it(
    tmp_path: Path,
) -> None:
    counter = """  class Counter;
    static function int threshold(); return 8; endfunction
  endclass
"""
    sink = _index(
        tmp_path,
        {
            "ops.sv": f"""package ops;
{counter}
  function int within_ops(); return Counter::threshold(); endfunction
endpackage
""",
            "user.sv": f"""{counter}
module wild; import ops::*; initial $display(Counter::threshold()); endmodule
module named; import ops::Counter; initial $display(Counter::threshold()); endmodule
module own; initial $display(Counter::threshold()); endmodule
module absent; initial $display(Missing::threshold()); endmodule
""",
        },
    )
    packaged = "hdl.ops.ops.Counter.threshold"
    assert _edges(sink, cs.RelationshipType.CALLS) == {
        ("hdl.ops.ops.within_ops", packaged),
        ("hdl.user.wild.wild", packaged),
        ("hdl.user.named.named", packaged),
        ("hdl.user.own.own", "hdl.user.Counter.threshold"),
    }


def test_the_imports_of_an_included_header_count_where_it_is_included(
    tmp_path: Path,
) -> None:
    sink = _index(
        tmp_path,
        {
            "ops.sv": "package ops; task run; endtask task stop; endtask endpackage\n",
            "ops.svh": "import ops::*;\n",
            "stop.svh": "import ops::stop;\n",
            "both.svh": '`include "ops.svh"\n',
            "user.sv": """module indirect;
`include "both.svh"
  initial run();
endmodule
module named;
`include "stop.svh"
  initial begin stop(); run(); end
endmodule
module without; initial run(); endmodule
""",
            "top.sv": '`include "ops.svh"\nmodule top; initial run(); endmodule\n',
        },
    )
    assert _edges(sink, cs.RelationshipType.CALLS) == {
        ("hdl.user.indirect.indirect", "hdl.ops.ops.run"),
        ("hdl.user.named.named", "hdl.ops.ops.stop"),
        ("hdl.top.top.top", "hdl.ops.ops.run"),
    }


def test_generate_blocks_keep_their_own_instances(tmp_path: Path) -> None:
    sink = _index(
        tmp_path,
        {
            "units.sv": """module leaf; task tick; endtask endmodule
module root; task tock; endtask endmodule
""",
            "top.sv": """module top;
  root r();
  if (1) begin : a
    leaf u();
    task first; u.tick(); endtask
  end
  if (1) begin : b
    leaf u();
    task second; begin u.tick(); r.tock(); end endtask
  end
  leaf twice();
  leaf twice();
  task outside; u.tick(); twice.tick(); endtask
endmodule
""",
        },
    )
    calls = _edges(sink, cs.RelationshipType.CALLS)
    assert {edge for edge in calls if edge[0] != "hdl.top.top.top"} == {
        ("hdl.top.top.first", "hdl.units.leaf.tick"),
        ("hdl.top.top.second", "hdl.units.leaf.tick"),
        ("hdl.top.top.second", "hdl.units.root.tock"),
    }


def test_a_design_unit_spans_its_body(tmp_path: Path) -> None:
    sink = _index(
        tmp_path,
        {
            "unit.sv": """module chip(
  input logic clk
);
  initial $finish;
endmodule
module old(clk);
  input clk;
endmodule
""",
        },
    )
    spans = {
        (call.args[1][cs.KEY_NAME], label): (
            call.args[1][cs.KEY_START_LINE],
            call.args[1][cs.KEY_END_LINE],
        )
        for call in sink.ensure_node_batch.call_args_list
        if (label := call.args[0]) in (cs.NodeLabel.CLASS, cs.NodeLabel.METHOD)
    }
    assert spans == {
        ("chip", cs.NodeLabel.CLASS): (1, 5),
        ("chip", cs.NodeLabel.METHOD): (1, 5),
        ("old", cs.NodeLabel.CLASS): (6, 8),
        ("old", cs.NodeLabel.METHOD): (6, 8),
    }


def test_a_note_on_a_design_unit_goes_stale_when_its_body_changes(
    tmp_path: Path,
) -> None:
    def anchor(folder: str, delay: int) -> object:
        source = (
            f"module chip(input logic clk);\n  initial #{delay} $finish;\nendmodule\n"
        )
        sink = _index(tmp_path / folder, {"unit.sv": source})
        return next(
            call.args[1][cs.KEY_ANCHOR_HASH]
            for call in sink.ensure_node_batch.call_args_list
            if call.args[0] == cs.NodeLabel.METHOD
        )

    first = anchor("one", 1)
    assert anchor("same", 1) == first
    assert anchor("two", 2) != first


def test_many_imports_are_not_read_again_for_every_call(tmp_path: Path) -> None:
    count = 400
    packages = "".join(
        f"package p{i}; task t{i}; endtask endpackage\n" for i in range(count)
    )
    imports = "".join(f"  import p{i}::*;\n" for i in range(count))
    calls = "".join(f"  initial t{i}();\n" for i in range(count))
    asked: list[str] = []

    from codebase_rag.function_registry import FunctionRegistryTrie

    plain = FunctionRegistryTrie.get

    def get(self: FunctionRegistryTrie, qn: str, *default: object) -> object:
        asked.append(qn)
        return plain(self, qn, *default)

    with patch.object(FunctionRegistryTrie, "get", get):
        sink = _index(
            tmp_path,
            {"p.sv": packages, "top.sv": f"module top;\n{imports}{calls}endmodule\n"},
        )
    assert len(_edges(sink, cs.RelationshipType.CALLS)) == count
    # Every call against every import would ask 160,000 times.
    assert len(asked) < 50 * count
