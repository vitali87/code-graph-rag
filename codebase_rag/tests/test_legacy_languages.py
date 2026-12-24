"""Structural index, literal dependencies and named calls for legacy source."""

from pathlib import Path
from unittest.mock import MagicMock

import pytest

from codebase_rag import constants as cs
from codebase_rag.graph_updater import GraphUpdater
from codebase_rag.parser_loader import load_parsers
from codebase_rag.parsers.legacy import pli
from codebase_rag.parsers.legacy.index import Project
from codebase_rag.parsers.legacy.model import PLI
from codebase_rag.tools.ast_grep_service import _structural_tier_ids
from codebase_rag.tools.language_catalog import ast_grep_languages

_FILES = {
    "calc/scale.F90": """module Units
  implicit none
  type :: measure
    integer :: value
  end type measure
contains
  subroutine convert(item)
    type(measure) :: item
    call adjust(item%value)
  end subroutine convert
  subroutine adjust(value)
    integer :: value
    value = value * 2
  end subroutine adjust
end module Units
""",
    "calc/main.f90": """program Report
  use units, only: measure, scale => convert
  implicit none
  type(measure) :: x
  x%value = 3
  call Scale(x)
  print *, x%value
end program Report
""",
    "pay/card.cpy": "       01 CARD-REC.\n          05 AMOUNT PIC 9(3) VALUE 7.\n",
    "pay/pay.cbl": """000100 IDENTIFICATION DIVISION.
000200 PROGRAM-ID. PAYROLL.
000300 DATA DIVISION.
000400 WORKING-STORAGE SECTION.
000500 COPY CARD.
000600 PROCEDURE DIVISION.
000700     PERFORM RUN-PAY
000800     GOBACK.
000900 RUN-PAY.
001000     CALL 'CALCTAX' USING AMOUNT.
001100 END PROGRAM PAYROLL.
""",
    "pay/calc.cob": """       >>SOURCE FORMAT FREE
identification division.
program-id. CALCTAX.
data division.
linkage section.
01 amount pic 9(3).
procedure division using amount.
    display amount
    goback.
end program CALCTAX.
""",
    "orders/fields.plinc": """DCL 1 CUSTOMER,
      2 ID FIXED DEC(7);
""",
    "orders/submit.pli": """Submit: PROC OPTIONS(MAIN);
  %INCLUDE fields;
  /* café */ CALL Ship;
  Ship: PROCEDURE;
    PUT SKIP LIST('sent');
  END Ship;
END Submit;
""",
    "stock/items.rpgleinc": """dcl-ds Item qualified;
  count int(10);
end-ds;
""",
    "stock/app.rpgle": """**free
ctl-opt dftactgrp(*no) main(Inventory);
/copy 'items.rpgleinc'
dcl-proc Inventory;
  callp Reorder();
end-proc;
dcl-proc Reorder;
  Item.count += 1;
end-proc;
""",
}


def _graph(root: Path, files: dict[str, str]) -> MagicMock:
    for name, text in files.items():
        path = root / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text, encoding="utf-8")
    sink = MagicMock()
    parsers, queries = load_parsers()
    GraphUpdater(
        ingestor=sink,
        repo_path=root,
        parsers=parsers,
        queries=queries,
        project_name="demo",
    ).run(force=True)
    return sink


def _edges(graph: MagicMock, rel: cs.RelationshipType) -> set[tuple[str, str]]:
    return {
        (call.args[0][2], call.args[2][2])
        for call in graph.ensure_relationship_batch.call_args_list
        if call.args[1] == rel
    }


def _nodes(graph: MagicMock, label: cs.NodeLabel) -> dict[str, tuple[int, int]]:
    return {
        props[cs.KEY_QUALIFIED_NAME]: (props[cs.KEY_START_LINE], props[cs.KEY_END_LINE])
        for call in graph.ensure_node_batch.call_args_list
        if call.args[0] == label and (props := call.args[1])
    }


@pytest.fixture
def graph(tmp_path: Path) -> MagicMock:
    return _graph(tmp_path, _FILES)


def test_catalog_and_pattern_search_distinguish_non_bundled_readers() -> None:
    catalog = {e.name: e.extensions for e in ast_grep_languages() if e.installed}
    for name, extensions in {
        "Fortran": {".f", ".F90", ".f95"},
        "COBOL": {".cpy", ".cbl", ".COB"},
        "PL/I": {".pli", ".pl1", ".PLINC"},
        "RPG": {".rpg", ".rpgle", ".SQLRPGLE"},
    }.items():
        assert extensions <= set(catalog[name])
        assert not extensions.intersection(_structural_tier_ids())


def test_definition_spans_include_owners_and_end_statements(graph: MagicMock) -> None:
    assert _nodes(graph, cs.NodeLabel.CLASS) == {
        "demo.calc.scale_F90.Units": (1, 15),
        "demo.calc.scale_F90.Units.measure": (3, 5),
        "demo.pay.card_cpy.CARD-REC": (1, 2),
        "demo.orders.fields_plinc.CUSTOMER": (1, 2),
        "demo.stock.items_rpgleinc.Item": (1, 3),
    }
    assert _nodes(graph, cs.NodeLabel.FUNCTION) == {
        "demo.calc.main_f90.Report": (1, 8),
        "demo.pay.pay_cbl.PAYROLL": (2, 11),
        "demo.pay.pay_cbl.PAYROLL.RUN-PAY": (9, 10),
        "demo.pay.calc_cob.CALCTAX": (3, 10),
        "demo.orders.submit_pli.Submit": (1, 7),
        "demo.orders.submit_pli.Submit.Ship": (4, 6),
        "demo.stock.app_rpgle.Inventory": (4, 6),
        "demo.stock.app_rpgle.Reorder": (7, 9),
    }
    module = "demo.calc.scale_F90.Units"
    assert _edges(graph, cs.RelationshipType.DEFINES_METHOD) == {
        (module, f"{module}.convert"),
        (module, f"{module}.adjust"),
    }


def test_copybooks_includes_and_modules_resolve_to_their_files(
    graph: MagicMock,
) -> None:
    assert _edges(graph, cs.RelationshipType.IMPORTS) == {
        ("demo.calc.main_f90", "demo.calc.scale_F90"),
        ("demo.pay.pay_cbl", "demo.pay.card_cpy"),
        ("demo.orders.submit_pli", "demo.orders.fields_plinc"),
        ("demo.stock.app_rpgle", "demo.stock.items_rpgleinc"),
    }


def test_named_calls_resolve_case_insensitively_and_keep_source_spelling(
    graph: MagicMock,
) -> None:
    unit = "demo.calc.scale_F90.Units"
    assert _edges(graph, cs.RelationshipType.CALLS) == {
        ("demo.calc.main_f90.Report", f"{unit}.convert"),
        (f"{unit}.convert", f"{unit}.adjust"),
        ("demo.pay.pay_cbl.PAYROLL", "demo.pay.pay_cbl.PAYROLL.RUN-PAY"),
        ("demo.pay.pay_cbl.PAYROLL.RUN-PAY", "demo.pay.calc_cob.CALCTAX"),
        ("demo.orders.submit_pli.Submit", "demo.orders.submit_pli.Submit.Ship"),
        ("demo.stock.app_rpgle.Inventory", "demo.stock.app_rpgle.Reorder"),
    }


def test_call_sites_use_utf8_byte_columns(graph: MagicMock) -> None:
    sites: set[tuple[str, int, bytes]] = set()
    for call in graph.ensure_relationship_batch.call_args_list:
        if call.args[1] != cs.RelationshipType.CALLS:
            continue
        props = call.kwargs["properties"]
        line = props[cs.KEY_LINE]
        module = call.args[0][2].split(".")[2]
        stem, suffix = module.rsplit("_", 1)
        path = call.args[0][2].split(".")[1]
        text = _FILES[f"{path}/{stem}.{suffix}"].splitlines()[line - 1].encode()
        sites.add((path, line, text[props[cs.KEY_COL] : props[cs.KEY_END_COL]]))
    assert sites == {
        ("calc", 6, b"Scale"),
        ("calc", 9, b"adjust"),
        ("pay", 7, b"RUN-PAY"),
        ("pay", 10, b"'CALCTAX'"),
        ("orders", 3, b"Ship"),
        ("stock", 5, b"Reorder"),
    }


def test_fixed_form_columns_and_continuations(tmp_path: Path) -> None:
    graph = _graph(
        tmp_path,
        {
            "old.f": """C     SUBROUTINE FAKE()
      SUBROUTINE DOUT(N)
      INTEGER N
      CALL PRINTN
     +  (N)
      END
      SUBROUTINE PRINTN(N)
      INTEGER N
      PRINT *, N
      END
""",
            "hello.RPG": """     PHello            B
      *                  EXSR      Fake
     C                   EXSR      Show
     C     Show          BEGSR
     C                   ENDSR
     PHello            E
""",
        },
    )
    assert _nodes(graph, cs.NodeLabel.FUNCTION) == {
        "demo.old_f.DOUT": (2, 6),
        "demo.old_f.PRINTN": (7, 10),
        "demo.hello_RPG.Hello": (1, 6),
        "demo.hello_RPG.Hello.Show": (4, 5),
    }
    assert _edges(graph, cs.RelationshipType.CALLS) == {
        ("demo.old_f.DOUT", "demo.old_f.PRINTN"),
        ("demo.hello_RPG.Hello", "demo.hello_RPG.Hello.Show"),
    }


def test_comments_strings_prototypes_and_indirect_calls_are_not_edges(
    tmp_path: Path,
) -> None:
    graph = _graph(
        tmp_path,
        {
            "bind.f90": """program main
  interface
    subroutine fake()
    end subroutine
  end interface
  ! call activate()
  print *, "call activate()"
  call item%activate()
end program
subroutine activate()
end subroutine
""",
            "main.cob": """       IDENTIFICATION DIVISION.
       PROGRAM-ID. EXAMPLE.
       PROCEDURE DIVISION.
      *    CALL 'CALCTAX'.
           DISPLAY "CALL 'CALCTAX'".
           CALL CALCTAX.
           GOBACK. *> PERFORM FAKE.
""",
            "calc.cbl": _FILES["pay/calc.cob"],
            "do.pli": """Example: procedure;
  /* call Worker; end;
     fake: proc; */
  put skip list('call Worker;');
  if ok then do;
    x = 2;
  end;
  Worker: proc; end Worker;
end Example;
""",
            "check.rpgle": """**free
dcl-proc Bill;
  // callp Bill();
  dsply 'callp Bill();';
end-proc;
""",
        },
    )
    assert not _edges(graph, cs.RelationshipType.CALLS)
    assert not _edges(graph, cs.RelationshipType.IMPORTS)
    nodes = _nodes(graph, cs.NodeLabel.FUNCTION)
    assert not any("fake" in qn.lower() for qn in nodes)
    assert nodes["demo.do_pli.Example.Worker"] == (8, 8)


def test_unresolved_alias_does_not_call_a_different_external(tmp_path: Path) -> None:
    graph = _graph(
        tmp_path,
        {
            "a.f90": """module items
contains
  subroutine found()
  end subroutine
end module
""",
            "app.f90": """program example
  use items, only: run => absent
  call run()
end program
""",
            "unrelated.f90": "subroutine run()\nend subroutine\n",
        },
    )
    assert _edges(graph, cs.RelationshipType.IMPORTS) == {
        ("demo.app_f90", "demo.a_f90")
    }
    assert not _edges(graph, cs.RelationshipType.CALLS)


def test_copy_targets_prefer_siblings_and_do_not_guess_a_duplicate(
    tmp_path: Path,
) -> None:
    graph = _graph(
        tmp_path,
        {
            "src/pay.cbl": _FILES["pay/pay.cbl"],
            "src/Card.CPY": _FILES["pay/card.cpy"],
            "other/CARD.cpy": _FILES["pay/card.cpy"],
            "unrelated.cbl": _FILES["pay/pay.cbl"],
            "us/calc.cob": _FILES["pay/calc.cob"],
            "uk/calc.cob": _FILES["pay/calc.cob"],
        },
    )
    assert _edges(graph, cs.RelationshipType.IMPORTS) == {
        ("demo.src.pay_cbl", "demo.src.Card_CPY"),
        ("demo.unrelated_cbl", "CARD"),
    }
    assert all(
        t.endswith(".RUN-PAY") for _, t in _edges(graph, cs.RelationshipType.CALLS)
    )


@pytest.mark.parametrize("reingest", [False, True], ids=["sync", "reingest"])
def test_edits_to_providers_relink_unchanged_files(
    tmp_path: Path, reingest: bool
) -> None:
    from codebase_rag.tests.test_handoff import _embedded_graph
    from codebase_rag.tests.test_incremental_js_module_exports import (
        _lines,
        _updater,
        _write,
    )

    root = tmp_path / "repo"
    _write(root, _FILES)
    edits = {
        "pay/duplicate.cbl": _FILES["pay/calc.cob"],
        "calc/scale.F90": _FILES["calc/scale.F90"].replace("convert", "changed"),
    }
    with _embedded_graph(tmp_path / "db.sqlite") as graph:
        _updater(root, graph, None).run(force=True)
        _write(root, edits)
        (root / "pay/card.cpy").unlink()
        updater = _updater(root, graph, None)
        if reingest:
            updater.reingest([*edits, "pay/card.cpy"])
        else:
            updater.run()
        actual = _lines(graph, root)
    with _embedded_graph(tmp_path / "clean.sqlite") as graph:
        _updater(root, graph, tmp_path / "clean").run(force=True)
        expected = _lines(graph, root)
    assert actual == expected
    calls = [row for row in actual if row.startswith("E\tCALLS\t")]
    assert any("Reorder" in row for row in calls)
    assert not any("CALCTAX" in row or "convert" in row for row in calls)


def test_pli_library_members_need_a_declaration_before_claiming_inc(
    tmp_path: Path,
) -> None:
    graph = _graph(
        tmp_path,
        {
            "src/invoice.pl1": "Invoice: proc;\n %INCLUDE LIB (Rates);\nend Invoice;\n",
            "lib/RATES.inc": "  DCL 1 Rates,\n        2 Amount FIXED DEC(9);\n",
            "src/other.inc": "typedef unsigned long counter;\n",
        },
    )
    assert _edges(graph, cs.RelationshipType.IMPORTS) == {
        ("demo.src.invoice_pl1", "demo.lib.RATES_inc")
    }
    assert _nodes(graph, cs.NodeLabel.CLASS) == {"demo.lib.RATES_inc.Rates": (1, 2)}
    assert not any(
        c.args[0] == cs.NodeLabel.MODULE
        and c.args[1].get(cs.KEY_PATH) == "src/other.inc"
        for c in graph.ensure_node_batch.call_args_list
    )


def test_continued_rpg_procedure_and_non_utf8_fortran_comment(tmp_path: Path) -> None:
    (tmp_path / "amount.f90").write_bytes(
        b"! price \xc3\nprogram amount\nend program amount\n"
    )
    graph = _graph(
        tmp_path,
        {
            "rate.RPGLE": """     PGetReferencePrice...
     P                 B                     export
     P                 E
"""
        },
    )
    assert _nodes(graph, cs.NodeLabel.FUNCTION) == {
        "demo.rate_RPGLE.GetReferencePrice": (1, 3),
        "demo.amount_f90.amount": (2, 3),
    }


def test_a_pli_scalar_include_is_a_module_without_record_nodes(tmp_path: Path) -> None:
    graph = _graph(
        tmp_path,
        {
            "job.pli": "Job: proc; %include TOTALS; end Job;",
            "totals.inc": "DCL ITEMS BIN FIXED(15) INIT(0);\n",
            "other.inc": "/* DCL ITEMS BIN FIXED; */\nint items;\n",
        },
    )
    assert _edges(graph, cs.RelationshipType.IMPORTS) == {
        ("demo.job_pli", "demo.totals_inc")
    }
    assert not _nodes(graph, cs.NodeLabel.CLASS)


def test_fortran_installation_is_independent_of_other_structural_readers(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from codebase_rag.parsers.legacy import fortran

    monkeypatch.setattr(fortran, "language", lambda: None)
    installed = {entry.name for entry in ast_grep_languages() if entry.installed}
    assert "Fortran" not in installed
    assert {"COBOL", "PL/I", "RPG", "Perl"} <= installed
    graph = _graph(
        tmp_path,
        {"calc.f90": _FILES["calc/main.f90"], "card.cpy": _FILES["pay/card.cpy"]},
    )
    assert _nodes(graph, cs.NodeLabel.CLASS) == {"demo.card_cpy.CARD-REC": (1, 2)}
    assert not _nodes(graph, cs.NodeLabel.FUNCTION)


def test_pli_handler_does_not_end_procedure(tmp_path: Path) -> None:
    sink = _graph(
        tmp_path,
        {
            "main.pli": """Main: procedure;
  on error begin;
    put skip list('error');
  end;
  call Other;
end Main;
Other: procedure;
end Other;
"""
        },
    )
    assert _nodes(sink, cs.NodeLabel.FUNCTION)["demo.main_pli.Main"] == (1, 6)
    assert ("demo.main_pli.Main", "demo.main_pli.Other") in _edges(
        sink, cs.RelationshipType.CALLS
    )


def test_nested_program_and_cross_section_perform(tmp_path: Path) -> None:
    sink = _graph(
        tmp_path,
        {
            "pay.cbl": """       >>SOURCE FORMAT FREE
identification division.
program-id. PAY.
procedure division.
FIRST-PART section.
START-PAY.
    perform CLOSE-PAY.
LAST-PART section.
CLOSE-PAY.
    goback.
identification division.
program-id. NESTED.
procedure division.
    goback.
end program NESTED.
end program PAY.
"""
        },
    )
    root = "demo.pay_cbl.PAY"
    functions = _nodes(sink, cs.NodeLabel.FUNCTION)
    assert functions[root] == (3, 16)
    assert functions[root + ".NESTED"] == (12, 15)
    assert (root + ".FIRST-PART.START-PAY", root + ".LAST-PART.CLOSE-PAY") in _edges(
        sink, cs.RelationshipType.CALLS
    )


def test_fortran_procedure_arguments_are_indirect(tmp_path: Path) -> None:
    sink = _graph(
        tmp_path,
        {
            "work.f90": """subroutine apply(cb)
    external cb
    call cb()
end subroutine apply
subroutine cb()
end subroutine cb
"""
        },
    )
    assert "demo.work_f90.apply" in _nodes(sink, cs.NodeLabel.FUNCTION)
    assert not _edges(sink, cs.RelationshipType.CALLS)


def test_calls_share_their_enclosing_scope() -> None:
    unit = pli.read(
        "Outer: proc; Inner: proc; call A; call B; end Inner; end Outer;",
        require_declaration=False,
    )
    assert unit is not None
    project = Project()
    project.register(PLI, "main.pli", "demo.main_pli", unit)
    first, second = project.calls
    assert first.scope is second.scope
    assert [target.qn for target in first.scope.owners()] == [
        "demo.main_pli.Outer.Inner",
        "demo.main_pli.Outer",
        "demo.main_pli",
    ]


def test_no_perform_edge_to_ambiguous_paragraph(tmp_path: Path) -> None:
    sink = _graph(
        tmp_path,
        {
            "pay.cbl": """       >>SOURCE FORMAT FREE
identification division.
program-id. PAY.
procedure division.
FIRST-PART section.
START-PAY.
    perform CLOSE-PAY.
NEXT-PART section.
CLOSE-PAY.
    goback.
LAST-PART section.
CLOSE-PAY.
    goback.
end program PAY.
"""
        },
    )
    assert "demo.pay_cbl.PAY.FIRST-PART.START-PAY" in _nodes(
        sink, cs.NodeLabel.FUNCTION
    )
    assert not _edges(sink, cs.RelationshipType.CALLS)
