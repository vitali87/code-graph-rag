"""Unqualified type lookup is limited to C# declarations (#3045)."""

from pathlib import Path
from unittest.mock import MagicMock

import pytest

from codebase_rag import constants as cs
from codebase_rag.parser_loader import load_parsers
from codebase_rag.tests.conftest import create_and_run_updater, get_relationships

_INVOICE = """namespace Api.Models {
    public class Invoice {
        public static Invoice Create(int id) { return new Invoice(); }
        public decimal Total() { return 1m; }
    }
}
"""
_BILLING = """using Api.Models;

namespace Api.Services {
    public class Billing {
        public decimal Charge(int id) {
            var inv = Invoice.Create(id);
            return inv.Total() + Invoice.Create(id).Total();
        }
    }
}
"""
_WEB = """export class Invoice {
    static Create(id: number): Invoice { return new Invoice(); }
    Total(): number { return 0; }
}
"""


def _calls(
    root: Path, store: MagicMock, files: dict[str, str]
) -> set[tuple[int, int, str, str]]:
    if "web.ts" in files and "typescript" not in load_parsers()[0]:
        pytest.skip("typescript parser not available")
    project = root / "p"
    project.mkdir()
    for name, source in files.items():
        (project / name).write_text(source, encoding="utf-8")
    create_and_run_updater(project, store, skip_if_missing=cs.SupportedLanguage.CSHARP)
    return {
        (
            call.kwargs["properties"][cs.KEY_LINE],
            call.kwargs["properties"][cs.KEY_COL],
            call.args[2][2],
            call.kwargs["properties"][cs.KEY_RESOLUTION],
        )
        for call in get_relationships(store, cs.RelationshipType.CALLS)
        if ".Billing.Charge(" in call.args[0][2]
    }


@pytest.mark.parametrize(
    "extra",
    [
        {},
        {"web.ts": _WEB},
        {"Dto.cs": _INVOICE.replace("Models", "Dto")},
        {"web.ts": _WEB, "Dto.cs": _INVOICE.replace("Models", "Dto")},
    ],
)
def test_imported_invoice_wins_in_every_layout(
    tmp_path: Path, mock_ingestor: MagicMock, extra: dict[str, str]
) -> None:
    calls = _calls(
        tmp_path,
        mock_ingestor,
        {"Invoice.cs": _INVOICE, "Billing.cs": _BILLING, **extra},
    )
    owner = "p.Invoice.Api.Models.Invoice"
    assert calls == {
        (6, 30, f"{owner}.Create(int)", "exact"),
        (7, 23, f"{owner}.Total", "exact"),
        (7, 41, f"{owner}.Create(int)", "exact"),
        (7, 52, f"{owner}.Total", "exact"),
    }


def test_external_type_never_borrows_a_typescript_class(
    tmp_path: Path, mock_ingestor: MagicMock
) -> None:
    assert not _calls(tmp_path, mock_ingestor, {"Billing.cs": _BILLING, "web.ts": _WEB})


def test_an_ambiguous_using_does_not_pick_a_namesake(
    tmp_path: Path, mock_ingestor: MagicMock
) -> None:
    files = {
        "Invoice.cs": _INVOICE,
        "Dto.cs": _INVOICE.replace("Models", "Dto"),
        "Billing.cs": "using Api.Dto;\n" + _BILLING,
        "web.ts": _WEB,
    }
    assert not _calls(tmp_path, mock_ingestor, files)


@pytest.mark.parametrize(
    ("using", "namespace"),
    [("global using Api.Models;", "Api.Services"), ("", "Api.Models")],
)
def test_global_using_and_enclosing_namespace_survive_foreign_namesakes(
    tmp_path: Path, mock_ingestor: MagicMock, using: str, namespace: str
) -> None:
    files = {
        "Global.cs": using,
        "Billing.cs": _BILLING.replace("using Api.Models;", "").replace(
            "Api.Services", namespace
        ),
        "Invoice.cs": _INVOICE,
        "Dto.cs": _INVOICE.replace("Models", "Dto"),
        "web.ts": _WEB,
    }
    calls = _calls(tmp_path, mock_ingestor, files)
    assert len(calls) == 4
    assert all(
        ".Api.Models.Invoice." in target and resolution == "exact"
        for _, _, target, resolution in calls
    )
