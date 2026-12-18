"""Method returns use the declaring module's type names (#3288)."""

from pathlib import Path
from unittest.mock import MagicMock

import pytest

from codebase_rag import constants as cs
from codebase_rag.tests.conftest import create_and_run_updater, get_relationships

_FILES = {
    "app/__init__.py": "",
    "app/a_legacy.py": """class Printer:
    def write(self) -> str:
        return 'legacy'
""",
    "app/printer.py": """class Printer:
    def write(self) -> str:
        return 'new'

class Builder:
    def build(self) -> Printer:
        return Printer()
""",
    "app/main.py": """from app.printer import Builder
from app.a_legacy import Printer

def run() -> str:
    p = Builder().build()
    return p.write()

def chained() -> str:
    return Builder().build().write()

def assigned(b: Builder) -> str:
    p = b.build()
    return p.write()

def direct(b: Builder) -> str:
    return b.build().write()

def local() -> str:
    b = Builder()
    p = b.build()
    return p.write()
""",
    "Cargo.toml": '[package]\nname = "app"\nversion = "0.1.0"\nedition = "2021"\n',
    "src/lib.rs": """pub mod a_legacy;
pub mod printer;
use printer::Builder;
use a_legacy::Printer;

pub fn via_local(b: Builder) -> u32 { let p = b.build(); p.write() }
pub fn via_chain(b: Builder) -> u32 { b.build().write() }
pub fn control(p: Printer) -> u32 { p.write() }
""",
    "src/a_legacy.rs": """pub struct Printer;
impl Printer { pub fn write(&self) -> u32 { 1 } }
""",
    "src/printer.rs": """pub struct Printer;
impl Printer { pub fn write(&self) -> u32 { 2 } }
pub struct Builder;
impl Builder { pub fn build(&self) -> Printer { Printer } }
""",
}


def _writers(
    root: Path, files: dict[str, str], language: str
) -> dict[str, dict[str, str]]:
    for name, text in files.items():
        path = root / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text, encoding="utf-8")
    mock = MagicMock()
    create_and_run_updater(root, mock, skip_if_missing=language)
    targets: dict[str, dict[str, str]] = {}
    for call in get_relationships(mock, cs.RelationshipType.CALLS):
        callee = str(call.args[2][2])
        if callee.endswith(".write"):
            caller = str(call.args[0][2]).rsplit(".", 1)[-1]
            targets.setdefault(caller, {})[callee] = str(
                call.kwargs["properties"][cs.KEY_RESOLUTION]
            )
    return targets


@pytest.mark.parametrize("imported", [False, True])
@pytest.mark.parametrize("cpp", [False, True])
def test_python_return_type_uses_defining_scope(
    tmp_path: Path, imported: bool, cpp: bool
) -> None:
    files = {name: text for name, text in _FILES.items() if name.endswith(".py")}
    if cpp:
        del files["app/a_legacy.py"]
        files["a_cpp/printer.h"] = "class Printer { public: void write() {} };\n"
        files["app/main.py"] = files["app/main.py"].replace(
            "from app.a_legacy import Printer\n", ""
        )
    if imported:
        declaration, builder = files["app/printer.py"].split("class Builder:")
        files["app/models.py"] = declaration
        files["app/printer.py"] = (
            "from .models import Printer\n\nclass Builder:" + builder
        )
    targets = _writers(tmp_path / "project", files, "python")
    owner = "models" if imported else "printer"
    for caller in ("run", "chained", "assigned", "direct", "local"):
        assert targets.get(caller) == {
            f"project.app.{owner}.Printer.write": cs.EdgeResolution.EXACT
        }


@pytest.mark.parametrize("imported", [False, True])
def test_rust_return_type_uses_defining_scope(tmp_path: Path, imported: bool) -> None:
    files = {name: text for name, text in _FILES.items() if not name.endswith(".py")}
    if imported:
        files["src/lib.rs"] += "pub mod models;\n"
        declaration, builder = files["src/printer.rs"].split("pub struct Builder;")
        files["src/models.rs"] = declaration
        files["src/printer.rs"] = (
            "use crate::models::Printer;\npub struct Builder;" + builder
        )
    targets = _writers(tmp_path / "project", files, "rust")
    owner = "models" if imported else "printer"
    assert targets.get("control") == {
        "project.src.a_legacy.Printer.write": cs.EdgeResolution.EXACT
    }
    for caller in ("via_local", "via_chain"):
        assert targets.get(caller) == {
            f"project.src.{owner}.Printer.write": cs.EdgeResolution.EXACT
        }
