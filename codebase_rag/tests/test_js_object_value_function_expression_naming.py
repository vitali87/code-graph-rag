# An anonymous function expression used as an OBJECT VALUE (express's route-map
# `var pets = { list: function(...){}, delete: function(...){} }`) must NOT
# climb past the pair to the enclosing declarator and steal its name; that
# registers phantom `pets`/`pets@50` Function nodes nothing references (false
# dead). The pair-key naming path owns object values.
from __future__ import annotations

from pathlib import Path
from unittest.mock import MagicMock

from codebase_rag import constants as cs
from codebase_rag.tests.conftest import create_and_run_updater, get_nodes


def test_object_value_fn_expr_does_not_take_declarator_name(
    temp_repo: Path, mock_ingestor: MagicMock
) -> None:
    root = temp_repo / "exobj"
    root.mkdir(parents=True)
    (root / "index.js").write_text(
        "var pets = {\n"
        "  list: function(req, res){\n"
        "    return res\n"
        "  },\n"
        "  delete: function(req, res){\n"
        "    return req\n"
        "  }\n"
        "};\n"
        "exports.map = { get: pets.list, del: pets.delete }\n",
        encoding="utf-8",
    )
    updater = create_and_run_updater(root, mock_ingestor, skip_if_missing="typescript")
    registry = updater.factory.function_registry
    phantom = [
        qn
        for qn, label in registry.items()
        if qn.split(".")[-1].split("@")[0] == "pets" and str(label) == "Function"
    ]
    assert not phantom, phantom


def test_object_method_shorthand_registers_once_under_its_key(
    temp_repo: Path, mock_ingestor: MagicMock
) -> None:
    # A method written in an object literal (`{ list() {} }`) is the function
    # pass's: one Function under its key, marked an object member. The
    # object-literal pass reads only a pair's function value; reading the
    # method too would register it again under a name repeating its key
    # (`index.list.list`).
    root = temp_repo / "exshort"
    root.mkdir(parents=True)
    (root / "index.js").write_text(
        "const api = {\n"
        "  list() { return 1 },\n"
        "  remove(id) { return id },\n"
        "};\n"
        "function make() {\n"
        "  return { build() { return 2 } };\n"
        "}\n"
        "class Shop {\n"
        "  open() { return { serve() { return 3 } }; }\n"
        "}\n",
        encoding="utf-8",
    )
    create_and_run_updater(root, mock_ingestor, skip_if_missing="javascript")
    methods = {
        str(call.args[1][cs.KEY_QUALIFIED_NAME]): call.args[1]
        for call in get_nodes(mock_ingestor, cs.NodeLabel.FUNCTION)
        if call.args[1][cs.KEY_NAME] in {"list", "remove", "build", "serve"}
    }

    assert sorted(methods) == [
        "exshort.index.Shop.open.serve",
        "exshort.index.list",
        "exshort.index.make.build",
        "exshort.index.remove",
    ]
    assert all(props.get(cs.KEY_IS_OBJECT_MEMBER) for props in methods.values())
