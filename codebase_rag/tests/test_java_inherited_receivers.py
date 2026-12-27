"""Inherited Java methods use the declared receiver type across source roots."""

from unittest.mock import MagicMock

import pytest

from codebase_rag import constants as cs
from codebase_rag.tests.conftest import create_and_run_updater, get_relationships

_MAIN = "src/main/java/com/acme"
_MODEL = f"{_MAIN}/model"
_APP = f"{_MAIN}/app"
_FILES = {
    f"{_MODEL}/Base.java": """package com.acme.model;
public class Base { public int size() { return 1; } }
""",
    f"{_MODEL}/Mid.java": """package com.acme.model;
public class Mid extends Base { public int width() { return 3; } }
""",
    f"{_MODEL}/Box.java": """package com.acme.model;
public class Box extends Mid { public int own() { return 2; } }
""",
    f"{_MAIN}/aaa/Box.java": """package com.acme.aaa;
public class Box { public int size() { return 42; } public int own() { return 41; } }
""",
    f"{_MODEL}/Same.java": """package com.acme.model;
public class Same {
    int viaPackage(Box b) { return b.size() + b.width() + b.own(); }
}
""",
    f"{_APP}/Single.java": """package com.acme.app;
import com.acme.model.Box;
public class Single {
    int viaImport(Box b) { return b.size() + b.width() + b.own(); }
}
""",
    f"{_APP}/Star.java": """package com.acme.app;
import com.acme.model.*;
public class Star {
    int viaStar(Box b) { return b.size() + b.width() + b.own(); }
}
""",
    f"{_APP}/Fq.java": """package com.acme.app;
public class Fq {
    int viaFq(com.acme.model.Box b) { return b.size() + b.width() + b.own(); }
}
""",
    "src/test/java/com/acme/model/Cross.java": """package com.acme.model;
public class Cross {
    int viaRoots(Box b) { return b.size() + b.width() + b.own(); }
}
""",
}


@pytest.fixture(scope="module")
def calls(tmp_path_factory: pytest.TempPathFactory) -> dict[str, dict[str, str]]:
    root = tmp_path_factory.mktemp("java") / "inheritance"
    for name, source in _FILES.items():
        path = root / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(source, encoding="utf-8")
    mock = MagicMock()
    create_and_run_updater(root, mock, skip_if_missing="java")
    targets: dict[str, dict[str, str]] = {}
    for call in get_relationships(mock, cs.RelationshipType.CALLS):
        caller = str(call.args[0][2]).split("(", 1)[0].rsplit(".", 1)[-1]
        resolution = (call.kwargs.get("properties") or {}).get(cs.KEY_RESOLUTION)
        targets.setdefault(caller, {})[str(call.args[2][2])] = str(resolution)
    return targets


@pytest.mark.parametrize(
    "caller", ["viaImport", "viaPackage", "viaRoots", "viaStar", "viaFq"]
)
def test_inherited_receiver(calls: dict[str, dict[str, str]], caller: str) -> None:
    model = "inheritance.src.main.java.com.acme.model"
    assert calls.get(caller) == {
        f"{model}.Base.Base.size()": cs.EdgeResolution.EXACT,
        f"{model}.Mid.Mid.width()": cs.EdgeResolution.EXACT,
        f"{model}.Box.Box.own()": cs.EdgeResolution.EXACT,
    }
