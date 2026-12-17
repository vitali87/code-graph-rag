"""Go composite literals are struct constructions and must emit INSTANTIATES.

`&Error{...}` and `Error{...}` are how a Go program constructs a struct. There
is no constructor call, so the call pass never saw a construction, and no Go
program produced an `INSTANTIATES` edge in any syntactic position (issue
#1642): on gin-gonic/gin every one of the 82 such edges came from the #1641
method-name collision rather than from a literal. The composite literal is the
construction site, and this pins the five forms the issue enumerates plus the
control that a method call is not one.
"""

from __future__ import annotations

from pathlib import Path

import pytest

from codebase_rag import constants as cs
from codebase_rag.graph_updater import GraphUpdater
from codebase_rag.parser_loader import load_parsers
from evals.cgr_graph import _StatefulIngestor

TYPES_GO = "package m\n\ntype Error struct {\n\tMsg string\n}\n\ntype Box[T any] struct {\n\tV T\n}\n"
SVC_GO = (
    "package m\n\n"
    'import "errors"\n\n'
    'func retPtr() *Error    { return &Error{Msg: "a"} }\n'
    'func retVal() Error     { return Error{Msg: "b"} }\n'
    'func assignPtr() *Error { e := &Error{Msg: "c"}; return e }\n'
    'func assignVal() Error  { e := Error{Msg: "d"}; return e }\n'
    'func reassign() *Error  { var e *Error; e = &Error{Msg: "e"}; return e }\n'
    "func generic() Box[int] { return Box[int]{V: 1} }\n"
    'func container() []Error { return []Error{{Msg: "f"}} }\n\n'
    'var moduleError = &Error{Msg: "module scope"}\n\n'
    "func callsMethod() string {\n"
    '\terr := errors.New("x")\n'
    "\treturn err.Error()\n"
    "}\n"
)
OTHER_GO = 'package other\n\nimport "proj/m"\n\nfunc build() *m.Error { return &m.Error{Msg: "g"} }\n'


def _index(root: Path) -> _StatefulIngestor:
    parsers, queries = load_parsers()
    if cs.SupportedLanguage.GO not in parsers:
        pytest.skip("go parser not available")
    store = _StatefulIngestor()
    GraphUpdater(
        ingestor=store,
        repo_path=root,
        parsers=parsers,
        queries=queries,
        project_name="proj",
    ).run()
    store.flush_all()
    return store


def _instantiates(store: _StatefulIngestor) -> dict[str, set[str]]:
    out: dict[str, set[str]] = {}
    for _sl, src, rel, _tl, dst in store.edges:
        if rel == cs.RelationshipType.INSTANTIATES.value:
            out.setdefault(str(src).rsplit(".", 1)[-1], set()).add(str(dst))
    return out


def test_every_struct_construction_form_emits_instantiates(tmp_path: Path) -> None:
    # All struct construction forms, qualified import construction, and
    # package/language scoping isolation.
    root = tmp_path / "forms" / "proj"
    for pkg in ("a", "m", "other"):
        (root / pkg).mkdir(parents=True)
    (root / "go.mod").write_text("module proj\n\ngo 1.22\n", encoding="utf-8")
    (root / "a" / "types.go").write_text(
        "package a\n\ntype Error struct {\n\tMsg string\n}\n", encoding="utf-8"
    )
    (root / "m" / "types.go").write_text(TYPES_GO, encoding="utf-8")
    (root / "m" / "svc.go").write_text(SVC_GO, encoding="utf-8")
    (root / "other" / "build.go").write_text(OTHER_GO, encoding="utf-8")
    (root / "config.py").write_text("class Config:\n    pass\n", encoding="utf-8")
    (root / "m" / "cfg.go").write_text(
        "package m\n\ntype Config struct{}\n\nfunc cfg() Config { return Config{} }\n",
        encoding="utf-8",
    )
    store = _index(root)

    by_caller = _instantiates(store)
    error_qn = "proj.m.types.Error"
    for caller in ("retPtr", "retVal", "assignPtr", "assignVal", "reassign", "build"):
        assert by_caller.get(caller) == {error_qn}, (caller, by_caller.get(caller))
    assert by_caller.get("generic") == {"proj.m.types.Box"}, by_caller.get("generic")
    assert "callsMethod" not in by_caller, by_caller.get("callsMethod")
    assert "container" not in by_caller, by_caller.get("container")
    assert by_caller.get("svc") == {error_qn}, by_caller.get("svc")
    assert by_caller.get("cfg") == {"proj.m.cfg.Config"}, by_caller.get("cfg")
    assert not any(
        "proj.a." in dst or dst == "proj.config.Config"
        for targets in by_caller.values()
        for dst in targets
    ), by_caller


def test_a_dot_imported_struct_and_a_shadowing_local_type_resolve(
    tmp_path: Path,
) -> None:
    # Dot-imported struct, cross-file & same-file local shadowing, declaration-to-
    # block-end visibility, same-line column ordering, and switch case scoping.
    cross = tmp_path / "cross" / "proj"
    (cross / "m").mkdir(parents=True)
    (cross / "dot").mkdir()
    (cross / "go.mod").write_text("module proj\n\ngo 1.22\n", encoding="utf-8")
    (cross / "m" / "types.go").write_text(TYPES_GO, encoding="utf-8")
    (cross / "dot" / "use.go").write_text(
        'package dot\n\nimport . "proj/m"\n\n'
        'func viaDot() *Error { return &Error{Msg: "d"} }\n',
        encoding="utf-8",
    )
    (cross / "m" / "shadow.go").write_text(
        "package m\n\ntype Local struct{}\n\nfunc pkgLevel() Local { return Local{} }\n",
        encoding="utf-8",
    )
    (cross / "m" / "inner.go").write_text(
        "package m\n\nfunc withLocal() any {\n\ttype Local struct{ V int }\n"
        "\treturn Local{V: 1}\n}\n",
        encoding="utf-8",
    )
    cross_by = _instantiates(_index(cross))
    assert cross_by.get("viaDot") == {"proj.m.types.Error"}, cross_by
    assert cross_by.get("pkgLevel") == {"proj.m.shadow.Local"}, cross_by
    targets = cross_by.get("withLocal")
    assert targets is not None
    assert len(targets) == 1
    assert next(iter(targets)).startswith("proj.m.inner."), targets

    # Same-file shadowing + block/column/case-clause visibility.
    scoped = tmp_path / "scoped" / "proj"
    (scoped / "m").mkdir(parents=True)
    (scoped / "go.mod").write_text("module proj\n\ngo 1.22\n", encoding="utf-8")
    (scoped / "m" / "one.go").write_text(
        "package m\n\n"
        "type Local struct{}\n\n"
        "func pkgLevel() Local { return Local{} }\n\n"
        "func withLocal() any {\n"
        "\ttype Local struct{ V int }\n"
        "\treturn Local{V: 1}\n"
        "}\n\n"
        "func before() Local {\n"
        "\tx := Local{}\n"
        "\ttype Local struct{ V int }\n"
        "\t_ = Local{V: 1}\n"
        "\treturn x\n"
        "}\n\n"
        "func nested() Local {\n"
        "\t{\n"
        "\t\ttype Local struct{ V int }\n"
        "\t\t_ = Local{V: 1}\n"
        "\t}\n"
        "\treturn Local{}\n"
        "}\n\n"
        "func sameLine() any { x := Local{}; type Local struct{ V int }; "
        "y := Local{V: 1}; return []any{x, y} }\n\n"
        "func inSwitch(n int) any {\n"
        "\tswitch n {\n"
        "\tcase 0:\n"
        "\t\ttype Local struct{ V int }\n"
        "\t\treturn Local{V: 1}\n"
        "\tdefault:\n"
        "\t\treturn Local{}\n"
        "\t}\n"
        "}\n",
        encoding="utf-8",
    )
    scoped_by = _instantiates(_index(scoped))
    pkg_qn = "proj.m.one.Local"
    assert scoped_by.get("pkgLevel") == {pkg_qn}, scoped_by
    assert scoped_by.get("withLocal") == {f"{pkg_qn}{cs.DUP_QN_MARKER}8"}, scoped_by
    assert scoped_by.get("before") == {pkg_qn, f"{pkg_qn}{cs.DUP_QN_MARKER}14"}, (
        scoped_by
    )
    assert scoped_by.get("nested") == {pkg_qn, f"{pkg_qn}{cs.DUP_QN_MARKER}21"}, (
        scoped_by
    )
    assert scoped_by.get("sameLine") == {pkg_qn, f"{pkg_qn}{cs.DUP_QN_MARKER}27"}, (
        scoped_by
    )
    assert scoped_by.get("inSwitch") == {pkg_qn, f"{pkg_qn}{cs.DUP_QN_MARKER}32"}, (
        scoped_by
    )


def test_a_test_packages_type_is_invisible_to_production_code(tmp_path: Path) -> None:
    root = tmp_path / "proj"
    (root / "m").mkdir(parents=True)
    (root / "go.mod").write_text("module proj\n\ngo 1.22\n", encoding="utf-8")
    (root / "m" / "types.go").write_text(TYPES_GO, encoding="utf-8")
    (root / "m" / "svc.go").write_text(
        'package m\n\nfunc build() Error { return Error{Msg: "a"} }\n',
        encoding="utf-8",
    )
    (root / "m" / "m_test.go").write_text(
        "package m_test\n\ntype Error struct{ Other int }\n\n"
        "func external() Error { return Error{Other: 1} }\n",
        encoding="utf-8",
    )
    (root / "m" / "internal_test.go").write_text(
        'package m\n\nfunc internal() Error { return Error{Msg: "t"} }\n',
        encoding="utf-8",
    )
    store = _index(root)

    by_caller = _instantiates(store)
    assert by_caller.get("build") == {"proj.m.types.Error"}, by_caller
    assert by_caller.get("external") == {"proj.m.m_test.Error"}, by_caller
    assert by_caller.get("internal") == {"proj.m.types.Error"}, by_caller
