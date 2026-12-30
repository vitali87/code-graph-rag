# L2 module-call attribution: does cgr attribute the right calls to the module?
# The L3 trace records the innermost function frame as caller and drops
# <module> frames, so it is blind to module-level attribution. This eval fills
# that gap with an AST oracle modelling import-time execution. Both sides are
# compared as (module_file, callee_simple_name) name-edges, restricted to
# first-party callees and excluding dunders, since cgr only emits first-party
# CALLS.
import ast
from pathlib import Path
from typing import Annotated

import typer
from loguru import logger

from codebase_rag import constants as cs

from . import constants as ec
from . import logs as ls
from .ast_oracle import _iter_py_files
from .cgr_graph import _capture
from .preview import Preview, use_preview
from .score import _diff_bucket, _fmt_name_edge, _prf
from .structure_report import render, write_outputs
from .types_defs import LocationStats, NameEdge, NodeKey, ScoreResult

_CALLS = cs.RelationshipType.CALLS.value
_INSTANTIATES = cs.RelationshipType.INSTANTIATES.value
_EMPTY_LOCATION = LocationStats(0, 0, 0, 0.0, 0)


def _is_dunder(name: str) -> bool:
    return name.startswith("__") and name.endswith("__")


def _callee_name(func: ast.expr) -> str | None:
    if isinstance(func, ast.Name):
        return func.id
    if isinstance(func, ast.Attribute):
        return func.attr
    return None


def _has_future_annotations(tree: ast.Module) -> bool:
    for node in tree.body:
        if isinstance(node, ast.ImportFrom) and node.module == "__future__":
            if any(alias.name == "annotations" for alias in node.names):
                return True
    return False


class _ModuleCallVisitor(ast.NodeVisitor):
    # Collect callee names of calls that execute at module-load time.
    # Decorators, argument defaults, and (unless postponed) annotations run in
    # the enclosing scope, so visit them at the current depth; only the body is
    # function scope. Class bodies execute at definition time and stay at the
    # enclosing depth. Lambda bodies and generator expressions are deferred (run
    # when called/consumed), so their calls enter a nested (function) scope.
    def __init__(self, count_annotations: bool) -> None:
        self.names: set[str] = set()
        self._func_depth = 0
        self._count_annotations = count_annotations

    def visit_Call(self, node: ast.Call) -> None:
        if self._func_depth == 0 and (name := _callee_name(node.func)):
            self.names.add(name)
        self.generic_visit(node)

    def _visit_function(self, node: ast.FunctionDef | ast.AsyncFunctionDef) -> None:
        for decorator in node.decorator_list:
            if self._func_depth == 0:
                # a bare decorator `@task` is a Name (not a Call), so record
                # its callee name explicitly; applying it runs at module load.
                target = (
                    decorator.func if isinstance(decorator, ast.Call) else decorator
                )
                if name := _callee_name(target):
                    self.names.add(name)
            self.visit(decorator)
        if self._count_annotations:
            args = node.args
            for arg in (
                *args.posonlyargs,
                *args.args,
                *args.kwonlyargs,
                args.vararg,
                args.kwarg,
            ):
                if arg is not None and arg.annotation is not None:
                    self.visit(arg.annotation)
            if node.returns is not None:
                self.visit(node.returns)
        for default in (*node.args.defaults, *node.args.kw_defaults):
            if default is not None:
                self.visit(default)
        self._func_depth += 1
        for stmt in node.body:
            self.visit(stmt)
        self._func_depth -= 1

    def visit_FunctionDef(self, node: ast.FunctionDef) -> None:
        self._visit_function(node)

    def visit_AsyncFunctionDef(self, node: ast.AsyncFunctionDef) -> None:
        self._visit_function(node)

    def visit_ClassDef(self, node: ast.ClassDef) -> None:
        # a class decorator runs at definition (module-load) time too; the
        # class body stays at the current depth (eager at import).
        if self._func_depth == 0:
            for decorator in node.decorator_list:
                target = (
                    decorator.func if isinstance(decorator, ast.Call) else decorator
                )
                if name := _callee_name(target):
                    self.names.add(name)
        self.generic_visit(node)

    def visit_Lambda(self, node: ast.Lambda) -> None:
        for default in (*node.args.defaults, *node.args.kw_defaults):
            if default is not None:
                self.visit(default)
        self._func_depth += 1
        self.visit(node.body)
        self._func_depth -= 1

    def visit_GeneratorExp(self, node: ast.GeneratorExp) -> None:
        # the outermost iterable is evaluated eagerly when the generator is
        # created; the element, conditions, and further iterables are lazy (run
        # during consumption).
        if node.generators:
            self.visit(node.generators[0].iter)
        self._func_depth += 1
        self.visit(node.elt)
        for index, comprehension in enumerate(node.generators):
            if index > 0:
                self.visit(comprehension.iter)
            for condition in comprehension.ifs:
                self.visit(condition)
        self._func_depth -= 1


def _first_party_names(trees: list[ast.Module]) -> set[str]:
    names: set[str] = set()
    for tree in trees:
        for node in ast.walk(tree):
            if isinstance(node, ast.FunctionDef | ast.AsyncFunctionDef | ast.ClassDef):
                names.add(node.name)
    return names


def oracle_module_calls(target: Path, project_name: str) -> set[NameEdge]:
    parsed: list[tuple[str, ast.Module]] = []
    for path in _iter_py_files(target):
        rel = path.relative_to(target).as_posix()
        try:
            parsed.append((rel, ast.parse(path.read_text(encoding=cs.ENCODING_UTF8))))
        except (SyntaxError, UnicodeDecodeError, ValueError):
            continue
    first_party = _first_party_names([tree for _rel, tree in parsed])

    edges: set[NameEdge] = set()
    for rel, tree in parsed:
        visitor = _ModuleCallVisitor(
            count_annotations=not _has_future_annotations(tree)
        )
        visitor.visit(tree)
        module_key = NodeKey(cs.NodeLabel.MODULE.value, rel, ec.MODULE_START_LINE)
        for name in visitor.names:
            if name in first_party and not _is_dunder(name):
                edges.add(NameEdge(_CALLS, module_key, name))
    return edges


def cgr_module_calls(target: Path, project_name: str) -> set[NameEdge]:
    ingestor = _capture(target, project_name)
    module_label = cs.NodeLabel.MODULE.value
    module_paths: dict[str, str] = {
        str(uid): str(props[cs.KEY_PATH])
        for (label, uid), props in ingestor.nodes.items()
        if label == module_label
        and props.get(cs.KEY_PATH)
        and str(props[cs.KEY_PATH]).endswith(ec.PY_SUFFIX)
    }

    method_label = cs.NodeLabel.METHOD.value
    edges: set[NameEdge] = set()
    for from_label, from_val, rel_type, to_label, to_val in ingestor.rels:
        # A module-scope construction `X()` is an INSTANTIATES edge to the class
        # node (callee is the class name); a function/method call is a CALLS
        # edge. The oracle records both as a bare callee name, so credit both.
        if rel_type not in (_CALLS, _INSTANTIATES) or from_label != module_label:
            continue
        path = module_paths.get(str(from_val))
        if path is None:
            continue
        segments = str(to_val).split(ec.SEP)
        name = segments[-1]
        # A constructor call `X()` on a class WITH __init__ resolves to the
        # `X.__init__` METHOD via CALLS; the oracle sees the class name `X`, so
        # credit it to the class. A bare first-party FUNCTION named `__init__`
        # is left as a dunder (filtered below), not remapped to its segment.
        if name == ec.INIT_STEM and to_label == method_label and len(segments) >= 2:
            name = segments[-2]
        if _is_dunder(name):
            continue
        module_key = NodeKey(module_label, path, ec.MODULE_START_LINE)
        edges.add(NameEdge(_CALLS, module_key, name))
    return edges


def score_module_calls(cgr: set[NameEdge], oracle: set[NameEdge]) -> ScoreResult:
    row = _prf(ec.Category.EDGE.value, ec.MODULE_CALLS_LABEL, cgr, oracle)
    return ScoreResult(
        rows=[] if row is None else [row],
        location=_EMPTY_LOCATION,
        diff={
            ec.MODULE_CALLS_DIFF_PREFIX + ec.MODULE_CALLS_LABEL: _diff_bucket(
                cgr, oracle, _fmt_name_edge
            )
        },
    )


def evaluate(target: Path, project: str) -> ScoreResult:
    logger.info(ls.MODULE_CALLS_CGR.format(target=target))
    cgr = cgr_module_calls(target, project)
    logger.info(ls.MODULE_CALLS_ORACLE.format(target=target))
    return score_module_calls(cgr, oracle_module_calls(target, project))


def main(
    target: Annotated[
        Path, typer.Option(help="cgr source to evaluate module-call attribution for.")
    ] = Path(ec.DEFAULT_TARGET),
    project_name: Annotated[str, typer.Option(help="cgr project name.")] = "",
    out_dir: Annotated[
        Path, typer.Option(help="Directory for module_calls_scores.csv and diff json.")
    ] = Path(ec.DEFAULT_OUT_DIR),
    preview: Preview = "",
) -> None:
    use_preview(preview)
    target = target.resolve()
    result = evaluate(target, project_name or target.name)
    write_outputs(
        result, out_dir, ec.MODULE_CALLS_SCORES_FILENAME, ec.MODULE_CALLS_DIFF_FILENAME
    )
    render(result, ec.MODULE_CALLS_TITLE)


if __name__ == "__main__":
    typer.run(main)
