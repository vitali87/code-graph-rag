"""Issue #2925: a PHP or Lua closure passed as a call argument is referenced.

An anonymous function handed straight to a call (`array_map(function ($x)
{...}, $xs)`, `usort($xs, fn ...)`, a route closure, Lua's `table.sort(t,
function ... end)`) gets a node but no incoming edge, so dead-code reported
every one; the identical JS/TS code gets a REFERENCES edge from the caller.
"""

from __future__ import annotations

from unittest.mock import MagicMock

import pytest

from codebase_rag import constants as cs
from codebase_rag import cypher_queries as cq
from codebase_rag.dead_code import collect_dead_code, default_dead_code_config
from codebase_rag.tests.test_rename_op import RecordedGraph, _index, _write
from codebase_rag.types_defs import PropertyParams, ResultRow

PHP = """\
<?php
namespace App;

function render(string $view): string { return $view; }

function double_all(array $xs): array {
    return array_map(function ($x) { return $x * 2; }, $xs);
}

function sort_desc(array $xs): array {
    usort($xs, fn ($a, $b) => $b <=> $a);
    return $xs;
}

function boot($router): void {
    $router->get('/', function () { return render('home'); });
}

function named_callback(array $xs): array {
    return array_map('strtoupper', $xs);
}

class Box {
    public function __construct(callable $hook) {}

    public function make(): void {
        new Box(function () { return 1; });
        new static(fn () => 2);
        new self(function () { return 3; });
    }
}
"""


LUA = """\
local M = {}

local function render(view)
  return view
end

local function view()
  return "page"
end

function M.sort_desc(t)
  table.sort(t, function(a, b) return a > b end)
  return t
end

function M.boot(router)
  router.get("/", function() return render("home") end)
end

local function by_length(a, b)
  return #a < #b
end

function M.sort_by_length(t)
  table.sort(t, by_length)
  return t
end

function M.sort_by_local(t)
  local cmp = function(a, b) return a < b end
  table.sort(t, cmp)
  return t
end

function M.read_before_local()
  render(view)
  local view = "later"
  return view
end

function M.shadow_local()
  local view = "home"
  return render(view)
end

function M.shadow_param(view)
  return render(view)
end

function M.shadow_loop(t)
  for _, view in ipairs(t) do render(view) end
end

function M.shadow_upvalue(t, view)
  table.sort(t, function(a, b) return render(view) < render(a) end)
end

function M.nearer_local_function(t, cmp)
  local function cmp(a, b) return a < b end
  table.sort(t, cmp)
end

function M.assigned_later(t)
  local cmp
  cmp = function(a, b) return a < b end
  table.sort(t, cmp)
end

function M.assigned_from_nil(t)
  local cmp = nil
  cmp = function(a, b) return a < b end
  table.sort(t, cmp)
end

function M.newer_function_local(t, cb)
  local cb = function(a, b) return a < b end
  table.sort(t, cb)
end

function M.shadow_repeat()
  repeat local view = "text" until render(view)
end

function M.shadow_reassigned_value()
M.function_then_value()
  local view = "home"
  view = "about"
  return render(view)
end

function M.function_then_value()
  local view = function() return "page" end
  view = "text"
  return render(view)
end

function M.past_a_nested_local(t)
  local cmp = function(a, b) return a < b end
  do
    local cmp
    cmp = "text"
  end
  table.sort(t, cmp)
end

function M.past_a_nested_parameter(t)
  local cmp = function(a, b) return a < b end
  local function keep(cmp) cmp = "text" return cmp end
  table.sort(t, cmp)
end

function M.value_assigned_in_a_nested_block()
  local view = function() return "page" end
  do
    view = "text"
  end
  return render(view)
end

function M.parenthesized_local(t)
  local cmp = ((function(a, b) return a < b end))
  table.sort(t, cmp)
end

function M.parenthesized_assignment(t)
  local cmp
  cmp = (function(a, b) return a < b end)
  table.sort(t, cmp)
end

-- Module-level calls root the module functions here, keeping the
-- export-roots gap (#2578) out of the dead-code assertion.
M.sort_desc({3, 1, 2})
M.boot(require("router"))
M.sort_by_length({"ccc", "a"})
M.sort_by_local({2, 1})
M.read_before_local()
M.shadow_local()
M.shadow_param("x")
M.shadow_loop({"x"})
M.shadow_upvalue({1}, "x")
M.nearer_local_function({2, 1}, 1)
M.assigned_later({2, 1})
M.assigned_from_nil({2, 1})
M.newer_function_local({2, 1}, 1)
M.shadow_repeat()
M.shadow_reassigned_value()
M.function_then_value()
M.past_a_nested_local({2, 1})
M.past_a_nested_parameter({2, 1})
M.value_assigned_in_a_nested_block()
M.parenthesized_local({2, 1})
M.parenthesized_assignment({2, 1})

return M
"""


@pytest.fixture(scope="module")
def graph(tmp_path_factory: pytest.TempPathFactory) -> RecordedGraph:
    root = tmp_path_factory.mktemp("cb") / "cb"
    _write(root, "src/routes.php", PHP)
    _write(root, "app.lua", LUA)
    return _index(root, MagicMock())


class _DeadCodeGraph:
    def __init__(self, graph: RecordedGraph) -> None:
        labels = {qn: props[cs.KEY_LABEL] for qn, props in graph.nodes.items()}
        self._nodes: list[ResultRow] = [
            {
                cs.KEY_LABEL: props[cs.KEY_LABEL],
                cs.KEY_QUALIFIED_NAME: qn,
                cs.KEY_NAME: props.get(cs.KEY_NAME),
                cs.KEY_PATH: props.get(cs.KEY_PATH),
                cs.KEY_START_LINE: props.get(cs.KEY_START_LINE),
                cs.KEY_END_LINE: props.get(cs.KEY_END_LINE),
                cs.KEY_DECORATORS: props.get(cs.KEY_DECORATORS, []),
                cs.KEY_IS_EXPORTED: props.get(cs.KEY_IS_EXPORTED, False),
                cs.KEY_OVERRIDES_EXTERNAL: props.get(cs.KEY_OVERRIDES_EXTERNAL, False),
            }
            for qn, props in graph.nodes.items()
            if props[cs.KEY_LABEL]
            in (cs.NodeLabel.FUNCTION.value, cs.NodeLabel.METHOD.value)
        ]
        self._rels: list[ResultRow] = [
            {
                cs.KEY_FROM_LABEL: labels.get(src),
                cs.KEY_FROM_QN: src,
                cs.KEY_REL_TYPE: rel,
                cs.KEY_TO_LABEL: labels.get(dst),
                cs.KEY_TO_QN: dst,
            }
            for src, rel, dst, _props in graph.edges
        ]

    def fetch_all(
        self, query: str, params: PropertyParams | None = None
    ) -> list[ResultRow]:
        return self._nodes if query == cq.CYPHER_DEAD_CODE_NODES else self._rels


def test_dead_code_reports_no_closure_argument(graph: RecordedGraph) -> None:
    config = default_dead_code_config(include_tests=True, include_classes=False)
    reported = [
        str(row[cs.KEY_QUALIFIED_NAME]).removeprefix(f"{graph.project}.")
        for row in collect_dead_code(_DeadCodeGraph(graph), graph.project, config)
    ]
    assert not [qn for qn in reported if ".anonymous_" in qn]


def test_a_php_string_callable_binds_nothing_first_party(graph: RecordedGraph) -> None:
    prefix = f"{graph.project}."
    targets = {
        dst
        for src, rel, dst, _props in graph.edges
        if src == f"{prefix}src.routes.named_callback"
        and rel in (cs.RelationshipType.REFERENCES, cs.RelationshipType.CALLS)
    }
    assert not {t for t in targets if t.startswith(prefix)}


def test_php_constructor_arguments_reference_their_closures(
    graph: RecordedGraph,
) -> None:
    maker = f"{graph.project}.src.routes.Box.make"
    callbacks = {
        dst
        for src, rel, dst, _ in graph.edges
        if src == maker
        and rel == cs.RelationshipType.REFERENCES
        and ".anonymous_" in dst
    }
    assert len(callbacks) == 3
    assert all(callback in graph.nodes for callback in callbacks)
