from pathlib import Path

from codebase_rag.parsers.call_resolver import _split_receiver_chain
from evals.cgr_graph import _capture


def test_split_receiver_chain_ignores_dots_inside_arguments() -> None:
    # `.` inside call args / index / generic must not split the receiver chain.
    assert _split_receiver_chain("c.Find(1.5)") == ["c", "Find(1.5)"]
    assert _split_receiver_chain("a.b(x.y).c") == ["a", "b(x.y)", "c"]
    assert _split_receiver_chain("m[k.v].get") == ["m[k.v]", "get"]
    assert _split_receiver_chain("c.Root") == ["c", "Root"]


def _calls(tmp_path: Path, body: str) -> set[tuple[str, str]]:
    tmp_path.mkdir(parents=True, exist_ok=True)
    (tmp_path / "m.go").write_text(body, encoding="utf-8")
    ingestor = _capture(tmp_path, "proj")
    return {(str(f), str(t)) for _fl, f, rel, _tl, t in ingestor.rels if rel == "CALLS"}


def test_go_chained_return_type_resolves_second_hop(tmp_path: Path) -> None:
    # Second hop, container negative, dotted arg, and stored local from return.
    second_hop = _calls(
        tmp_path / "second",
        "package p\n"
        "type Command struct{}\n"
        "func (c *Command) Root() *Command { return c }\n"
        "func (c *Command) Run() int { return 1 }\n"
        "func (c *Command) Use() int { return c.Root().Run() }\n",
    )
    assert ("proj.m.Command.Use", "proj.m.Command.Root") in second_hop
    assert ("proj.m.Command.Use", "proj.m.Command.Run") in second_hop

    container = _calls(
        tmp_path / "container",
        "package p\n"
        "type Command struct{}\n"
        "func (c *Command) Kids() []Command { return nil }\n"
        "func (c *Command) Run() int { return 1 }\n"
        "func (c *Command) Use() int { return c.Kids().Run() }\n",
    )
    assert ("proj.m.Command.Use", "proj.m.Command.Run") not in container

    dotted_arg = _calls(
        tmp_path / "dotted",
        "package p\n"
        "type Command struct{}\n"
        "func (c *Command) Find(x float64) *Command { return c }\n"
        "func (c *Command) Run() int { return 1 }\n"
        "func (c *Command) Use() int { return c.Find(1.5).Run() }\n",
    )
    assert ("proj.m.Command.Use", "proj.m.Command.Run") in dotted_arg

    local_ret = _calls(
        tmp_path / "local",
        "package p\n"
        "type Command struct{}\n"
        "func (c *Command) Root() *Command { return c }\n"
        "func (c *Command) Run() int { return 1 }\n"
        "func (c *Command) Use() int { root := c.Root(); return root.Run() }\n",
    )
    assert ("proj.m.Command.Use", "proj.m.Command.Root") in local_ret
    assert ("proj.m.Command.Use", "proj.m.Command.Run") in local_ret


def test_local_from_field_method_chain_resolves(tmp_path: Path) -> None:
    # Field-method chain to local, plus inline field-hop after type assertion.
    field_chain = _calls(
        tmp_path / "field_chain",
        "package p\n"
        "type node struct{}\n"
        "func (n *node) addChild(c *node) {}\n"
        "func (n *node) addRoute(path string) { n.addChild(&node{}) }\n"
        "type trees struct{}\n"
        "func (ts trees) get(m string) *node { return &node{} }\n"
        "type Engine struct { trees trees }\n"
        "func (e *Engine) addRoute(m string, p string) {\n"
        "  root := e.trees.get(m)\n"
        "  root.addRoute(p)\n"
        "}\n",
    )
    assert ("proj.m.Engine.addRoute", "proj.m.node.addRoute") in field_chain
    assert ("proj.m.Engine.addRoute", "proj.m.Engine.addRoute") not in field_chain

    hop_dir = tmp_path / "field_hop"
    hop_dir.mkdir()
    (hop_dir / "m.go").write_text(
        "package p\n"
        "type responseWriter struct{}\n"
        "func (w *responseWriter) reset(x int) {}\n"
        "type Context struct { writermem responseWriter }\n"
        "func (c *Context) reset() {}\n",
        encoding="utf-8",
    )
    (hop_dir / "gin.go").write_text(
        "package p\n"
        "type pool struct{}\n"
        "func (p *pool) Get() any { return nil }\n"
        "type Engine struct { pool pool }\n"
        "func (e *Engine) serve() {\n"
        "  c := e.pool.Get().(*Context)\n"
        "  c.writermem.reset(1)\n"
        "}\n",
        encoding="utf-8",
    )
    ingestor = _capture(hop_dir, "proj")
    hop_calls = {
        (str(f), str(t)) for _fl, f, rel, _tl, t in ingestor.rels if rel == "CALLS"
    }
    assert ("proj.gin.Engine.serve", "proj.m.responseWriter.reset") in hop_calls
    assert ("proj.gin.Engine.serve", "proj.m.Context.reset") not in hop_calls
