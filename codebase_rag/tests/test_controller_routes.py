"""Controller annotations produce method-owned endpoint resources (#3019)."""

from pathlib import Path

import pytest

from codebase_rag.tests.test_route_call_endpoints import _endpoint, _run


def test_spring_mapping_overloads(tmp_path: Path) -> None:
    edges = _run(
        tmp_path,
        {
            "Orders.java": """
@RestController @RequestMapping(path={"/v1/orders", "/v2/orders"})
class Orders {
    @GetMapping("/{id}") public String read(int id) { return ""; }
    @PostMapping public void read() {}
    @RequestMapping(value="/bulk", method={RequestMethod.PUT, RequestMethod.PATCH})
    public void save() {}
    @RequestMapping("/health") public void ping() {}
    @DeleteMapping(PATH) public void dynamic() {}
}
class Other { @GetMapping("/bad") public void leak() {} }
""",
            "tests/TestOrders.java": '@Controller class TestOrders { @GetMapping("/no") void no() {} }',
        },
        "java",
    )
    for version in ("v1", "v2"):
        prefix = f"/{version}/orders"
        assert _endpoint(edges, ".read(int)", f"GET {prefix}/{{id}}")
        assert _endpoint(edges, ".read()", f"POST {prefix}")
        assert _endpoint(edges, ".save()", f"PUT {prefix}/bulk")
        assert _endpoint(edges, ".save()", f"PATCH {prefix}/bulk")
        assert _endpoint(edges, ".ping()", f"ANY {prefix}/health")
    assert len(edges) == 10
    assert all(label == "Method" for label, _, _ in edges)


def test_kotlin_spring_mappings(tmp_path: Path) -> None:
    pytest.importorskip("ast_grep_py")
    edges = _run(
        tmp_path,
        {
            "Books.kt": """
package shop
@RestController
@RequestMapping("/books")
class Books {
    @GetMapping("/{id}")
    fun one(id: Long): String = "hi"
    @PostMapping
    fun add() { }
    @RequestMapping(path = ["/a", "/b"], method = [RequestMethod.DELETE])
    fun remove() { }
    @PutMapping("/$prefix")
    fun dynamic() { }
}
"""
        },
        "java",
    )
    assert _endpoint(edges, ".Books.one", "GET /books/{id}")
    assert _endpoint(edges, ".Books.add", "POST /books")
    for path in ("a", "b"):
        assert _endpoint(edges, ".Books.remove", f"DELETE /books/{path}")
    assert len(edges) == 4


def test_aspnet_attributes(tmp_path: Path) -> None:
    edges = _run(
        tmp_path,
        {
            "ProductsController.cs": """
namespace Shop;
[ApiController, Route("api/[controller]")]
public class ProductsController : ControllerBase {
    [HttpGet("{id:int}")] public string Read(int id) => "ok";
    [HttpPost] public void Create() {}
    [Route("{id}"), HttpDelete] public void Delete(int id) {}
    [HttpPut("~/root")] public void Update() {}
    [NonAction, HttpGet("helper")] public void Helper() {}
    [Route("any")] public void Any() {}
    [HttpPatch(Prefix + "/bad")] public void Dynamic() {}
}
"""
        },
        "c_sharp",
    )
    assert _endpoint(edges, ".ProductsController.Read(int)", "GET /api/products/{id}")
    assert _endpoint(edges, ".Create", "POST /api/products")
    assert _endpoint(edges, ".Delete(int)", "DELETE /api/products/{id}")
    assert _endpoint(edges, ".Update", "PUT /root")
    assert _endpoint(edges, ".Any", "ANY /api/products/any")
    assert len(edges) == 5


def test_nest_decorators_belong_to_next_method(tmp_path: Path) -> None:
    edges = _run(
        tmp_path,
        {
            "api.ts": """
@Controller('users')
export class Users {
    @Get(':id')
    @Auth()
    // decorator trivia
    read() { return 1; }
    @Post() create() {}
    @All('/status') status() {}
    @Patch(`/${variable}`) dynamic() {}
    @Get('/x' + '/y') computed() {}
}
@Controller({path: 'v2'})
class Admin {
    @Delete(['users', '/groups']) remove() {}
}
@Controller(prefix)
class Dynamic { @Get('/skipped') no() {} }
class Other { @Get('outside') ordinary() {} }
"""
        },
        "typescript",
    )
    assert _endpoint(edges, ".Users.read", "GET /users/:id")
    assert _endpoint(edges, ".Users.create", "POST /users")
    assert _endpoint(edges, ".Users.status", "ANY /users/status")
    assert _endpoint(edges, ".Admin.remove", "DELETE /v2/users")
    assert _endpoint(edges, ".Admin.remove", "DELETE /v2/groups")
    assert len(edges) == 5


def test_spring_controller_methods(tmp_path: Path) -> None:
    edges = _run(
        tmp_path,
        {
            "Orders.java": """
@RestController @RequestMapping(path="/orders", method=RequestMethod.GET)
class Orders {
    @RequestMapping("/status") public void status() {}
    @PostMapping("/save") public void save() {}
}
"""
        },
        "java",
    )
    assert _endpoint(edges, ".status()", "GET /orders/status")
    assert _endpoint(edges, ".save()", "POST /orders/save")
    assert len(edges) == 2


def test_nest_options_without_path(tmp_path: Path) -> None:
    edges = _run(
        tmp_path,
        {
            "api.ts": """
@Controller({}) class Health { @Get('/health') health() {} }
@Controller({version: '1'}) class Info { @Get('/info') info() {} }
@Controller({...options}) class Other { @Get('/hidden') hidden() {} }
"""
        },
        "typescript",
    )
    assert _endpoint(edges, ".Health.health", "GET /health")
    assert _endpoint(edges, ".Info.info", "GET /info")
    assert len(edges) == 2


def test_aspnet_class_route_only_public_actions(tmp_path: Path) -> None:
    edges = _run(
        tmp_path,
        {
            "ReportsController.cs": """
[Route("api/[controller]/[action]")]
public class ReportsController : ControllerBase {
    public void List() {}
    private void Internal() {}
    [NonAction] public void Helper() {}
    public static void Utility() {}
    public void Generic<T>() {}
}
public class OtherController : ControllerBase {
    public void Outside() {}
}
"""
        },
        "c_sharp",
    )
    assert _endpoint(edges, ".ReportsController.List", "ANY /api/reports/List")
    assert len(edges) == 1
