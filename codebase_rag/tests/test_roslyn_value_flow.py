"""The output of a LINQ operator depends on what its selector returns."""

from pathlib import Path

import pytest

from codebase_rag import constants as cs
from codebase_rag.parsers.csharp_frontend import csharp_frontend_available
from codebase_rag.tests.test_csharp_semantic_flow import _STDOUT, _flows

pytestmark = pytest.mark.skipif(
    not csharp_frontend_available(), reason="requires a .NET SDK"
)

_QUERY = """\
using System;
using System.Linq;
class Streams {
    void Project() {
        var token = Environment.GetEnvironmentVariable("PROJECT");
        var query = from x in new[] {token} where x.Length > 0 select x.Trim();
        Console.WriteLine(query.First());
    }
    void Redact() {
        var token = Environment.GetEnvironmentVariable("REDACT");
        var query = from x in new[] {token} select "redacted";
        Console.WriteLine(query.First());
    }
    void OnlyFilter() {
        var token = Environment.GetEnvironmentVariable("FILTER");
        var query = from x in new[] {"ok"} where x == token select x;
        Console.WriteLine(query.First());
    }
    void Iterate() {
        var token = Environment.GetEnvironmentVariable("ITERATE");
        var query = from x in new[] {token} select x;
        foreach (var élément in query) Console.WriteLine(élément);
    }
    void Capture() {
        var token = Environment.GetEnvironmentVariable("CAPTURE");
        var query = from x in new[] {1} select token + x;
        Console.WriteLine(query.First());
    }
    void SelectMany() {
        var secret = Environment.GetEnvironmentVariable("LEFT");
        var item = Environment.GetEnvironmentVariable("RIGHT");
        var query = from x in new[] {secret} from y in new[] {item} select y;
        Console.WriteLine(query.First());
    }
    void RangeVariables() {
        var secret = Environment.GetEnvironmentVariable("GUARD");
        var item = Environment.GetEnvironmentVariable("CHOSEN");
        var query = from x in new[] {secret} from y in new[] {item}
                    let value = y.Trim() where x != y select value;
        Console.WriteLine(query.First());
    }
    void MethodSyntax() {
        var token = Environment.GetEnvironmentVariable("COPY");
        var clean = Environment.GetEnvironmentVariable("CLEAN");
        Console.WriteLine(new[] {token}.Select(x => x.Trim()).First());
        Console.WriteLine(new[] {clean}.Select(x => "redacted").First());
    }
}
"""


def test_query_and_method_syntax_follow_the_returned_values(tmp_path: Path) -> None:
    flows = _flows(tmp_path, _QUERY, cs.CSharpFrontend.HYBRID)
    assert {source for source, sink in flows if sink == _STDOUT} == {
        f"resource::ENV::{name}"
        for name in ("PROJECT", "ITERATE", "CAPTURE", "RIGHT", "CHOSEN", "COPY")
    }


_PATTERNS = """\
using System;
using System.Threading.Tasks;
class Values {
    static async Task Awaited() {
        var token = Environment.GetEnvironmentVariable("AWAIT");
        Console.WriteLine(await Task.FromResult(token));
    }
    static void Match() {
        var token = Environment.GetEnvironmentVariable("CASE");
        switch (token) {
            case string text:
                Console.WriteLine(text);
                break;
        }
    }
    static void Project() {
        var token = Environment.GetEnvironmentVariable("ARM");
        var other = Environment.GetEnvironmentVariable("HIDDEN");
        var result = token switch { string text => text.Trim(), _ => "" };
        var safe = other switch { string text => "hidden", _ => "" };
        Console.WriteLine(result);
        Console.WriteLine(safe);
    }
    static void Forward() {
        Read(second: out var unused, first: out var shown);
        Console.WriteLine(shown);
    }
    static void Read(out string first, out string second) {
        first = Environment.GetEnvironmentVariable("FIRST");
        second = Environment.GetEnvironmentVariable("SECOND");
    }
}
"""


def test_patterns_and_reordered_outputs_carry_only_selected_values(
    tmp_path: Path,
) -> None:
    flows = _flows(tmp_path, _PATTERNS, cs.CSharpFrontend.HYBRID)
    assert {source for source, sink in flows if sink == _STDOUT} == {
        f"resource::ENV::{name}" for name in ("AWAIT", "CASE", "ARM", "FIRST")
    }


_EARLY_OUTPUTS = """\
using System;
class Outputs {
    static void Show() {
        Early(true, out var early);
        Console.WriteLine(early);
        Forward(out var forwarded);
        Console.WriteLine(forwarded);
        Overwritten(out var clean);
        Console.WriteLine(clean);
        Callback(out var outer);
        Console.WriteLine(outer);
    }
    static void Early(bool flag, out string value) {
        if (flag) {
            value = Environment.GetEnvironmentVariable("EARLY");
            return;
        }
        value = "";
    }
    static bool Forward(out string value) {
        return Read(out value);
    }
    static bool Read(out string value) {
        value = Environment.GetEnvironmentVariable("FORWARDED");
        return true;
    }
    static void Overwritten(out string value) {
        value = Environment.GetEnvironmentVariable("OVERWRITTEN");
        value = "";
        return;
    }
    static void Callback(out string value) {
        value = Environment.GetEnvironmentVariable("CALLBACK");
        Func<int> count = () => { return 1; };
        value = count().ToString();
    }
}
"""


def test_an_output_keeps_what_it_held_at_each_return(tmp_path: Path) -> None:
    # PR #4233 review: the summary read the outputs at the end of the method
    # only, where an assignment after an early return had replaced them.
    flows = _flows(tmp_path, _EARLY_OUTPUTS, cs.CSharpFrontend.HYBRID)
    assert {source for source, sink in flows if sink == _STDOUT} == {
        f"resource::ENV::{name}" for name in ("EARLY", "FORWARDED")
    }
