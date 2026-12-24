"""Perl declarations, ownership and static load targets in the structural tier."""

from pathlib import Path
from unittest.mock import MagicMock, patch

from codebase_rag import constants as cs
from codebase_rag.graph_updater import GraphUpdater
from codebase_rag.parser_loader import load_parsers
from codebase_rag.parsers import ast_grep_perl
from codebase_rag.tools.ast_grep_service import AstGrepService
from codebase_rag.tools.language_catalog import ast_grep_languages


def _index(root: Path, files: dict[str, str]) -> MagicMock:
    for name, source in files.items():
        path = root / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(source, encoding="utf-8")
    sink = MagicMock()
    parsers, queries = load_parsers()
    GraphUpdater(
        ingestor=sink,
        repo_path=root,
        project_name="app",
        parsers=parsers,
        queries=queries,
    ).run()
    return sink


def _edges(sink: MagicMock, rel: cs.RelationshipType) -> set[tuple[str, str, str]]:
    return {
        (c.args[0][2], str(c.args[2][0]), c.args[2][2])
        for c in sink.ensure_relationship_batch.call_args_list
        if c.args[1] == rel
    }


def test_perl_packages_own_subs_until_replaced_or_the_block_ends(
    tmp_path: Path,
) -> None:
    source = """package Store::Cart 1.01;
sub total { return 42 }
package Mock { sub total { 0 } }
sub display { total() }
package Spare; sub total :lvalue { $value }
sub Other::free { 3 }
sub declared;
my $callback = sub { 3 };
# sub fake {}
my $text = 'sub nope {}';
__END__
sub dead { }
"""
    sink = _index(tmp_path, {"lib/Cart.pm": source})
    mod = "app.lib.Cart_pm"
    cart = f"{mod}.Store.Cart"
    assert _edges(sink, cs.RelationshipType.DEFINES) == {
        (mod, "Class", cart),
        (cart, "Function", f"{cart}.total"),
        (cart, "Function", f"{cart}.display"),
        (mod, "Class", f"{mod}.Mock"),
        (f"{mod}.Mock", "Function", f"{mod}.Mock.total"),
        (mod, "Class", f"{mod}.Spare"),
        (f"{mod}.Spare", "Function", f"{mod}.Spare.total"),
        (mod, "Function", f"{mod}.Other.free"),
    }
    spans = {
        c.args[1][cs.KEY_QUALIFIED_NAME]: (
            c.args[1][cs.KEY_START_LINE],
            c.args[1][cs.KEY_END_LINE],
        )
        for c in sink.ensure_node_batch.call_args_list
        if c.args[0] == cs.NodeLabel.CLASS
    }
    assert spans[cart] == (1, 4)
    assert spans[f"{mod}.Mock"] == (3, 3)


def test_class_methods_and_named_subs_have_distinct_roles(tmp_path: Path) -> None:
    source = """class Cart {
    field $count;
    method total ($tax) { $count + $tax }
    sub zero { 0 }
}
class Other;
method total { 0 }
"""
    sink = _index(tmp_path, {"Cart.pm": source})
    cart = "app.Cart_pm.Cart"
    other = "app.Cart_pm.Other"
    assert _edges(sink, cs.RelationshipType.DEFINES_METHOD) == {
        (cart, "Method", f"{cart}.total"),
        (other, "Method", f"{other}.total"),
    }
    assert (cart, "Function", f"{cart}.zero") in _edges(
        sink, cs.RelationshipType.DEFINES
    )


def test_perl_static_loads_resolve_only_unambiguous_module_paths(
    tmp_path: Path,
) -> None:
    sink = _index(
        tmp_path,
        {
            "scripts/main.pl": """use v5.36;
use Store::Cart qw(total);
use JSON::PP;
require Other;
require "Other";
require $module;
require "$dir/Thing.pm";
use Shared;
""",
            "lib/Store/Cart.pm": "package Store::Cart; sub total { 42 } 1;",
            "Other.pm": "package Other; 1;",
            "one/lib/Shared.pm": "package Shared; 1;",
            "two/lib/Shared.pm": "package Shared; 1;",
            "t/demo.t": "require 'Store/Cart.pm';",
            "app.psgi": 'require "Other.pm";',
        },
    )
    main = "app.scripts.main_pl"
    cart = "app.lib.Store.Cart_pm"
    assert _edges(sink, cs.RelationshipType.IMPORTS) == {
        (main, "Module", cart),
        (main, "Module", "app.Other_pm"),
        (main, "ExternalModule", "Other"),
        (main, "ExternalModule", "JSON::PP"),
        (main, "ExternalModule", "Shared"),
        ("app.t.demo_t", "Module", cart),
        ("app.app_psgi", "Module", "app.Other_pm"),
    }


def test_perl_search_uses_the_optional_grammar_before_indexing(tmp_path: Path) -> None:
    (tmp_path / "run.pl").write_text("use JSON::PP;\n", encoding="utf-8")
    matches = AstGrepService(str(tmp_path)).search("use JSON::PP;", language="perl")
    assert [(m["file"], m["line"]) for m in matches] == [("run.pl", 1)]


def test_missing_perl_grammar_leaves_bundled_languages_available(
    tmp_path: Path,
) -> None:
    with patch.object(ast_grep_perl, "available", return_value=False):
        tiers = {row.name: row.installed for row in ast_grep_languages()}
        assert not tiers["Perl"]
        assert tiers["Ruby"]
        sink = _index(
            tmp_path, {"lib.pm": "sub absent { 1 }", "app.rb": "def ready\nend\n"}
        )
    assert _edges(sink, cs.RelationshipType.DEFINES) == {
        ("app.app_rb", "Function", "app.app_rb.ready")
    }


def test_nested_subs_use_package_ownership_except_for_lexical_subs(
    tmp_path: Path,
) -> None:
    source = """package P;
sub outer {
    sub inner { 1 }
    my sub private { 2 }
    state sub persistent { 3 }
    sub Q::external { 4 }
}
"""
    sink = _index(tmp_path, {"Group.pm": source})
    mod = "app.Group_pm"
    package = f"{mod}.P"
    outer = f"{package}.outer"
    assert _edges(sink, cs.RelationshipType.DEFINES) == {
        (mod, "Class", package),
        (package, "Function", outer),
        (package, "Function", f"{package}.inner"),
        (outer, "Function", f"{outer}.private"),
        (outer, "Function", f"{outer}.persistent"),
        (mod, "Function", f"{mod}.Q.external"),
    }
