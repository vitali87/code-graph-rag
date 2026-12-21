"""An ignore rule in one project must not delete another project's files."""

from pathlib import Path

import pytest

from codebase_rag import constants as cs
from codebase_rag.graph_dialects import DIALECT_SQLITE, get_dialect
from codebase_rag.graph_updater import GraphUpdater
from codebase_rag.parser_loader import load_parsers
from codebase_rag.services.graph_service import MemgraphIngestor


@pytest.mark.parametrize("metadata", [".git", ".hg", ".svn"])
@pytest.mark.parametrize("shared", [True, False])
def test_sync_releases_only_this_projects_metadata_files(
    tmp_path: Path, metadata: str, shared: bool
) -> None:
    root = tmp_path / "repo"
    folder = root / "submodule1" / metadata
    folder.mkdir(parents=True)
    (folder / "tool.py").write_text("def hook(): return 1\n", encoding="utf-8")
    main = root / "main.py"
    main.write_text("def main(): return 1\n", encoding="utf-8")
    parsers, queries = load_parsers()
    with MemgraphIngestor(
        host="unused",
        port=0,
        dialect=get_dialect(DIALECT_SQLITE),
        sqlite_path=str(tmp_path / "graph.sqlite"),
    ) as ingestor:
        ingestor.ensure_constraints()

        def index(name: str, keep: bool) -> None:
            rescued = (
                frozenset({folder.relative_to(root).as_posix()})
                if keep
                else frozenset()
            )
            GraphUpdater(
                ingestor=ingestor,
                repo_path=root,
                parsers=parsers,
                queries=queries,
                project_name=name,
                unignore_paths=rescued,
                skip_embeddings=True,
                state_dir=tmp_path / "state" / name,
            ).run(force=keep)
            ingestor.flush_all()

        def contents() -> set[tuple[str, str]]:
            return {
                (str(row["rel"]), str(row["target"]))
                for row in ingestor.fetch_all(
                    "MATCH (f:Folder {absolute_path: $path})-[r]->(n) "
                    "RETURN type(r) AS rel, coalesce(n.qualified_name, n.path) AS target",
                    {cs.KEY_PATH: folder.resolve().as_posix()},
                )
            }

        if shared:
            index("alpha", True)
        index("beta", True)
        expected = (
            {
                ("CONTAINS_FILE", f"submodule1/{metadata}/tool.py"),
                ("CONTAINS_MODULE", f"alpha.submodule1.{metadata}.tool"),
            }
            if shared
            else set()
        )
        assert ("CONTAINS_FILE", f"submodule1/{metadata}/tool.py") in contents()
        assert ("CONTAINS_MODULE", f"beta.submodule1.{metadata}.tool") in contents()
        main.write_text("def main(): return 2\n", encoding="utf-8")
        index("beta", False)
        assert contents() == expected
        for label, path in (("Folder", folder), ("File", folder / "tool.py")):
            rows = ingestor.fetch_all(
                f"MATCH (n:{label} {{absolute_path: $path}}) RETURN n.path AS path",
                {cs.KEY_PATH: path.resolve().as_posix()},
            )
            assert len(rows) == int(shared)
