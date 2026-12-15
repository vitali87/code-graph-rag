#!/usr/bin/env python3

if __name__ == "__main__":
    import sys

    from codebase_rag.constants import (
        MGCLIENT_PROBE_CHILD_ARG,
        REGEX_SEARCH_CHILD_ARG,
    )

    # The frozen binary is its own interpreter: on Windows each Memgraph
    # probe starts it again with this argument (codebase_rag/stack/health.py),
    # and regex text search uses its own worker argument (tools/repo_search.py).
    if sys.argv[1:] == [MGCLIENT_PROBE_CHILD_ARG]:
        from codebase_rag import mgclient_probe

        sys.exit(mgclient_probe.main())
    if sys.argv[1:] == [REGEX_SEARCH_CHILD_ARG]:
        from codebase_rag.tools import regex_worker

        sys.exit(regex_worker.main())

    from codebase_rag.cli import app

    app()
