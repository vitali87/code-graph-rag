FROM ghcr.io/astral-sh/uv:0.14.0@sha256:63f073253f2826c7776cfd6072c08003422c4ada0ed87c7edc734ad2358f2c7f AS uv

# The crate the project depends on, cgr-graph-rs, is built from rust/ during
# uv sync. Debian's cargo trails its locked dependencies (trixie ships rustc
# 1.85; tree-sitter-language needs 1.90), so the toolchain comes from here,
# no older than RUST_TOOLCHAIN in .clusterfuzzlite/Dockerfile, which the fuzz
# build proves the crate with on every pull request.
FROM rust:1.100.1-slim-trixie@sha256:391b75c3f92c9be38199a8c5b93a4e05394f1b33e288aac99f327706f918a578 AS rust

FROM python:3.15-slim@sha256:08a4c22c92b79ec821a7ad49768480039ee5b7accac3955228e75366e30abc8e AS builder

COPY --from=uv /uv /uvx /bin/
COPY --chmod=755 scripts/distrust_ca_roots.sh /usr/local/sbin/

# Naming ca-certificates upgrades it to the archive's current release: the
# pinned base is a snapshot whose CA store can predate a root's removal, as
# with emSign ECC Root CA - G3 in October 2026. The eMudhra roots the archive
# still ships are then deselected. cargo fetches through this store.
RUN apt-get update && \
    apt-get install -y --no-install-recommends \
        ca-certificates cmake build-essential git libssl-dev zlib1g-dev libzstd-dev && \
    rm -rf /var/lib/apt/lists/* && \
    distrust_ca_roots.sh

COPY --from=rust /usr/local/rustup /usr/local/rustup
COPY --from=rust /usr/local/cargo /usr/local/cargo
ENV RUSTUP_HOME=/usr/local/rustup CARGO_HOME=/usr/local/cargo PATH=/usr/local/cargo/bin:$PATH

WORKDIR /app

# uv installs its managed Python interpreter outside the project directory by
# default ($HOME/.local/share/uv/python, i.e. /root/.local when run as root).
# .venv only symlinks to that interpreter, so pin the install dir under /app
# and copy it into the final stage too, or the venv's python symlink dangles
# once /root is left behind.
#
# uv only populates this directory when it actually downloads a managed
# interpreter -- if the pinned Python version ever matched this image's
# system Python, uv would use that instead and never create the
# directory, and the unconditional COPY below would fail the build
# outright. only-managed rules that out: uv always uses (and downloads
# if needed) its own interpreter, never the system one.
ENV UV_PYTHON_INSTALL_DIR=/app/.uv-python
ENV UV_PYTHON_PREFERENCE=only-managed

# .python-version must arrive with the manifests: without it this first sync
# falls back to the newest managed Python allowed by requires-python (which
# moves with each uv release), and the later sync, once COPY . . brings in the
# pin, rebuilds .venv on the pinned version. --no-install-local leaves out
# the project and cgr-graph-rs, a path dependency built from rust/ (with the
# cargo above), as neither source is here until COPY . . brings it.
COPY pyproject.toml uv.lock .python-version ./
RUN uv sync --frozen --no-dev --extra treesitter-full --extra memgraph --no-install-local --no-binary-package pymgclient

COPY . .
RUN uv sync --frozen --no-dev --extra treesitter-full --extra memgraph --no-binary-package pymgclient

FROM python:3.15-slim@sha256:08a4c22c92b79ec821a7ad49768480039ee5b7accac3955228e75366e30abc8e

COPY --chmod=755 scripts/distrust_ca_roots.sh /usr/local/sbin/

# The CA store as in the builder: the LLM clients verify TLS against it
# through httpx2's truststore context, not certifi.
RUN apt-get update && \
    apt-get install -y --no-install-recommends ca-certificates git ripgrep libssl3 zlib1g libzstd1 && \
    rm -rf /var/lib/apt/lists/* && \
    distrust_ca_roots.sh

RUN useradd --create-home appuser
USER appuser
WORKDIR /app

COPY --from=builder --chown=appuser:appuser /app/.uv-python /app/.uv-python
COPY --from=builder --chown=appuser:appuser /app/.venv /app/.venv
COPY --from=builder --chown=appuser:appuser /app/codebase_rag /app/codebase_rag
COPY --from=builder --chown=appuser:appuser /app/codec /app/codec
COPY --from=builder --chown=appuser:appuser /app/cgr /app/cgr
COPY --from=builder --chown=appuser:appuser /app/pyproject.toml /app/pyproject.toml

ENV PATH="/app/.venv/bin:$PATH"

COPY --chmod=755 <<'EOF' /app/entrypoint.sh
#!/bin/sh
ARCH=$(uname -m)
case "$ARCH" in
    x86_64)  LIBDIR="/lib/x86_64-linux-gnu" ;;
    aarch64) LIBDIR="/lib/aarch64-linux-gnu" ;;
    *)       LIBDIR="/lib" ;;
esac
export LD_PRELOAD="$LIBDIR/libz.so.1:$LIBDIR/libzstd.so.1"
exec code-graph-rag "$@"
EOF

# If Git is absent from the runtime image, each checkout silently gets its
# directory name as the index prefix. Check the packaged command as appuser.
RUN --network=none --mount=type=tmpfs,target=/tmp <<'EOF'
set -eu
export HOME=/tmp PYTHONDONTWRITEBYTECODE=1
git init -q /tmp/review
git -C /tmp/review remote add origin https://example.org/team/catalog.git
echo 'def answer(): return 42' > /tmp/review/app.py
/app/entrypoint.sh index --repo-path /tmp/review -o /tmp/snapshot
python - <<'PY'
import json
from pathlib import Path

manifest = json.loads(Path("/tmp/snapshot/manifest.json").read_bytes())
assert manifest["project_name"] == "catalog", manifest["project_name"]
PY
EOF

ENTRYPOINT ["/app/entrypoint.sh"]
CMD ["mcp-server"]
