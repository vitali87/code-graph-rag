# Embedding provider and vector store defaults and metadata.

from enum import StrEnum

DEFAULT_API_KEY = "ollama"

ENV_OPENAI_API_KEY = "OPENAI_API_KEY"

OPENAI_DEFAULT_ENDPOINT = "https://api.openai.com/v1"

HTTP_OK = 200

UNIXCODER_MODEL = "microsoft/unixcoder-base"
EMBEDDING_DEFAULT_BATCH_SIZE = 64
# A batch is as wide as its longest snippet rounded up to a multiple of this.
# On CPU such widths return the vectors a batch padded to the full length
# does, bit for bit, where a snippet's exact length differs in the last
# digits; and a GPU, which prepares itself for each shape, meets few of them.
EMBEDDING_WIDTH_STEP = 64
EMBEDDING_PROGRESS_MIN_SECONDS = 10
EMBEDDING_CACHE_FILENAME = ".embedding_cache.json"


class EmbeddingProvider(StrEnum):
    UNIXCODER = "unixcoder"
    OPENAI = "openai"


class EmbeddingDevice(StrEnum):
    CUDA = "cuda"
    MPS = "mps"
    CPU = "cpu"


class VectorStoreBackend(StrEnum):
    QDRANT = "qdrant"
    MILVUS = "milvus"
    SQLITE = "sqlite"


# The setting that sizes each backend's collection, named in the error raised
# when the embedding model's output does not match it.
VECTOR_DIM_SETTINGS: dict[VectorStoreBackend, str] = {
    VectorStoreBackend.QDRANT: "QDRANT_VECTOR_DIM",
    VectorStoreBackend.MILVUS: "MILVUS_VECTOR_DIM",
    VectorStoreBackend.SQLITE: "SQLITE_VECTOR_DIM",
}


# Batches between torch.mps.empty_cache() calls: dropping the Metal
# allocator cache every batch costs ~21% throughput (M-series UniXcoder
# run), so release it periodically to bound growth.
EMBEDDING_MPS_CACHE_DROP_INTERVAL = 64

MODULE_TORCH = "torch"
MODULE_TRANSFORMERS = "transformers"
MODULE_QDRANT_CLIENT = "qdrant_client"
MODULE_PYMILVUS = "pymilvus"
MODULE_FAISS = "faiss"
MODULE_SQLITE_VEC = "sqlite_vec"

# Read by cgr's setting of that name and by pymilvus when it is imported. Any
# other scheme is a Milvus Lite file or a unix socket: MilvusClient takes
# those, but pymilvus's import refuses them (#3813).
ENV_MILVUS_URI = "MILVUS_URI"
MILVUS_SERVER_URI_SCHEMES = frozenset({"http", "https", "tcp"})
# What makes MilvusClient open a Milvus Lite file inside the process.
MILVUS_LITE_URI_SUFFIX = ".db"

# The embedded store's folder when QDRANT_DB_PATH is left alone; left alone
# too, and with the bundled stack running, the stack's Qdrant is used instead
# (issue #2355).
QDRANT_DEFAULT_DB_PATH = "./.qdrant_code_embeddings"
# The settings field that holds it. Whether it was supplied is read from the
# fields the settings sources set, since a supplied value can equal the default.
SETTING_QDRANT_DB_PATH = "QDRANT_DB_PATH"
# Settings whose presence, with VECTOR_STORE_BACKEND left unset, marks an
# install that stored its embeddings in Qdrant when Qdrant was the default.
SETTING_VECTOR_STORE_BACKEND = "VECTOR_STORE_BACKEND"
QDRANT_CONNECTION_SETTINGS = ("QDRANT_URL", SETTING_QDRANT_DB_PATH, "QDRANT_API_KEY")
# The backend a project synced before cgr stamped its vector store was embedded
# into: the default then.
EMBEDDINGS_STORE_UNSTAMPED = VectorStoreBackend.QDRANT


class UniXcoderMode(StrEnum):
    ENCODER_ONLY = "<encoder-only>"
    DECODER_ONLY = "<decoder-only>"
    ENCODER_DECODER = "<encoder-decoder>"


UNIXCODER_BUFFER_BIAS = "bias"
UNIXCODER_MAX_CONTEXT = 1024
