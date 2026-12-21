# The `sqlite` vector store: a sqlite-vec vec0 table beside a plain one.
#
# vec0 keys a vector by an integer rowid alone, while a point is keyed by its
# symbol (vector_store.embedding_point_id), as Qdrant's are since issue #2447.
# The plain table holds that key and the payload the other backends keep
# beside each vector, and its integer primary key is the vector's rowid.

SQLITE_VEC_DEFAULT_DB_FILENAME = "vectors.sqlite"
# A writer waits this long for another process's write before failing, as
# the embedded graph's writers do.
SQLITE_VEC_BUSY_TIMEOUT_MS = 60_000
# vec0 refuses a KNN query for more neighbours than this
# (SQLITE_VEC_VEC0_K_MAX in sqlite-vec).
SQLITE_VEC_MAX_K = 4096
SQLITE_VEC_META_DIMENSION = "dimension"
