"""Milvus collection 的字段名与 schema 版本常量。

集中定义字段名，避免各处硬编码字符串导致 schema 与检索代码不一致。
"""

PRIMARY_FIELD = "pk"
DOC_ID_FIELD = "doc_id"
CHUNK_ID_FIELD = "chunk_id"
CHUNK_INDEX_FIELD = "chunk_index"
VERSION_FIELD = "version"
FILENAME_FIELD = "filename"
SOURCE_FIELD = "source"
CONTENT_HASH_FIELD = "content_hash"
TEXT_FIELD = "text"
VECTOR_FIELD = "vector"
SPARSE_FIELD = "sparse_vector"

# 修改 collection 结构时递增，触发索引自动重建
SCHEMA_VERSION = 3

# 检索与生成阶段会读取的标量字段
OUTPUT_FIELDS = [
    TEXT_FIELD,
    FILENAME_FIELD,
    SOURCE_FIELD,
    DOC_ID_FIELD,
    VERSION_FIELD,
    CHUNK_INDEX_FIELD,
]
