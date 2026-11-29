"""Milvus collection 构建与增量写入。"""

from __future__ import annotations

from pathlib import Path
from typing import Any

from langchain_core.embeddings import Embeddings
from pymilvus import DataType, Function, FunctionType, MilvusClient

from .config import Settings
from .loaders import load_single_document, split_documents
from .manifest import (
    diff_documents,
    load_manifest,
    save_manifest,
    scan_disk_documents,
)
from .schema import (
    CHUNK_ID_FIELD,
    CHUNK_INDEX_FIELD,
    CONTENT_HASH_FIELD,
    DOC_ID_FIELD,
    FILENAME_FIELD,
    PRIMARY_FIELD,
    SCHEMA_VERSION,
    SOURCE_FIELD,
    SPARSE_FIELD,
    TEXT_FIELD,
    VECTOR_FIELD,
    VERSION_FIELD,
)

REQUIRED_FIELDS = {
    DOC_ID_FIELD,
    CHUNK_ID_FIELD,
    CHUNK_INDEX_FIELD,
    VERSION_FIELD,
    CONTENT_HASH_FIELD,
    TEXT_FIELD,
    VECTOR_FIELD,
    SPARSE_FIELD,
}


def build_client(settings: Settings) -> MilvusClient:
    connection_args: dict[str, Any] = {"uri": settings.milvus_uri}
    if settings.milvus_token:
        connection_args["token"] = settings.milvus_token
    if settings.milvus_db_name:
        connection_args["db_name"] = settings.milvus_db_name
    return MilvusClient(**connection_args)


def create_collection(client: MilvusClient, settings: Settings) -> None:
    """重建 collection：稠密向量 + BM25 稀疏向量双路索引。"""
    name = settings.milvus_collection
    if client.has_collection(name):
        client.drop_collection(name)

    schema = client.create_schema(auto_id=True, enable_dynamic_field=False)
    schema.add_field(PRIMARY_FIELD, DataType.INT64, is_primary=True, auto_id=True)
    schema.add_field(DOC_ID_FIELD, DataType.VARCHAR, max_length=1024)
    schema.add_field(CHUNK_ID_FIELD, DataType.VARCHAR, max_length=1024)
    schema.add_field(CHUNK_INDEX_FIELD, DataType.INT64)
    schema.add_field(VERSION_FIELD, DataType.INT64)
    schema.add_field(FILENAME_FIELD, DataType.VARCHAR, max_length=1024)
    schema.add_field(SOURCE_FIELD, DataType.VARCHAR, max_length=4096)
    schema.add_field(CONTENT_HASH_FIELD, DataType.VARCHAR, max_length=128)
    schema.add_field(TEXT_FIELD, DataType.VARCHAR, max_length=65535, enable_analyzer=True)
    schema.add_field(VECTOR_FIELD, DataType.FLOAT_VECTOR, dim=settings.embedding_dimension)
    schema.add_field(SPARSE_FIELD, DataType.SPARSE_FLOAT_VECTOR)
    schema.add_function(
        Function(
            name="bm25_text_fn",
            function_type=FunctionType.BM25,
            input_field_names=TEXT_FIELD,
            output_field_names=SPARSE_FIELD,
        )
    )

    index_params = client.prepare_index_params()
    index_params.add_index(field_name=VECTOR_FIELD, index_type="AUTOINDEX", metric_type="COSINE")
    index_params.add_index(field_name=SPARSE_FIELD, index_type="AUTOINDEX", metric_type="BM25")

    client.create_collection(
        collection_name=name,
        schema=schema,
        index_params=index_params,
    )


def collection_needs_rebuild(client: MilvusClient, settings: Settings) -> bool:
    """字段缺失或维度变化时返回 True。"""
    name = settings.milvus_collection
    if not client.has_collection(name):
        return True
    try:
        desc = client.describe_collection(name)
    except Exception:
        return True

    field_names: set[str] = set()
    for field in desc.get("fields", []):
        field_name = field.get("name") if isinstance(field, dict) else getattr(field, "name", None)
        if field_name:
            field_names.add(field_name)
    return not REQUIRED_FIELDS.issubset(field_names)


def build_chunk_records(
    documents: list,
    embeddings: Embeddings,
    doc_meta: dict[str, Any],
) -> list[dict[str, Any]]:
    texts = [doc.page_content for doc in documents]
    vectors = embeddings.embed_documents(texts)
    version = int(doc_meta.get("version", 0))

    records: list[dict[str, Any]] = []
    for chunk_index, (chunk, vector) in enumerate(zip(documents, vectors)):
        records.append(
            {
                DOC_ID_FIELD: doc_meta["doc_id"],
                CHUNK_ID_FIELD: f"{doc_meta['doc_id']}::v{version}::c{chunk_index}",
                CHUNK_INDEX_FIELD: chunk_index,
                VERSION_FIELD: version,
                FILENAME_FIELD: doc_meta["filename"],
                SOURCE_FIELD: doc_meta["source"],
                CONTENT_HASH_FIELD: doc_meta["content_hash"],
                TEXT_FIELD: chunk.page_content,
                VECTOR_FIELD: vector,
            }
        )
    return records


def delete_document_chunks(client: MilvusClient, settings: Settings, doc_id: str) -> None:
    if client.has_collection(settings.milvus_collection):
        client.delete(
            collection_name=settings.milvus_collection,
            filter=f'{DOC_ID_FIELD} == "{doc_id}"',
        )


def upsert_document(
    client: MilvusClient,
    embeddings: Embeddings,
    settings: Settings,
    doc_meta: dict[str, Any],
) -> None:
    documents = load_single_document(Path(doc_meta["source"]))
    chunks = split_documents(documents, settings)

    doc_meta["version"] = int(doc_meta.get("version", 0)) + 1
    records = build_chunk_records(chunks, embeddings, doc_meta)

    client.insert(collection_name=settings.milvus_collection, data=records)
    print(
        f"  ✓ 写入 {doc_meta['doc_id']}：{len(records)} chunks，version={doc_meta['version']}"
    )


def sync_documents(
    client: MilvusClient,
    embeddings: Embeddings,
    settings: Settings,
) -> dict[str, int]:
    """增量同步：只处理新增、更新、删除的文档。"""
    manifest = load_manifest(settings.manifest_path)
    disk_docs = scan_disk_documents(settings.data_dir)
    added, updated, deleted = diff_documents(disk_docs, manifest)

    needs_rebuild = (
        manifest.get("schema_version", 1) != SCHEMA_VERSION
        or collection_needs_rebuild(client, settings)
    )
    if needs_rebuild:
        print("schema 变化，重建 collection...")
        create_collection(client, settings)
        manifest = {"schema_version": SCHEMA_VERSION, "documents": {}}
        added = list(disk_docs.values())
        updated, deleted = [], []

    for doc in added:
        doc["version"] = 1
        upsert_document(client, embeddings, settings, doc)
        manifest.setdefault("documents", {})[doc["doc_id"]] = doc

    for doc in updated:
        previous = manifest["documents"].get(doc["doc_id"], {})
        doc["version"] = int(previous.get("version", 0))
        delete_document_chunks(client, settings, doc["doc_id"])
        upsert_document(client, embeddings, settings, doc)
        manifest["documents"][doc["doc_id"]] = doc

    for doc in deleted:
        delete_document_chunks(client, settings, doc["doc_id"])
        manifest.get("documents", {}).pop(doc["doc_id"], None)
        print(f"  ✓ 删除 {doc['doc_id']}")

    save_manifest(settings.manifest_path, manifest)
    client.load_collection(settings.milvus_collection)

    summary = {
        "added": len(added),
        "updated": len(updated),
        "deleted": len(deleted),
        "total": len(manifest.get("documents", {})),
    }
    print(
        f"\n增量同步完成：新增 {summary['added']}，更新 {summary['updated']}，"
        f"删除 {summary['deleted']}，当前 {summary['total']} 个文档。"
    )
    return summary


def rebuild_collection(client: MilvusClient, embeddings: Embeddings, settings: Settings) -> dict[str, int]:
    """强制全量重建，用于排查 schema 问题。"""
    create_collection(client, settings)
    manifest = {"schema_version": SCHEMA_VERSION, "documents": {}}
    save_manifest(settings.manifest_path, manifest)
    return sync_documents(client, embeddings, settings)
