"""增量索引的 manifest 管理。

manifest 记录每个文档的 content_hash 与 version，通过与磁盘快照对比
得出「新增 / 更新 / 删除」三类变更，避免每次全量重建索引。
"""

from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
from typing import Any

from .config import SUPPORTED_EXTENSIONS
from .schema import SCHEMA_VERSION


def compute_file_hash(file_path: Path) -> str:
    sha256 = hashlib.sha256()
    with open(file_path, "rb") as f:
        for chunk in iter(lambda: f.read(8192), b""):
            sha256.update(chunk)
    return sha256.hexdigest()


def load_manifest(manifest_path: Path) -> dict[str, Any]:
    if not manifest_path.exists():
        return {"schema_version": SCHEMA_VERSION, "documents": {}}
    with open(manifest_path, "r", encoding="utf-8") as f:
        manifest = json.load(f)
    manifest.setdefault("schema_version", 1)
    manifest.setdefault("documents", {})
    return manifest


def save_manifest(manifest_path: Path, manifest: dict[str, Any]) -> None:
    manifest["schema_version"] = SCHEMA_VERSION
    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    with open(manifest_path, "w", encoding="utf-8") as f:
        json.dump(manifest, f, ensure_ascii=False, indent=2)


def scan_disk_documents(data_dir: Path) -> dict[str, dict[str, Any]]:
    """扫描磁盘文档，返回 doc_id -> 元数据。"""
    disk_docs: dict[str, dict[str, Any]] = {}
    for root, _, files in os.walk(data_dir):
        for file_name in files:
            if not file_name.lower().endswith(SUPPORTED_EXTENSIONS):
                continue
            source_path = Path(root) / file_name
            doc_id = str(source_path.relative_to(data_dir)).replace(os.sep, "/")
            disk_docs[doc_id] = {
                "doc_id": doc_id,
                "filename": file_name,
                "source": str(source_path),
                "content_hash": compute_file_hash(source_path),
            }
    return disk_docs


def diff_documents(
    disk_docs: dict[str, dict[str, Any]],
    manifest: dict[str, Any],
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]]]:
    """对比磁盘与 manifest，返回 (added, updated, deleted)。"""
    manifest_docs = manifest.get("documents", {})
    added: list[dict[str, Any]] = []
    updated: list[dict[str, Any]] = []
    deleted: list[dict[str, Any]] = []

    for doc_id, info in disk_docs.items():
        known = manifest_docs.get(doc_id)
        if known is None:
            added.append(info)
        elif known.get("content_hash") != info["content_hash"]:
            updated.append(info)

    for doc_id, info in manifest_docs.items():
        if doc_id not in disk_docs:
            deleted.append({"doc_id": doc_id, **info})

    return added, updated, deleted
