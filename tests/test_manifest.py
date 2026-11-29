"""manifest 增量判定逻辑测试（不依赖 Milvus）。"""

from __future__ import annotations

import json
from pathlib import Path

from rag_qa.manifest import (
    compute_file_hash,
    diff_documents,
    load_manifest,
    save_manifest,
    scan_disk_documents,
)


def _write(path: Path, content: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(content, encoding="utf-8")


def test_scan_finds_supported_files_only(tmp_path: Path) -> None:
    _write(tmp_path / "a.txt", "hello")
    _write(tmp_path / "sub" / "b.md", "world")
    _write(tmp_path / "skip.pdf", "ignored")

    docs = scan_disk_documents(tmp_path)

    assert set(docs) == {"a.txt", "sub/b.md"}
    assert docs["sub/b.md"]["filename"] == "b.md"


def test_diff_detects_added_updated_deleted(tmp_path: Path) -> None:
    _write(tmp_path / "keep.txt", "keep")
    _write(tmp_path / "change.txt", "before")
    _write(tmp_path / "gone.txt", "gone")

    manifest = {
        "schema_version": 3,
        "documents": {
            "keep.txt": {"content_hash": compute_file_hash(tmp_path / "keep.txt"), "version": 1},
            "change.txt": {"content_hash": "stale-hash", "version": 2},
            "gone.txt": {"content_hash": compute_file_hash(tmp_path / "gone.txt"), "version": 1},
        },
    }
    (tmp_path / "gone.txt").unlink()

    added, updated, deleted = diff_documents(scan_disk_documents(tmp_path), manifest)

    assert added == []
    assert [doc["doc_id"] for doc in updated] == ["change.txt"]
    assert [doc["doc_id"] for doc in deleted] == ["gone.txt"]


def test_manifest_roundtrip(tmp_path: Path) -> None:
    manifest_path = tmp_path / "data_manifest.json"
    save_manifest(manifest_path, {"schema_version": 3, "documents": {"a.txt": {"version": 1}}})

    loaded = load_manifest(manifest_path)

    assert loaded["schema_version"] == 3
    assert loaded["documents"]["a.txt"]["version"] == 1
    assert json.loads(manifest_path.read_text(encoding="utf-8"))["schema_version"] == 3


def test_load_manifest_missing_file_returns_empty(tmp_path: Path) -> None:
    loaded = load_manifest(tmp_path / "nope.json")

    assert loaded["documents"] == {}
