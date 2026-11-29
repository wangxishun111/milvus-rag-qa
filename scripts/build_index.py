"""构建 / 增量同步 Milvus 索引。

用法：
    python scripts/build_index.py
    python scripts/build_index.py --rebuild
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from rag_qa.config import Settings  # noqa: E402
from rag_qa.pipeline import RagPipeline  # noqa: E402


def main() -> int:
    parser = argparse.ArgumentParser(description="构建 Milvus 索引")
    parser.add_argument("--rebuild", action="store_true", help="强制全量重建 collection")
    args = parser.parse_args()

    settings = Settings.load()
    print(settings.describe())
    print("-" * 60)

    pipeline = RagPipeline(settings)
    summary = pipeline.build_index(rebuild=args.rebuild)

    print("-" * 60)
    print(
        f"完成：新增 {summary['added']} / 更新 {summary['updated']} / "
        f"删除 {summary['deleted']} / 总计 {summary['total']}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
