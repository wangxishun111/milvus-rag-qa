"""Index, search and prepare manual review samples for the image collection."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from rag_qa.config import Settings  # noqa: E402
from rag_qa.images import export_tag_review, index_images, search_images  # noqa: E402


def main() -> int:
    parser = argparse.ArgumentParser(description="CLIP image indexing and text-to-image search")
    sub = parser.add_subparsers(dest="command", required=True)
    index = sub.add_parser("index", help="index or incrementally sync IMAGE_DIR")
    index.add_argument("--refresh-tags", action="store_true", help="regenerate tags for all images")
    search = sub.add_parser("search", help="search images with a natural-language query")
    search.add_argument("query")
    search.add_argument("--top-k", type=int, default=12)
    search.add_argument("--strategy", choices=["dense", "filtered", "rerank"], default="rerank")
    review = sub.add_parser("review", help="export a random tag quality review CSV")
    review.add_argument("--output", type=Path, default=Path("reports/image_tag_review.csv"))
    review.add_argument("--sample-size", type=int, default=100)
    review.add_argument("--seed", type=int, default=7)
    args = parser.parse_args()
    settings = Settings.load()

    if args.command == "index":
        print(json.dumps(index_images(settings, refresh_tags=args.refresh_tags), ensure_ascii=False, indent=2))
    elif args.command == "search":
        rows, latency = search_images(args.query, settings, top_k=args.top_k, strategy=args.strategy)
        print(json.dumps({"latency_ms": round(latency, 2), "results": rows}, ensure_ascii=False, indent=2))
    else:
        count = export_tag_review(settings, args.output, args.sample_size, args.seed)
        print(f"Exported {count} rows to {args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
