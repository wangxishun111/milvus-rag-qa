"""Evaluate image retrieval against a human-labeled JSON query set.

Expected JSON: [{"query": "red shirt indoors", "relevant_images": ["a.jpg", "b.png"]}]
"""

from __future__ import annotations

import argparse
import json
import statistics
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from rag_qa.config import Settings  # noqa: E402
from rag_qa.images import count_images, search_images  # noqa: E402
from rag_qa.indexer import build_client  # noqa: E402


def _dcg(relevances: list[int]) -> float:
    return sum(rel / __import__("math").log2(rank + 1) for rank, rel in enumerate(relevances, 1))


def score_case(ranked: list[str], relevant: set[str], k: int) -> tuple[float, float, float]:
    top = ranked[:k]
    rels = [int(item in relevant) for item in top]
    recall = sum(rels) / max(len(relevant), 1)
    precisions = [sum(rels[:i]) / i for i, rel in enumerate(rels, 1) if rel]
    average_precision = sum(precisions) / max(min(len(relevant), k), 1)
    ideal = [1] * min(len(relevant), k)
    ndcg = _dcg(rels) / max(_dcg(ideal), 1e-12)
    return recall, average_precision, ndcg


def main() -> int:
    parser = argparse.ArgumentParser(description="Evaluate text-to-image retrieval")
    parser.add_argument("--eval-set", type=Path, default=Path("scripts/image_eval_set.json"))
    parser.add_argument("--top-k", type=int, default=10)
    parser.add_argument("--repeats", type=int, default=1, help="repeat queries for latency sampling")
    args = parser.parse_args()
    cases = json.loads(args.eval_set.read_text(encoding="utf-8"))
    settings = Settings.load()
    client = build_client(settings)
    count = count_images(settings, client)
    print(f"images={count}; queries={len(cases)}; K={args.top_k}")
    for strategy in ("dense", "filtered", "rerank"):
        scores: list[tuple[float, float, float]] = []
        latencies: list[float] = []
        for case in cases:
            for _ in range(max(args.repeats, 1)):
                rows, latency = search_images(case["query"], settings, client=client,
                                              top_k=args.top_k, strategy=strategy)
                latencies.append(latency)
                if _ == 0:
                    ranked = [row["image_id"] for row in rows]
                    scores.append(score_case(ranked, set(case["relevant_images"]), args.top_k))
        mean = [statistics.fmean(values) if values else 0.0 for values in zip(*scores)]
        p95 = sorted(latencies)[min(int(.95 * (len(latencies) - 1)), len(latencies) - 1)] if latencies else 0
        print(f"{strategy:8} Recall@{args.top_k}={mean[0]:.4f} mAP@{args.top_k}={mean[1]:.4f} "
              f"nDCG@{args.top_k}={mean[2]:.4f} latency_ms_avg={statistics.fmean(latencies) if latencies else 0:.2f} "
              f"latency_ms_p95={p95:.2f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
