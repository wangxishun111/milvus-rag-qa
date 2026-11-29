"""检索效果离线评测：对比 dense / hybrid / hybrid+rerank 三种策略。

指标：
    Recall@K  前 K 个结果中命中任一正确文档的比例
    MRR       第一个正确文档排名的倒数（未命中记 0）

用法：
    python scripts/evaluate.py
    python scripts/evaluate.py --top-k 4
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from rag_qa.config import Settings  # noqa: E402
from rag_qa.pipeline import RagPipeline  # noqa: E402
from rag_qa.retriever import search_documents  # noqa: E402
from rag_qa.schema import FILENAME_FIELD  # noqa: E402

EVAL_SET = Path(__file__).resolve().parent / "eval_set.json"
STRATEGIES = {
    "dense": "仅稠密向量",
    "hybrid": "稠密 + BM25",
    "full": "混合 + RRF + 重排",
}


def load_eval_set() -> list[dict]:
    with open(EVAL_SET, "r", encoding="utf-8") as f:
        return json.load(f)


def evaluate_strategy(
    pipeline: RagPipeline,
    cases: list[dict],
    strategy: str,
    top_k: int,
) -> tuple[float, float]:
    hits = 0
    reciprocal_ranks = 0.0

    for case in cases:
        expected = set(case["expected_docs"])
        docs = search_documents(
            case["question"],
            pipeline.client,
            pipeline.embeddings,
            pipeline.settings,
            rewriter=pipeline.rewrite,
            strategy=strategy,
        )[:top_k]
        filenames = [doc.metadata.get(FILENAME_FIELD, "") for doc in docs]

        rank = next(
            (index for index, name in enumerate(filenames, start=1) if name in expected),
            None,
        )
        if rank is not None:
            hits += 1
            reciprocal_ranks += 1.0 / rank

    total = max(len(cases), 1)
    return hits / total, reciprocal_ranks / total


def main() -> int:
    parser = argparse.ArgumentParser(description="RAG 检索效果评测")
    parser.add_argument("--top-k", type=int, default=4, help="评测截断位置")
    args = parser.parse_args()

    settings = Settings.load()
    pipeline = RagPipeline(settings)
    cases = load_eval_set()

    print(f"评测集：{len(cases)} 条 | 截断 K={args.top_k}\n")
    print(f"{'策略':<20}{'Recall@K':>12}{'MRR':>10}")
    print("-" * 42)

    results = {}
    for strategy, label in STRATEGIES.items():
        recall, mrr = evaluate_strategy(pipeline, cases, strategy, args.top_k)
        results[strategy] = (recall, mrr)
        print(f"{label:<20}{recall:>12.3f}{mrr:>10.3f}")

    print("-" * 42)
    best = max(results.items(), key=lambda item: (item[1][0], item[1][1]))
    print(f"最佳策略：{STRATEGIES[best[0]]}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
