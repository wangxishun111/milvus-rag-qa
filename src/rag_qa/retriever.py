"""检索核心：混合召回 → RRF 融合 → 关键词加权 → 重排 → 上下文压缩。"""

from __future__ import annotations

from functools import lru_cache
from typing import Any

from langchain_core.documents import Document
from langchain_core.embeddings import Embeddings
from pymilvus import AnnSearchRequest, MilvusClient, WeightedRanker

from .config import Settings
from .query import expand_query_terms, extract_query_terms, normalize_entity, rewrite_query
from .schema import (
    CHUNK_INDEX_FIELD,
    DOC_ID_FIELD,
    FILENAME_FIELD,
    OUTPUT_FIELDS,
    SOURCE_FIELD,
    SPARSE_FIELD,
    TEXT_FIELD,
    VECTOR_FIELD,
    VERSION_FIELD,
)

try:  # CrossEncoder 为可选依赖，缺失时降级为规则打分
    from sentence_transformers import CrossEncoder
except ImportError:  # pragma: no cover
    CrossEncoder = None  # type: ignore[assignment]


def _row_to_document(row: dict[str, Any], score: float = 0.0) -> Document:
    return Document(
        page_content=row.get(TEXT_FIELD, ""),
        metadata={
            DOC_ID_FIELD: row.get(DOC_ID_FIELD, ""),
            FILENAME_FIELD: row.get(FILENAME_FIELD, "未知文件"),
            SOURCE_FIELD: row.get(SOURCE_FIELD, ""),
            VERSION_FIELD: row.get(VERSION_FIELD, 0),
            CHUNK_INDEX_FIELD: row.get(CHUNK_INDEX_FIELD, 0),
            "score": score,
        },
    )


def load_all_chunk_docs(client: MilvusClient, settings: Settings) -> list[Document]:
    """拉取全部 chunk，供关键词召回与事实型直连使用。"""
    rows = client.query(
        collection_name=settings.milvus_collection,
        filter=f'{DOC_ID_FIELD} != ""',
        output_fields=OUTPUT_FIELDS,
        limit=settings.scan_limit,
    )
    return [_row_to_document(row) for row in rows]


def keyword_search(
    question: str,
    docs: list[Document],
    top_k: int | None = None,
) -> list[Document]:
    """基于词项命中的轻量关键词检索。"""
    terms = expand_query_terms(question)
    if not terms:
        return []

    scored: list[tuple[int, int, Document]] = []
    for index, doc in enumerate(docs):
        text = doc.page_content.lower()
        filename = str(doc.metadata.get(FILENAME_FIELD, "")).lower()
        score = sum(2 for term in terms if term and term.lower() in text)
        score += sum(1 for term in terms if term and term.lower() in filename)
        if score > 0:
            scored.append((score, -index, doc))

    scored.sort(key=lambda item: (item[0], item[1]), reverse=True)
    limit = top_k if top_k is not None else len(scored)
    return [doc for _, _, doc in scored[:limit]]


def rrf_fuse(results: list[list[Document]], k: int = 60, top_k: int = 4) -> list[Document]:
    """Reciprocal Rank Fusion：对多路召回结果做排名融合。"""
    scores: dict[str, float] = {}
    doc_map: dict[str, Document] = {}

    for docs in results:
        for rank, doc in enumerate(docs, start=1):
            key = "::".join(
                [
                    str(doc.metadata.get(DOC_ID_FIELD, "")),
                    str(doc.metadata.get(CHUNK_INDEX_FIELD, 0)),
                    doc.page_content,
                ]
            )
            doc_map[key] = doc
            scores[key] = scores.get(key, 0.0) + 1.0 / (k + rank)

    ranked = sorted(scores.items(), key=lambda item: item[1], reverse=True)
    return [doc_map[key] for key, _ in ranked[:top_k]]


def keyword_boost_recall(question: str, docs: list[Document]) -> list[Document]:
    """把强关键词命中的文档前置，同时去重。

    混合召回偏语义，容易让精确命中的片段排在后面；这里在重排前做一次
    轻量的顺序修正，保证高置信命中一定进入重排候选。
    """
    terms = expand_query_terms(question)
    if not terms:
        return docs

    seen: set[tuple[str, str]] = set()
    matched: list[Document] = []
    rest: list[Document] = []

    for doc in docs:
        key = (str(doc.metadata.get(DOC_ID_FIELD, "")), doc.page_content)
        if key in seen:
            continue
        seen.add(key)

        text = doc.page_content
        filename = str(doc.metadata.get(FILENAME_FIELD, ""))
        if any(term in text or term in filename for term in terms):
            matched.append(doc)
        else:
            rest.append(doc)

    return matched + rest


@lru_cache(maxsize=2)
def _load_cross_encoder(model_name: str):
    if CrossEncoder is None:
        return None
    return CrossEncoder(model_name)


def rerank_documents(question: str, docs: list[Document], settings: Settings) -> list[Document]:
    """优先使用 CrossEncoder 重排，不可用时降级为规则打分。"""
    if not docs:
        return []

    encoder = _load_cross_encoder(settings.cross_encoder_model) if settings.enable_reranker else None

    if encoder is not None:
        pairs = [[question, doc.page_content] for doc in docs]
        scores = encoder.predict(pairs)
        ranked = sorted(zip(docs, scores), key=lambda item: item[1], reverse=True)
        for doc, score in ranked:
            doc.metadata["rerank_score"] = float(score)
        return [doc for doc, _ in ranked]

    return _rule_based_rerank(question, docs)


def _rule_based_rerank(question: str, docs: list[Document]) -> list[Document]:
    """无重排模型时的降级策略：实体、属性、关键词命中加权。"""
    terms = expand_query_terms(question)
    info = extract_query_terms(question)

    def score(doc: Document) -> tuple[int, float, int, int]:
        text = doc.page_content.lower()
        filename = str(doc.metadata.get(FILENAME_FIELD, ""))

        entity_score = sum(3 for term in terms if term and term.lower() in text)
        filename_score = sum(1 for term in terms if term and term.lower() in filename)

        bonus = 0
        if info["entity"] and normalize_entity(info["entity"]) in text:
            bonus += 4
        if info["attribute"] and info["attribute"] in text:
            bonus += 3
        if any(keyword in text for keyword in ("发布日期", "定价", "版本", "核心功能")):
            bonus += 2

        raw_score = float(doc.metadata.get("score", 0) or 0)
        return entity_score + filename_score + bonus, raw_score, len(text), -int(
            doc.metadata.get(CHUNK_INDEX_FIELD, 0) or 0
        )

    return sorted(docs, key=score, reverse=True)


def compress_context(docs: list[Document], max_chars: int) -> str:
    """把候选 chunk 拼接成带来源标注的上下文，并做长度截断。"""
    blocks: list[str] = []
    total = 0

    for doc in docs:
        filename = doc.metadata.get(FILENAME_FIELD, "未知文件")
        version = doc.metadata.get(VERSION_FIELD, 0)
        block = f"[来源: {filename} | 版本: {version}]\n{doc.page_content.strip()}"

        if total + len(block) > max_chars:
            remaining = max_chars - total
            if remaining <= 0:
                break
            block = block[:remaining]

        blocks.append(block)
        total += len(block)
        if total >= max_chars:
            break

    return "\n\n---\n\n".join(blocks)


def hybrid_search(
    question: str,
    client: MilvusClient,
    embeddings: Embeddings,
    settings: Settings,
    rewriter=None,
) -> list[Document]:
    """稠密 + 稀疏双路召回，返回 RRF 融合后的候选。"""
    info = extract_query_terms(question)
    rewritten = rewrite_query(question, settings, rewriter=rewriter)
    compact_query = info["query"] or rewritten or question
    retrieval_query = (
        normalize_entity(
            " ".join(term for term in [info["entity"], info["attribute"], compact_query] if term)
        )
        or normalize_entity(question)
    )

    question_vector = embeddings.embed_query(retrieval_query)
    dense_req = AnnSearchRequest(
        data=[question_vector],
        anns_field=VECTOR_FIELD,
        param={"metric_type": "COSINE"},
        limit=settings.retrieve_k,
    )
    sparse_req = AnnSearchRequest(
        data=[retrieval_query],
        anns_field=SPARSE_FIELD,
        param={"metric_type": "BM25"},
        limit=settings.retrieve_k,
    )

    hybrid_results = client.hybrid_search(
        collection_name=settings.milvus_collection,
        reqs=[dense_req, sparse_req],
        ranker=WeightedRanker(settings.dense_weight, settings.sparse_weight),
        limit=settings.retrieve_k,
        output_fields=OUTPUT_FIELDS,
    )

    hybrid_docs = [
        _row_to_document(hit.get("entity", {}), float(hit.get("distance", 0) or 0))
        for hit in hybrid_results[0]
    ]
    return hybrid_docs


def dense_search(
    question: str,
    client: MilvusClient,
    embeddings: Embeddings,
    settings: Settings,
) -> list[Document]:
    """仅稠密向量召回，作为混合检索的对照基线。"""
    info = extract_query_terms(question)
    retrieval_query = info["query"] or question
    vector = embeddings.embed_query(retrieval_query)

    results = client.search(
        collection_name=settings.milvus_collection,
        data=[vector],
        anns_field=VECTOR_FIELD,
        search_params={"metric_type": "COSINE"},
        limit=settings.retrieve_k,
        output_fields=OUTPUT_FIELDS,
    )
    return [
        _row_to_document(hit.get("entity", {}), float(hit.get("distance", 0) or 0))
        for hit in results[0]
    ]


def search_documents(
    question: str,
    client: MilvusClient,
    embeddings: Embeddings,
    settings: Settings,
    rewriter=None,
    strategy: str = "full",
) -> list[Document]:
    """检索入口。

    strategy:
        - ``dense``：仅稠密向量召回（基线）
        - ``hybrid``：稠密 + BM25 混合召回
        - ``full``：混合召回 + RRF 融合 + 关键词补充 + 重排（默认）
    """
    if strategy == "dense":
        return dense_search(question, client, embeddings, settings)[: settings.rerank_top_k]

    hybrid_docs = hybrid_search(question, client, embeddings, settings, rewriter=rewriter)
    if strategy == "hybrid":
        return hybrid_docs[: settings.rerank_top_k]

    info = extract_query_terms(question)
    retrieval_query = (
        normalize_entity(
            " ".join(term for term in [info["entity"], info["attribute"], info["query"]] if term)
        )
        or question
    )

    all_docs = load_all_chunk_docs(client, settings)
    keyword_docs = keyword_search(retrieval_query, all_docs, top_k=settings.retrieve_k)

    fused = rrf_fuse(
        [hybrid_docs, keyword_docs],
        k=settings.rrf_k,
        top_k=max(settings.rerank_top_k, settings.retrieve_k),
    )
    fused = keyword_boost_recall(question, fused)
    reranked = rerank_documents(retrieval_query, fused, settings)
    return reranked[: settings.rerank_top_k]



def build_factual_direct_context(
    question: str,
    client: MilvusClient,
    settings: Settings,
) -> str:
    """事实型问题直连：实体 + 属性精确匹配，绕过语义召回。"""
    info = extract_query_terms(question)
    entity, attribute = info["entity"], info["attribute"]
    if not entity or not attribute:
        return ""

    try:
        rows = client.query(
            collection_name=settings.milvus_collection,
            filter=f'{DOC_ID_FIELD} != ""',
            output_fields=OUTPUT_FIELDS,
            limit=settings.scan_limit,
        )
    except Exception:
        rows = []

    normalized_entity = normalize_entity(entity)
    candidates: list[Document] = []

    for row in rows:
        text = row.get(TEXT_FIELD, "")
        filename = str(row.get(FILENAME_FIELD, "未知文件"))
        matched_entity = (
            normalized_entity in text
            or entity.replace("：", "") in text
            or entity in filename
        )
        if matched_entity and attribute in text:
            candidates.append(_row_to_document(row, score=1.0))

    if not candidates:
        return ""

    reranked = rerank_documents(question, candidates, settings)
    return compress_context(reranked, max_chars=min(1200, settings.context_max_chars))
