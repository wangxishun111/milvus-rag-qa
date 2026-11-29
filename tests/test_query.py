"""查询理解与融合排序的单元测试（不依赖 Milvus / LLM）。"""

from __future__ import annotations

from langchain_core.documents import Document

from rag_qa.query import expand_query_terms, extract_query_terms, normalize_entity
from rag_qa.retriever import compress_context, keyword_search, rrf_fuse
from rag_qa.schema import CHUNK_INDEX_FIELD, DOC_ID_FIELD, FILENAME_FIELD, VERSION_FIELD


def _doc(text: str, doc_id: str = "a.txt", chunk: int = 0) -> Document:
    return Document(
        page_content=text,
        metadata={
            DOC_ID_FIELD: doc_id,
            FILENAME_FIELD: doc_id,
            VERSION_FIELD: 1,
            CHUNK_INDEX_FIELD: chunk,
        },
    )


def test_extract_terms_pulls_entity_and_attribute() -> None:
    info = extract_query_terms("星河笔记的发布日期是什么时候？")

    assert info["entity"] == "星河笔记"
    assert info["attribute"] == "发布日期"
    assert "星河笔记" in info["query"]


def test_normalize_entity_maps_alias() -> None:
    assert normalize_entity("xinghe note") == "星河笔记"


def test_expand_terms_deduplicates() -> None:
    terms = expand_query_terms("星河笔记的核心功能有哪些")

    assert len(terms) == len(set(terms))
    assert any("核心功能" in term for term in terms)


def test_keyword_search_ranks_by_hits() -> None:
    docs = [
        _doc("与问题无关的内容", "c.txt"),
        _doc("星河笔记 发布日期 2024 年 3 月", "a.txt"),
    ]

    results = keyword_search("星河笔记的发布日期", docs, top_k=1)

    assert len(results) == 1
    assert results[0].metadata[FILENAME_FIELD] == "a.txt"


def test_rrf_fuse_prefers_doc_appearing_in_both_lists() -> None:
    shared = _doc("shared", "shared.txt")
    only_a = _doc("only-a", "a.txt")
    only_b = _doc("only-b", "b.txt")

    fused = rrf_fuse([[shared, only_a], [shared, only_b]], k=60, top_k=3)

    assert fused[0].metadata[FILENAME_FIELD] == "shared.txt"


def test_compress_context_respects_max_chars() -> None:
    docs = [_doc("x" * 100, "a.txt"), _doc("y" * 100, "b.txt")]

    context = compress_context(docs, max_chars=120)

    assert len(context) <= 130
    assert "[来源: a.txt | 版本: 1]" in context
