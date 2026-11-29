"""编排层：把索引构建、检索、生成串成可直接调用的接口。"""

from __future__ import annotations

from dataclasses import dataclass, field
from functools import lru_cache

from langchain_core.documents import Document
from langchain_core.embeddings import Embeddings
from langchain_huggingface import HuggingFaceEmbeddings
from pymilvus import MilvusClient

from .config import Settings
from .generator import NO_ANSWER, generate_answer, get_llm
from .indexer import build_client, rebuild_collection, sync_documents
from .query import rewrite_query
from .retriever import build_factual_direct_context, compress_context, search_documents
from .schema import CHUNK_INDEX_FIELD, DOC_ID_FIELD, FILENAME_FIELD, VERSION_FIELD


@dataclass(slots=True)
class Answer:
    """一次问答的完整结果，便于 CLI / UI / 评测复用。"""

    question: str
    answer: str
    context: str
    sources: list[dict] = field(default_factory=list)
    route: str = "hybrid"

    @property
    def is_empty(self) -> bool:
        return self.answer.strip() == NO_ANSWER


@lru_cache(maxsize=2)
def build_embeddings(model_name: str) -> HuggingFaceEmbeddings:
    return HuggingFaceEmbeddings(model_name=model_name)


class RagPipeline:
    def __init__(self, settings: Settings) -> None:
        self.settings = settings
        self._client: MilvusClient | None = None
        self._embeddings: Embeddings | None = None

    @property
    def client(self) -> MilvusClient:
        if self._client is None:
            self._client = build_client(self.settings)
        return self._client

    @property
    def embeddings(self) -> Embeddings:
        if self._embeddings is None:
            self._embeddings = build_embeddings(self.settings.embedding_model)
        return self._embeddings

    def build_index(self, rebuild: bool = False) -> dict[str, int]:
        if rebuild:
            return rebuild_collection(self.client, self.embeddings, self.settings)
        return sync_documents(self.client, self.embeddings, self.settings)

    def rewrite(self, prompt: str) -> str:
        """把提示词交给 LLM，供查询改写复用。"""
        llm = get_llm(self.settings)
        response = llm.invoke(prompt)
        return response.content if hasattr(response, "content") else str(response)

    def retrieve(self, question: str) -> list[Document]:
        """仅检索，不生成，供评测脚本使用。"""
        return search_documents(
            question,
            self.client,
            self.embeddings,
            self.settings,
            rewriter=self.rewrite,
        )

    def ask(self, question: str, use_factual_route: bool = True) -> Answer:
        direct_context = (
            build_factual_direct_context(question, self.client, self.settings)
            if use_factual_route
            else ""
        )

        if direct_context:
            docs: list[Document] = []
            context = direct_context
            route = "factual_direct"
        else:
            docs = search_documents(
                question,
                self.client,
                self.embeddings,
                self.settings,
                rewriter=self.rewrite,
            )
            context = compress_context(docs, self.settings.context_max_chars)
            route = "hybrid_rerank"

        if not context.strip():
            return Answer(question=question, answer=NO_ANSWER, context="", route=route)

        answer = generate_answer(question, context, self.settings)
        return Answer(
            question=question,
            answer=answer,
            context=context,
            sources=self._collect_sources(docs),
            route=route,
        )

    @staticmethod
    def _collect_sources(docs: list[Document]) -> list[dict]:
        sources: list[dict] = []
        seen: set[tuple[str, int]] = set()

        for doc in docs:
            key = (
                str(doc.metadata.get(FILENAME_FIELD, "")),
                int(doc.metadata.get(CHUNK_INDEX_FIELD, 0) or 0),
            )
            if key in seen:
                continue
            seen.add(key)
            sources.append(
                {
                    "filename": doc.metadata.get(FILENAME_FIELD, ""),
                    "doc_id": doc.metadata.get(DOC_ID_FIELD, ""),
                    "version": doc.metadata.get(VERSION_FIELD, 0),
                    "chunk_index": key[1],
                    "score": doc.metadata.get("rerank_score", doc.metadata.get("score", 0)),
                    "preview": doc.page_content[:120],
                }
            )
        return sources


def preview_query_rewrite(question: str, settings: Settings) -> str:
    """调试辅助：查看规则版查询改写结果，不调用 LLM。"""
    return rewrite_query(question, settings)
