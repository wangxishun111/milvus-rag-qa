"""答案生成：基于上下文调用 DeepSeek，并强制输出来源引用。"""

from __future__ import annotations

from functools import lru_cache

from langchain_deepseek import ChatDeepSeek

from .config import Settings

NO_ANSWER = "未找到相关信息。"

SYSTEM_PROMPT = (
    "你是一个中文 RAG 智能问答助手。请严格根据给定上下文回答问题。"
    "如果上下文中没有相关信息，请直接回答：未找到相关信息。"
    "回答要简洁、准确、自然。"
    "在答复内容开头标注引用的文件名和版本，格式如 [来源: xxx.txt | 版本: 1]，"
    "然后另起一行输出答复内容。"
)


@lru_cache(maxsize=2)
def _build_llm(api_key: str, base_url: str, model: str) -> ChatDeepSeek:
    return ChatDeepSeek(
        api_key=api_key,
        api_base=base_url,
        model=model,
        temperature=0,
        max_retries=2,
        streaming=False,
    )


def get_llm(settings: Settings) -> ChatDeepSeek:
    settings.require_llm()
    return _build_llm(settings.deepseek_api_key, settings.deepseek_base_url, settings.deepseek_model)


def build_prompt(question: str, context: str) -> str:
    return (
        f"{SYSTEM_PROMPT}\n\n"
        f"上下文：\n{context}\n\n"
        f"问题：{question}"
    )


def generate_answer(question: str, context: str, settings: Settings) -> str:
    if not context.strip():
        return NO_ANSWER

    llm = get_llm(settings)
    response = llm.invoke(build_prompt(question, context))
    return response.content if hasattr(response, "content") else str(response)
