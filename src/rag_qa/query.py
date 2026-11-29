"""查询理解：实体归一化、属性词抽取、查询改写与词项扩展。"""

from __future__ import annotations

import re
from typing import Callable

from .config import Settings

ENTITY_ALIASES = {
    "星河笔记": "星河笔记",
    "xinghe note": "星河笔记",
    "Xinghe Note": "星河笔记",
}

FACTUAL_KEYWORDS = [
    "发布日期",
    "发售时间",
    "定价",
    "价格",
    "版本",
    "作者",
    "维护团队",
    "核心功能",
    "主要内容",
    "技术架构",
    "支持的格式",
    "限制",
]

_ATTRIBUTE_PATTERN = "|".join(re.escape(keyword) for keyword in FACTUAL_KEYWORDS)


def normalize_entity(text: str) -> str:
    normalized = text
    for alias, canonical in ENTITY_ALIASES.items():
        normalized = normalized.replace(alias, canonical)
    return normalized


def extract_query_terms(question: str) -> dict[str, str]:
    """从问题中拆出实体与属性，构造更适合检索的短查询。"""
    normalized = normalize_entity(re.sub(r"\s+", "", question))
    normalized = normalized.replace("？", "?").replace("，", ",")

    attribute = ""
    for keyword in FACTUAL_KEYWORDS:
        if keyword in question:
            attribute = keyword
            break

    entity = ""
    for alias in ENTITY_ALIASES:
        if alias.lower() in question.lower():
            entity = ENTITY_ALIASES[alias]
            break

    if not entity:
        match = re.search(rf"([\u4e00-\u9fffA-Za-z0-9·：:《》\-]+?)(?:的)?(?:{_ATTRIBUTE_PATTERN})", question)
        if match:
            entity = normalize_entity(match.group(1).strip(" 的：:《》"))

    compact_query = " ".join(part for part in [entity, attribute] if part).strip() or normalized
    return {
        "normalized": normalized,
        "entity": entity,
        "attribute": attribute,
        "query": compact_query,
    }


def rewrite_query(
    question: str,
    settings: Settings,
    rewriter: Callable[[str], str] | None = None,
) -> str:
    """用 LLM 改写查询；未提供 rewriter 时退化为规则抽取结果。"""
    if rewriter is None:
        return extract_query_terms(question)["query"] or question

    prompt = (
        "你是查询改写器。请把用户问题改写成更适合向量检索的中文短查询。"
        "要求：保留核心实体、时间、数量、约束条件；优先保留实体和属性短语；"
        "不要回答问题；只输出改写后的查询。\n"
        f"原始问题：{question}"
    )
    try:
        rewritten = rewriter(prompt).strip()
    except Exception:
        rewritten = ""
    return normalize_entity(rewritten) or extract_query_terms(question)["query"] or question


def expand_query_terms(question: str) -> list[str]:
    """生成用于关键词召回与兜底打分的词项集合。"""
    info = extract_query_terms(question)
    terms: list[str] = [info["normalized"], info["query"]]

    if info["entity"]:
        entity = info["entity"]
        terms.extend([entity, entity.replace("：", ""), entity.replace("：", " ")])
    if info["attribute"]:
        terms.append(info["attribute"])

    terms.extend(keyword for keyword in FACTUAL_KEYWORDS if keyword in question)
    deduped = dict.fromkeys(term.strip() for term in terms if term and term.strip())
    return list(deduped)
