"""Streamlit 演示界面。

启动：
    streamlit run app/streamlit_app.py
"""

from __future__ import annotations

import sys
from pathlib import Path

import streamlit as st

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from rag_qa.config import Settings  # noqa: E402
from rag_qa.pipeline import RagPipeline  # noqa: E402

st.set_page_config(page_title="Milvus RAG QA", page_icon="🔍", layout="wide")


@st.cache_resource(show_spinner=False)
def get_pipeline() -> RagPipeline:
    return RagPipeline(Settings.load())


def main() -> None:
    st.title("🔍 Milvus 混合检索 RAG 问答")
    st.caption("稠密 + BM25 混合召回 · RRF 融合 · CrossEncoder 重排 · 增量索引")

    settings = Settings.load()
    pipeline = get_pipeline()

    with st.sidebar:
        st.subheader("配置")
        st.code(settings.describe(), language="text")

        st.divider()
        st.subheader("索引管理")
        if st.button("增量同步索引", use_container_width=True):
            with st.spinner("正在同步..."):
                summary = pipeline.build_index(rebuild=False)
            st.success(
                f"新增 {summary['added']} / 更新 {summary['updated']} / "
                f"删除 {summary['deleted']} / 总计 {summary['total']}"
            )

        if st.button("强制全量重建", use_container_width=True):
            with st.spinner("正在重建..."):
                summary = pipeline.build_index(rebuild=True)
            st.success(f"重建完成，当前 {summary['total']} 个文档")

    question = st.text_input(
        "输入问题",
        placeholder="例如：星河笔记的发布日期是什么时候？",
    )
    use_factual = st.checkbox("启用事实型直连（实体 + 属性精确匹配）", value=True)

    if not question.strip():
        st.info("提示：先在侧边栏点击「增量同步索引」，再输入问题。")
        return

    with st.spinner("检索并生成中..."):
        try:
            result = pipeline.ask(question, use_factual_route=use_factual)
        except Exception as exc:
            st.error(f"执行失败：{exc}")
            return

    st.subheader("回答")
    st.markdown(result.answer)
    st.caption(f"检索路由：{result.route}")

    if result.sources:
        st.subheader("引用来源")
        for source in result.sources:
            with st.expander(
                f"{source['filename']} · 版本 {source['version']} · chunk {source['chunk_index']}"
            ):
                st.write(source["preview"])

    with st.expander("查看拼接后的上下文"):
        st.text(result.context)


if __name__ == "__main__":
    main()
